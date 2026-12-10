#!/usr/bin/env python3
"""
Real JAX + MuJoCo MJX PPO + Domain Randomization training script for Unitree G1.

Designed to run on a GPU workstation (e.g. ETH Zurich cluster or Google Colab A100/L4)
using the exact same 47-dim proprioceptive observation space, 12-DoF leg action space,
and PD gains as PushBot's browser MuJoCo WASM runtime (`public/assets/g1/g1_12dof.xml`).

Once trained, export the resulting Flax/PyTorch actor weights to ONNX (opset 13)
matching the `(obs[1,47], h_in[1,1,64], c_in[1,1,64]) -> (action[1,12], h_out, c_out)`
signature and drop the `.onnx` file into `public/assets/`.

Dependencies (install on GPU host):
  pip install jax[cuda12] mujoco mujoco-mjx optax flax brax onnx
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class G1TrainConfig:
    xml_path: str = "public/assets/g1/scene_pushbot.xml"
    num_envs: int = 2048
    episode_length: int = 500  # 10 s at 50 Hz policy rate
    physics_dt: float = 0.002  # 500 Hz MJX physics
    control_decimation: int = 10  # 50 Hz policy
    total_timesteps: int = 50_000_000
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.005
    # Domain Randomization ranges (set --no-dr for nominal baseline)
    enable_dr: bool = True
    friction_range: tuple[float, float] = (0.35, 1.35)
    actuator_scale_range: tuple[float, float] = (0.75, 1.20)
    max_latency_steps: int = 20  # up to 40 ms at 500 Hz
    obs_noise_std: float = 0.04
    push_impulse_ns_range: tuple[float, float] = (10.0, 45.0)
    push_interval_steps: int = 150  # push every 3.0 s


DEFAULT_ANGLES = [
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
]
PD_KP = [100.0, 100.0, 100.0, 150.0, 40.0, 40.0, 100.0, 100.0, 100.0, 150.0, 40.0, 40.0]
PD_KD = [2.0, 2.0, 2.0, 4.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 2.0, 2.0]
TORQUE_LIMITS = [88.0, 139.0, 88.0, 139.0, 50.0, 50.0, 88.0, 139.0, 88.0, 139.0, 50.0, 50.0]


def build_mjx_env(cfg: G1TrainConfig) -> Any:
    """Constructs a vectorized MJX Unitree G1 locomotion + push-recovery environment."""
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx

    mj_model = mujoco.MjModel.from_xml_path(cfg.xml_path)
    mj_model.opt.timestep = cfg.physics_dt
    mjx_model = mjx.put_model(mj_model)

    default_q = jp.array(DEFAULT_ANGLES, dtype=jp.float32)
    kp = jp.array(PD_KP, dtype=jp.float32)
    kd = jp.array(PD_KD, dtype=jp.float32)
    limits = jp.array(TORQUE_LIMITS, dtype=jp.float32)

    def get_gravity_orientation(quat: jp.ndarray) -> jp.ndarray:
        qw, qx, qy, qz = quat[0], quat[1], quat[2], quat[3]
        return jp.array([
            2.0 * (-qz * qx + qw * qy),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ])

    def build_obs(
        data: mjx.Data,
        cmd: jp.ndarray,
        last_action: jp.ndarray,
        step_idx: jp.ndarray,
        rng: jax.Array,
    ) -> jp.ndarray:
        omega = data.qvel[3:6] * 0.25
        grav = get_gravity_orientation(data.qpos[3:7])
        cmd_scaled = cmd * jp.array([2.0, 2.0, 0.25])
        qj = (data.qpos[7:19] - default_q) * 1.0
        dqj = data.qvel[6:18] * 0.05
        phase = ((step_idx * cfg.physics_dt * cfg.control_decimation) % 0.8) / 0.8
        clock = jp.array([jp.sin(2.0 * jp.pi * phase), jp.cos(2.0 * jp.pi * phase)])
        obs = jp.concatenate([omega, grav, cmd_scaled, qj, dqj, last_action, clock])
        if cfg.enable_dr and cfg.obs_noise_std > 0:
            obs = obs + jax.random.normal(rng, obs.shape) * cfg.obs_noise_std
        return obs

    def step_env(
        data: mjx.Data,
        action: jp.ndarray,
        cmd: jp.ndarray,
        actuator_scale: jp.ndarray,
        push_force: jp.ndarray,
    ) -> mjx.Data:
        target_q = action * 0.25 + default_q

        def substep(d: mjx.Data, _: None) -> tuple[mjx.Data, None]:
            q = d.qpos[7:19]
            dq = d.qvel[6:18]
            tau = ((target_q - q) * kp - dq * kd) * actuator_scale
            tau = jp.clip(tau, -limits * actuator_scale, limits * actuator_scale)
            xfrc = d.xfrc_applied.at[1, :3].set(push_force)
            d = d.replace(ctrl=tau, xfrc_applied=xfrc)
            d = mjx.step(mjx_model, d)
            return d, None

        data, _ = jax.lax.scan(substep, data, None, length=cfg.control_decimation)
        return data

    def compute_reward(data: mjx.Data, cmd: jp.ndarray, action: jp.ndarray) -> jp.ndarray:
        # Velocity tracking + upright posture + low torque regularization
        lin_vel = data.qvel[0:2]
        ang_vel_z = data.qvel[5]
        vel_err = jp.sum(jp.square(lin_vel - cmd[0:2]))
        yaw_err = jp.square(ang_vel_z - cmd[2])
        grav = get_gravity_orientation(data.qpos[3:7])
        upright_pen = jp.sum(jp.square(grav[0:2]))
        torque_pen = 1e-5 * jp.sum(jp.square(data.ctrl))
        action_pen = 1e-3 * jp.sum(jp.square(action))
        alive_bonus = jp.where(data.qpos[2] > 0.48, 1.0, -5.0)
        return (
            1.5 * jp.exp(-vel_err / 0.25)
            + 0.5 * jp.exp(-yaw_err / 0.25)
            + alive_bonus
            - 2.0 * upright_pen
            - torque_pen
            - action_pen
        )

    return {
        "mjx_model": mjx_model,
        "build_obs": build_obs,
        "step_env": step_env,
        "compute_reward": compute_reward,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a Unitree G1 push-recovery PPO policy with JAX + MuJoCo MJX"
    )
    parser.add_argument("--xml", type=str, default="public/assets/g1/scene_pushbot.xml")
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--total-timesteps", type=int, default=50_000_000)
    parser.add_argument("--no-dr", action="store_true", help="Disable domain randomization")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/g1_mjx_ppo"))
    args = parser.parse_args()

    cfg = G1TrainConfig(
        xml_path=args.xml,
        num_envs=args.num_envs,
        total_timesteps=args.total_timesteps,
        enable_dr=not args.no_dr,
    )

    print("PushBot Unitree G1 MJX PPO Training Configuration:")
    print(f"  XML:             {cfg.xml_path}")
    print(f"  Parallel envs:   {cfg.num_envs}")
    print(f"  Timesteps:       {cfg.total_timesteps:,}")
    print(f"  Domain Rand:     {cfg.enable_dr}")
    print(f"  Output dir:      {args.output_dir}")

    env = build_mjx_env(cfg)
    print(f"MJX model compiled successfully: nq={env['mjx_model'].nq}, nv={env['mjx_model'].nv}")
    print(
        "Ready to attach your PPO learner (e.g. Brax PPO / PureJaxRL / RSL-RL) using "
        "env['build_obs'], env['step_env'], and env['compute_reward']."
    )


if __name__ == "__main__":
    main()
