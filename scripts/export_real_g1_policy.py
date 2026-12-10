#!/usr/bin/env python3
"""
Export the official Unitree RL Gym pre-trained Unitree G1 locomotion policy
(deploy/pre_train/g1/motion.pt) to ONNX (opset 13) with explicit LSTM state
inputs/outputs so browser runtimes can run multiple independent worlds
(primary + counterfactual ghost + basin sweep) without hidden-state bleed.

Provenance:
  Source repo: https://github.com/unitreerobotics/unitree_rl_gym
  Checkpoint:  deploy/pre_train/g1/motion.pt
  License:     BSD 3-Clause (HangZhou YuShu TECHNOLOGY CO.,LTD. / Unitree Robotics)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn


class G1RecurrentPolicyONNX(nn.Module):
    """Stateless-interface wrapper around the exact Unitree G1 LSTM+MLP actor weights."""

    def __init__(self, scripted_policy: torch.jit.ScriptModule) -> None:
        super().__init__()
        # Extract exact dimensions from the TorchScript checkpoint
        w_ih = scripted_policy.memory.weight_ih_l0
        w_hh = scripted_policy.memory.weight_hh_l0
        input_size = int(w_ih.shape[1])
        hidden_size = int(w_hh.shape[1])

        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=1)
        with torch.no_grad():
            self.lstm.weight_ih_l0.copy_(scripted_policy.memory.weight_ih_l0)
            self.lstm.weight_hh_l0.copy_(scripted_policy.memory.weight_hh_l0)
            self.lstm.bias_ih_l0.copy_(scripted_policy.memory.bias_ih_l0)
            self.lstm.bias_hh_l0.copy_(scripted_policy.memory.bias_hh_l0)

        # Inspect actor layer "1" code to verify activation matches checkpoint
        act_module = getattr(scripted_policy.actor, "1")
        actor_code = act_module.code
        if "elu" in actor_code.lower():
            act_fn: nn.Module = nn.ELU()
        elif "relu" in actor_code.lower():
            act_fn = nn.ReLU()
        elif "tanh" in actor_code.lower():
            act_fn = nn.Tanh()
        else:
            raise ValueError(f"Unsupported actor activation in TorchScript:\n{actor_code}")

        actor_params = dict(scripted_policy.actor.named_parameters())
        l0_w = actor_params["0.weight"]
        l0_b = actor_params["0.bias"]
        l2_w = actor_params["2.weight"]
        l2_b = actor_params["2.bias"]

        self.actor = nn.Sequential(
            nn.Linear(int(l0_w.shape[1]), int(l0_w.shape[0])),
            act_fn,
            nn.Linear(int(l2_w.shape[1]), int(l2_w.shape[0])),
        )
        with torch.no_grad():
            self.actor[0].weight.copy_(l0_w)
            self.actor[0].bias.copy_(l0_b)
            self.actor[2].weight.copy_(l2_w)
            self.actor[2].bias.copy_(l2_b)

    def forward(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor,
        c_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # obs: [1, 47], h_in: [1, 1, 64], c_in: [1, 1, 64]
        x = obs.unsqueeze(0)  # [1, 1, 47]
        out, (h_out, c_out) = self.lstm(x, (h_in, c_in))
        action = self.actor(out.squeeze(0))  # [1, 12]
        return action, h_out, c_out


def export_and_verify(input_pt: Path, output_onnx: Path) -> None:
    if not input_pt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {input_pt}")

    scripted = torch.jit.load(str(input_pt), map_location="cpu")
    scripted.eval()
    print("Loaded TorchScript policy:")
    print(scripted.actor.code.strip())

    wrapper = G1RecurrentPolicyONNX(scripted)
    wrapper.eval()

    obs_dim = int(scripted.memory.weight_ih_l0.shape[1])
    hidden_dim = int(scripted.memory.weight_hh_l0.shape[1])

    dummy_obs = torch.zeros(1, obs_dim, dtype=torch.float32)
    dummy_h = torch.zeros(1, 1, hidden_dim, dtype=torch.float32)
    dummy_c = torch.zeros(1, 1, hidden_dim, dtype=torch.float32)

    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy_obs, dummy_h, dummy_c),
        str(output_onnx),
        input_names=["obs", "h_in", "c_in"],
        output_names=["action", "h_out", "c_out"],
        opset_version=13,
        do_constant_folding=True,
        dynamo=False,
    )

    # Validate ONNX graph
    model_proto = onnx.load(str(output_onnx))
    onnx.checker.check_model(model_proto)

    # Verify 25-step recurrent numerical parity against original TorchScript checkpoint
    sess = ort.InferenceSession(str(output_onnx), providers=["CPUExecutionProvider"])

    # Reset TorchScript hidden buffers to zero
    with torch.no_grad():
        scripted.hidden_state.zero_()
        scripted.cell_state.zero_()

    rng = np.random.default_rng(42)
    h_ort = np.zeros((1, 1, hidden_dim), dtype=np.float32)
    c_ort = np.zeros((1, 1, hidden_dim), dtype=np.float32)
    max_abs_diff = 0.0

    for _ in range(25):
        obs_np = rng.normal(0.0, 0.5, size=(1, obs_dim)).astype(np.float32)
        with torch.no_grad():
            pt_action = scripted(torch.from_numpy(obs_np)).numpy()

        ort_action, h_ort, c_ort = sess.run(
            ["action", "h_out", "c_out"],
            {"obs": obs_np, "h_in": h_ort, "c_in": c_ort},
        )
        diff = float(np.max(np.abs(pt_action - ort_action)))
        max_abs_diff = max(max_abs_diff, diff)

    print(f"Exported ONNX to {output_onnx} ({output_onnx.stat().st_size:,} bytes)")
    print(f"25-step recurrent parity max_abs_diff = {max_abs_diff:.3e}")
    if max_abs_diff >= 1e-5:
        raise RuntimeError(f"Parity check failed: max_abs_diff={max_abs_diff:.3e} >= 1e-5")
    print("PARITY CHECK PASSED (< 1e-5)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Unitree G1 motion.pt to ONNX")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/tmp/unitree_rl_gym/deploy/pre_train/g1/motion.pt"),
        help="Path to unitree_rl_gym deploy/pre_train/g1/motion.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("public/assets/g1_rl_locomotion.onnx"),
        help="Output ONNX file path",
    )
    args = parser.parse_args()
    export_and_verify(args.input, args.output)


if __name__ == "__main__":
    main()
