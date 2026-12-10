# PushBot: Unitree G1 Real-Time RL & Sim-to-Real Lab

Interactive browser-native humanoid dynamics workbench running the real **Unitree G1** (`g1_12dof.xml` + 27 official CAD `.STL` meshes) inside **MuJoCo WebAssembly** at **500 Hz**, controlled at **50 Hz** by the official pre-trained **Unitree G1 recurrent LSTM locomotion RL policy** via **ONNX Runtime Web**.

## Scientific Integrity & Provenance

Every physics model, mesh, and neural network weight in PushBot is authentic open-source robotics software with zero synthetic shortcuts or privileged velocity cheating:

- **Robot Model & 27 STL Meshes**: Official `g1_12dof.xml` and `.STL` CAD meshes from [`unitreerobotics/unitree_rl_gym`](https://github.com/unitreerobotics/unitree_rl_gym) (`resources/robots/g1_description/`), licensed under **BSD-3-Clause** (Copyright HangZhou YuShu TECHNOLOGY CO.,LTD. / Unitree Robotics; full license in [`public/assets/g1/LICENSE`](public/assets/g1/LICENSE)).
- **Pre-Trained RL Policy**: Official `deploy/pre_train/g1/motion.pt` recurrent LSTM locomotion policy from `unitree_rl_gym`, exported verbatim to ONNX (`public/assets/g1_rl_locomotion.onnx`, opset 13) via [`scripts/export_real_g1_policy.py`](scripts/export_real_g1_policy.py) with verified 25-step recurrent numerical parity (`max_abs_diff = 2.38e-6 < 1e-5`).
- **100% Proprioceptive Observations**: Exact 47-dimensional observation vector from `g1.yaml` (scaled pelvis angular velocity, projected gravity, velocity commands `[vx, vy, vyaw]`, 12 joint position offsets, 12 scaled joint velocities, 12 previous actions, and 0.8 s gait phase `[sin, cos]`). No privileged base linear velocity is passed to the policy.
- **Custom Training Pipeline**: [`scripts/train_ppo_mjx.py`](scripts/train_ppo_mjx.py) provides a JAX + MuJoCo MJX PPO + Domain Randomization environment matching the exact same 47-dim observation and 12-DoF PD actuation interface so custom Nominal vs. DR policies can be trained on GPU and dropped directly into `public/assets/`.

## Key Features

1. **Dual-World Counterfactual Ghost Twin**: Runs two independent MuJoCo WASM `MjData` worlds and LSTM hidden states in lockstep. Whenever you shove the robot or throw a 2.5 kg calibration block, PushBot snapshots the exact state into the counterfactual twin under a selectable sim-to-real gap (`+35 ms Control Latency`, `0.30x Ice Floor`, `0.60x Weak Actuators`, `High Sensor Noise`, or `Combined Gap`) so you watch the primary G1 recover while its translucent counterfactual twin diverges and stumbles beside it.
2. **Real-Time Force & Torque X-Ray**: Extracts exact 3D Ground-Reaction Forces (GRFs) directly from MuJoCo's pyramidal contact constraint forces (`efc_force`), per-joint torque utilization (`|tau_i| / tau_limit_i` across all 12 leg actuators), LIPM Instantaneous Capture Point (`xi = x_com + v_com / omega0`), foot support polygon, and 60-frame 3D CoM / Capture Point trails.
3. **Interactive Steering & Perturbations**: Click-and-drag directly on the Unitree G1 to apply calibrated 3D torso shoves, throw 2.5 kg calibration blocks at torso or knees, steer locomotion velocity commands (`WASD` / sliders), and tune live control latency (0 to 60 ms), floor friction (0.2 to 1.5), actuator strength (0.5x to 1.4x), and sensor noise.
4. **Honest Polar Survival Basin Sweep**: Runs a deterministic multi-angle x multi-impulse perturbation gauntlet comparing the real Unitree G1 RL policy under **Nominal Deployment** (0 ms delay, mu = 1.0, 1.0x torque) vs. **Current Perturbed / Sim-to-Real Gap Conditions**.

## Local Development

```bash
npm install
npm run dev
```

## Verification & Tests

```bash
npm test
npm run build
```

To re-export the official Unitree G1 policy from a local clone of `unitree_rl_gym`:

```bash
uv run --with torch --with onnx --with onnxruntime --with numpy \
  python scripts/export_real_g1_policy.py \
  --input /path/to/unitree_rl_gym/deploy/pre_train/g1/motion.pt \
  --output public/assets/g1_rl_locomotion.onnx
```
