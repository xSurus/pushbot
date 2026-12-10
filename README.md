# PushBot: Unitree G1 browser dynamics workbench

**Live demo:** [schlieper.ch/pushbot](https://schlieper.ch/pushbot/) | **Write-up:** [schlieper.ch/writing/2026/12/pushbot](https://schlieper.ch/writing/2026/12/pushbot/)

![PushBot Unitree G1 with +36 ms counterfactual ghost and force X-ray](docs/images/ghost-xray.png)

Interactive browser-native humanoid dynamics workbench running the Unitree G1 (`g1_12dof.xml` and 27 CAD `.STL` meshes) inside MuJoCo WebAssembly at 500 Hz, controlled at 50 Hz by Unitree's pre-trained G1 recurrent LSTM locomotion policy via ONNX Runtime Web (WASM, CPU).

Observations are 47-dim proprioception, identical to upstream `deploy_mujoco.py`: no base linear velocity, height or contact inputs.

## Provenance

Code: MIT. public/assets/g1/** and public/assets/g1_rl_locomotion.onnx: Unitree BSD-3-Clause (see public/assets/g1/LICENSE).

The Unitree G1 model (`g1_12dof.xml`) and CAD meshes come from [`unitreerobotics/unitree_rl_gym`](https://github.com/unitreerobotics/unitree_rl_gym) under the BSD-3-Clause license (full license in [`public/assets/g1/LICENSE`](public/assets/g1/LICENSE)). The policy checkpoint `public/assets/g1_rl_locomotion.onnx` is exported from Unitree's `deploy/pre_train/g1/motion.pt` via [`scripts/export_real_g1_policy.py`](scripts/export_real_g1_policy.py), with numerical parity verified at max abs diff 2.38e-6 over 25 recurrent steps on random inputs.

Meshes decimated from the upstream unitree_rl_gym STLs for web delivery.

## What it does

PushBot runs two independent MuJoCo WASM `MjData` worlds and LSTM hidden states in lockstep. Whenever you shove the robot or throw a 2.5 kg box, PushBot snapshots the state into a translucent counterfactual ghost twin under a selectable deployment perturbation (`+36 ms Control Latency`, `0.30x Ice Floor`, `0.60x Weak Actuators`, `High IMU / Joint Noise`, or `Combined perturbation`). The orange ghost differs from the primary in one setting: +36 ms action delay (18 physics steps), 0.30x floor friction, 0.60x torque, or sensor noise (or a combined perturbation).

You can toggle a force and torque x-ray overlay to inspect 3D ground-reaction forces extracted from MuJoCo's pyramidal contact constraint forces (`efc_force`), per-joint torque utilization (`|tau_i| / tau_limit_i` across all 12 leg actuators), the LIPM instantaneous capture point (`xi = x_com + v_com / omega0`), the foot support polygon, and 60-frame 3D CoM and capture point trails.

Click and drag directly on the Unitree G1 to apply 3D shoves, throw 2.5 kg boxes at the torso or knees, steer locomotion velocity commands (`WASD` or sliders), and tune live control latency (0 to 60 ms), floor friction (0.2 to 1.5), actuator strength (0.5x to 1.0x), and sensor noise.

The push survival map runs a deterministic 16-direction x 5-impulse survival grid (worst case over 4 gait phases) comparing the Unitree G1 policy under nominal conditions (0 ms delay, mu = 1.0, 1.0x torque) against the current perturbed deployment conditions. Under the combined perturbation (+36 ms delay, mu = 0.45, 0.80x torque, sensor noise 0.03), average survivable push drops from 27.8 to 12.5 N·s (a 55.1% drop). Unitree's policy is weaker against pushes toward its right.

![Push survival map comparing nominal and combined perturbation](docs/images/survival-map.png)

## Local development

```bash
npm install
npm run dev
```

## Verification and tests

```bash
npm test
npm run build
```

To re-export the Unitree G1 policy from a local clone of `unitree_rl_gym`:

```bash
uv run --with torch --with onnx --with onnxruntime --with numpy \
  python scripts/export_real_g1_policy.py \
  --input /path/to/unitree_rl_gym/deploy/pre_train/g1/motion.pt \
  --output public/assets/g1_rl_locomotion.onnx
```

For deterministic 30 fps frame-by-frame video capture under `?capture=1`, see [`scripts/record_linkedin.mjs`](scripts/record_linkedin.mjs).
