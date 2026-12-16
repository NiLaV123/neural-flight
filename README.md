# Neural Flight

A neural network that learns to fly a bird-like creature through rings. The bird is controlled one surface at a time (each wing's flap, sweep and twist, plus the tail's pitch, tilt and spread), and its flight is physically simulated: rigid-body momentum and rotation, with lift and drag on every wing segment. There is no scripted thrust; the bird has to discover flapping to stay up.

- `bird_env.py`: batched simulator with native CPU, Metal, CUDA and PyTorch backends
- `train.py`: PPO training (with symmetry augmentation, GRU policies, and domain randomization)
- `evolve.py`: parallel bird morphology evolution & co-evolution
- `hub.py`: single-window desktop app using PySide6 (with multi-run comparison charts and Evolve tab)
- `flight_view.py`: native 3D flight display (with articulated wrist folding)
- `jobs.py`: checkpoint discovery, training, evolution and recording jobs
- `live.py` and `replay.py`: live simulation and recording

## Quick start

On macOS, double-click **Neural Flight.app** in this folder. Keep it alongside the source files. You can also launch from a terminal.

```bash
./start.sh        # macOS / Linux
start.bat         # Windows
```

The first launch creates a Python environment and downloads PyTorch, NumPy and Qt. Allow a few minutes. After setup the app works offline. It opens a live flight from the bundled checkpoints without a browser or local server.

- **Fly** to choose a run and checkpoint. Press **Watch flight** to switch the viewer. Drag to orbit, scroll to zoom, or double-click to reset. Select **Joints** to inspect control angles.
- **Train** to configure a new policy. Use **Continue training** on the Fly tab to inherit a checkpoint’s bird and physics. A blank name creates a separate run. Specify an existing run’s name to continue in that folder from one of its checkpoints.
- **Jobs** to inspect output and stop a job. Closing the window also stops training and recording. Saved checkpoints remain available.
- **Record selected checkpoint** to simulate one or more birds. The recording opens when ready. Pause, seek, change speed or switch birds in the playback bar. Saved recordings live in `replays/`. The app can also read data from older HTML replays there without executing the page.

The charts follow the run selected under Fly. Watching training follows its latest checkpoint as new ones are saved.

### Windows and NVIDIA GPUs

Training runs on NVIDIA GPUs through CUDA, on Windows and Linux.

- **Windows:** `start.bat` needs Python 3 from python.org with "Add python.exe to PATH" ticked. Every time it starts, `setup_env.py` checks that PyTorch can actually run on your NVIDIA GPU. If it can't, for example because a CPU-only build was installed or the build is too old for the card, it reinstalls the right CUDA build automatically, picked from your driver's CUDA version. RTX 50-series cards need a driver that supports CUDA 12.8 or newer, and the script tells you if yours is too old. The hub's top bar should show **CUDA**. It warns you if an NVIDIA GPU is present but unused.
- **`torch.compile`:** the Windows launcher selects the Triton version that matches PyTorch. Training reports which parts compiled successfully and falls back to eager PyTorch if a compiler is unavailable. The first iteration includes compiler warm-up. Use `--no-compile` for short smoke tests and compare later iterations when measuring throughput.
- **Linux:** the default `pip install torch` already includes CUDA, so `./start.sh` works as is.

## Native acceleration

The default `wings-v2` and legacy `massless` models use the hand-written solver in `flight_kernel.h` when available. They keep the same physics substeps and checkpoint format. The solver factors the coupled mass matrix and handles joint impacts with a constrained solve. Floating-point rounding and the order of random draws can change trajectories and training results.

- Apple GPU training uses Metal through `torch.mps.compile_shader` when available.
- On macOS and Linux, the CPU backend builds on first use with Clang and caches the library in `__pycache__/`. Single-bird macOS inference also uses Accelerate.
- Soaring and energy budgets run in the native solver with `wings-v2`. The `wings-v1` model, CUDA and unsupported platforms use the PyTorch implementation. Set `NEURAL_FLIGHT_NATIVE=0` to force PyTorch. The training flag `--no-compile` controls `torch.compile` independently.

Run these from the project directory to compare the original eager PyTorch simulation and the native code on the same machine.

```bash
.venv/bin/python benchmark.py
.venv/bin/python benchmark.py --device mps --birds 1024 --steps 20
```

The benchmark reports median time per control step after warm-up, first with fixed actions and then with a deterministic policy. It excludes application startup, drawing, file output, and PPO updates. The viewer stays paced at real time.

## Bird species

| Species | Mass | Wingspan | Character |
|---|---|---|---|
| `sparrow` | 30 g | 0.24 m | tiny and light, can beat its wings very fast |
| `pigeon` | 350 g | 0.66 m | agile all-rounder |
| `hawk` | 0.8 kg | 1.2 m | the original bird |
| `eagle` | 4.5 kg | 2.1 m | broad wings, slow powerful beats |
| `albatross` | 8.5 kg | 3.0 m | long thin wings, needs speed |

Each species gets its own size, inertia, wing and tail area, muscle strength, launch speed, ring spacing and smallest ring size. All of these scale from a few measurements in `SPECIES` in `bird_env.py`, so adding a new bird takes one line. A policy only flies the species it was trained on, so each species needs its own training run:

```bash
.venv/bin/python train.py --species eagle --out runs/eagle
```

## How the simulation works

- **Rigid body:** each bird (0.8 kg for the hawk) with gravity, momentum, an inertia tensor and Euler's rotation equations, integrated at 200 Hz.
- **Blade-element aerodynamics:** each wing is split into 3 segments, plus one surface for the tail. The airflow each segment feels includes the bird's motion, its rotation, and the segment's own motion from the joints, so a downstroke really pushes air. Lift and drag come from the angle of attack, with a stall model.
- **Wing physics** (`--physics`):
  - `wings-v3`: articulated folding wings. Adds left/right wrist fold joints (11 controls) so birds can tuck their outer wings on the upstroke or during high-speed dives, dynamically reducing wing area and moment of inertia inside the coupled 12-DOF solver.
  - `wings-v2` (default): full wing dynamics. Each wing has mass (7% of the bird) spread along its span and chord. Flap, sweep and twist are all driven by torque-limited muscles, against the wing's inertia, its aerodynamic load and its weight. Lift acts just behind the twist axis, so the air pushes on the twist too. The body and wings are solved together each physics step as one 12-degree-of-freedom system: body translation and rotation plus six wing joints. That covers recoil, the time-varying inertia tensor, and centrifugal, Coriolis and gyroscopic coupling. When a wing hits its joint stop, the body takes up the wing's momentum. Muscle work is reported as flapping power.
  - `wings-v1`: the earlier, simpler model. Flap and sweep have mass and momentum, and twist is a servo.
  - `massless`: the original model, with ideal servo joints and massless wings. The checkpoints in `checkpoints/` and `runs/fresh/` use it.
  - Every checkpoint remembers its physics and keeps working with it.
- **Generalist policies & morphology evolution**: Train with `--species generalist` to learn one morphology-conditioned policy across all five species and randomized wing shapes, then fly it on any species (`live.py --species albatross`) or evolve optimal custom birds (`evolve.py --ckpt runs/generalist/best.pt --objective efficiency`) for agility, efficiency, or speed.
- **Smarter learning**:
  - `--symmetry`: exact left-right sagittal mirror augmentation during PPO updates (~2× effective sample diversity and symmetric flight).
  - `--recurrent`: GRU recurrent policy for inferring wind/gusts and remembering flight context.
  - `--domain-rand`: turbulent Ornstein-Uhlenbeck wind gusts plus per-episode air density and left/right muscle perturbations.
- **Energy budget** (`--energy-budget`): the bird starts with a reserve of 2,500 J per kg. Muscle work and a resting metabolism drain it, and each ring passed restores 20%. When the reserve runs out, the muscles drop to 10% strength, so the bird has to glide.
- **Soaring** (`--soaring`): adds wind and rising air. Each episode gets a random wind of up to 7 m/s at 10 m height, with a realistic boundary-layer profile that is stronger higher up. Rising thermals form and dissipate around the bird, and the air sinks gently between them. The bird feels the wind, and its observations include the nearest thermal. Combine soaring with the energy budget to reward birds that gain height in thermals instead of flapping.
- **Task:** fly through a ring (crossing its plane inside the radius, from the correct side). A new ring then appears 18–35 m ahead at a random angle and height.
- **Reward:** progress toward the ring, +10 for each pass, −5 for a crash, and a small penalty on control effort. `--energy-cost` can also charge for the muscles' work, which pushes the bird toward an efficient wingbeat.

## Training

```bash
uv venv && uv pip install -r requirements.txt
.venv/bin/python train.py                                  # hawk with full wing dynamics
.venv/bin/python train.py --resume checkpoints/latest.pt   # continue a run
```

For faster training on Apple Silicon, choose **Train → Preset → High throughput** for a new run. This selects **Shallow**, 8,192 parallel birds and 300 iterations. Species, physics, soaring and energy settings remain selectable. The following command uses that preset for a soaring eagle.

```bash
.venv/bin/python train.py --network shallow --envs 8192 --iters 300 --species eagle --soaring --energy-budget --out runs/eagle_fast
```

Choose an unused output folder. **Standard** uses hidden layers of 256, 256 and 128 units. **Compact** uses 64, 64 and 32. **Shallow** uses a single 32-unit hidden layer for each of the actor and critic. Smaller networks and larger training batches can change how quickly the policy learns and how well it flies. Check rings per episode alongside steps per second.

Continuing a checkpoint preserves its network. Older checkpoints use Standard. On Metal, the solver uses 3×3 blocks for the coupled wing equations. PPO gathers observations, samples actions and calculates the clipped loss and its gradients in Metal. All networks use four PPO epochs and 16,384 samples per minibatch by default. For a throughput experiment, try `--mb-size 32768`. This halves the number of optimizer updates per full rollout on the high throughput preset and can slow learning. The steps/sec readout averages over the logging interval and counts each bird once per control step.

The training setup:

- **8,192 birds** fly in parallel, with Metal on supported Macs or PyTorch on other GPUs.
- **PPO** with GAE, adaptive learning rate and running observation normalisation.
- **Ring curriculum:** rings start at 4 m radius and shrink to 2 m as the birds improve.
- **Learning speed:** it learns to fly through rings in about 150–200 iterations (around 10 minutes).

`latest.pt` is saved after iteration 0, every 10 iterations after that, and at the end of the run. Even a short run with no completed episodes leaves a checkpoint for replay or resuming. Episode metrics appear once birds complete episodes. `--resume` starts at the iteration after the one stored in the checkpoint, and `--iters` sets how many additional iterations to train.

On macOS, use `caffeinate -i` so the machine doesn't sleep mid-run.

## Replays

```bash
.venv/bin/python replay.py --ckpt runs/fresh/iter_300.pt --birds 4 --seconds 60 --out replays/replay.json
```

This saves a JSON recording for the desktop viewer. `runs/fresh/make_replays.sh` makes one for every snapshot.

## Known simplifications

- Each wing segment's mass is modelled as two point masses, and the tail has no mass.
- The wing integrator is first order. With very violent flapping it loses a little momentum, which shrinks with smaller time steps.
- Wind is sampled at the bird's position rather than per wing segment, and thermals are smooth columns without turbulence.
- With massless wings, the learned gait is a fast flutter at about 11 Hz.
