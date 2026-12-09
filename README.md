# 3D-SmolVLA

Language-specified object picking from cluttered tables with [SmolVLA](https://huggingface.co/lerobot/smolvla_base), a 3D perception path (multi-view fusion, point completion, calibrated confidence) and learned grasp models. Simulation only: ManiSkill 3, Franka Panda, YCB objects.

A robot gets an instruction such as "pick up the mug" and must grasp and lift that object from among 5, 8 or 12 objects on a table, seen by four cameras (front, left, right, wrist).

## Results

Pick success on the same 92 cluttered development scenes (seeds 500–599; 8 of the 12-object layouts cannot be placed):

| Policy | Test-time inputs | Success | 95% CI | Clean¹ |
|---|---|---|---|---|
| Scripted expert | true meshes and poses (privileged) | 66 / 92 | 62–80% | 63 |
| SmolVLA + expert's grasp (upper bound) | cameras, instruction, state + the expert's grasp | 59–63 / 92² | 54–77% | 50–55 |
| **SmolVLA + learned RGB-D grasp head** | cameras, depth, instruction, state | **49 / 92** | 43–63% | 38 |
| SmolVLA + learned 3D grasp path (mask → completion + confidence → per-point grasp head) | cameras, depth, instruction, state | 47 / 92 | 41–61% | 36 |
| Plain SmolVLA | cameras, instruction, state | 2 / 92 | 1–8% | 2 |

¹ Success without touching any other object. ² The two checkpoints of the same run (lowest aim error / lowest validation loss); the learned-grasp rows use the first.

What we found:

- **Plain SmolVLA cannot tell which object the instruction names.** Its first planned approach barely correlates with the target (0.26 / 0.21 in x / y), and swapping only the instruction moves the plan 8.6 cm where the expert's moves 51 cm. With a single object on the table it picks 58 / 100.
- **Given a grasp pose, SmolVLA picks almost as well as the expert.** The pose enters as five extra state numbers. A separate learned model can supply it from the cameras and the instruction, so nothing privileged reaches the policy at test time, and most of the gap to the upper bound closes.
- **What did not help plain SmolVLA:** DART, DAgger, state regularisation, cleaner labels (2–3 / 92 each), 3D tokens injected into the action expert (ignored), and LoRA + a grounding loss on the language model. That last one taught the language model to mark the instructed object on 80–83% of camera views, but the action expert still did not follow it.
- **Completion and confidence work offline but don't yet matter for picking:** 0.95 mm median completion error and calibration error 0.010 over whole episodes. With four cameras these scenes are barely occluded, so the extra geometry has little to add.

All numbers are development-set numbers; the reserved final seeds (50000+) have not been run. Every closed-loop number can be recounted from the per-episode records in [`results/`](results):

```bash
PYTHONPATH=src python scripts/summarize_results.py results/closed_loop/*.jsonl
```

Full results, including every negative result: [docs/RESULTS.md](docs/RESULTS.md). How it works: [docs/METHOD.md](docs/METHOD.md). What each part of the code does: [docs/CODE.md](docs/CODE.md).

## Pipeline at test time

```
4 cameras (RGB-D) + instruction
   │
   ├─ frozen SigLIP features ─┬─ RGB-D grasp head: heatmaps in 3 views → 3D grid → depth refiner ──┐
   │                          └─ target mask head → target points → fusion + completion + confidence │
   │                                                → 3D grasp head ────────────────────────────────┤
   │                                                                          grasp (x, y, z, yaw)  │
   ▼                                                                                                 ▼
SmolVLA (frozen vision-language model + fine-tuned action expert)  ◄── 5 grasp numbers in the state ─┘
   │
   ▼
50-step action chunk (end-effector deltas), execute 10, replan
```

The grasp models run once on the first frame; SmolVLA makes every movement. The scripted expert and the simulator's masks and meshes are used only to create training data and labels.

## Repository layout

| Path | Contents |
|---|---|
| `src/smolvla3d/envs` | the `OUAPickClutter-v0` task: seeded layouts, target and instruction, four cameras, success and collision logic |
| `src/smolvla3d/experts` | privileged top-down grasp planner and phase controller (training data), DART noise, DAgger labeller |
| `src/smolvla3d/perception`, `fusion`, `completion`, `uncertainty` | back-projection, occlusion measures, multi-view fusion, point completion, σ head, isotonic confidence |
| `src/smolvla3d/vla` | SmolVLA data and agents, grasp input, aim check, LoRA + grounding, 3D tokens and zero-init injection |
| `src/smolvla3d/eval`, `data`, `utils` | closed-loop rollouts and statistics, the HDF5 demo format, paths |
| `scripts/` | entry points: record demos, train and evaluate SmolVLA, build / train / calibrate completion, measurements |
| `experiments/grasp_models` | target mask head, RGB-D grasp head, 3D grasp heads, SmolVLA driven by predicted grasps, probes |
| `experiments/{recovery,small_layouts,grounded_pick,report}` | 3D-token arm evaluation, completion data splits, a scripted-controller picker, report figures |
| `configs/` | demo sets (`mixed_v1`, `canon_v1`, `dart_v1`, `single_v1`), DAgger, occlusion measurement |
| `results/` | per-episode records and reports behind the reported numbers |
| `tests/` | unit tests for every library module |

## Setup

Two conda environments, because ManiSkill and LeRobot pin different stacks. The package itself has no dependencies of its own (`pip install -e .` is optional; the commands below use `PYTHONPATH=src`).

```bash
# simulation, perception, completion, confidence
conda create -n smolvla3d python=3.10 -y && conda activate smolvla3d
pip install -r envs/smolvla3d.txt

# SmolVLA (also has ManiSkill, for closed-loop evaluation)
conda create -n smolvla3d-vla python=3.12 -y && conda activate smolvla3d-vla
pip install -r envs/smolvla3d-vla.txt

# where demos, checkpoints and outputs go (default ./smolvla3d_data)
export SMOLVLA3D_ROOT=/path/with/space/smolvla3d_data HF_HOME=$SMOLVLA3D_ROOT/hf_cache PYTHONPATH=src
```

- **GPU:** CUDA compute capability ≥ 7.5 with Vulkan (the simulator renders on the GPU). Used: A40, A6000, A100, RTX PRO 6000, RTX 3090. V100 does not work with these CUDA 13 builds.
- **Assets:** ManiSkill downloads the YCB models on first use (`python -m mani_skill.utils.download_asset ycb`).
- **Disk:** the `mixed_v1` demos take ~57 GB; each other demo set takes 13–61 GB.

## Testing

```bash
PYTHONPATH=src python -m unittest discover -s tests -t .
```

Run it in both environments. On a machine without a GPU or without LeRobot, the tests that need them skip themselves (24–26 of 181); the rest run on a CPU in seconds.

To check the reported numbers without a GPU, recount them from the shipped episode records (see [Results](#results)).

## Reproducing the main result

Development scenes are seeds 500–599; demos use seeds 20000+; seeds 50000+ are reserved for a final evaluation. Every training script checkpoints and resumes (`--resume`), and most accept `--smoke` for a two-minute end-to-end check.

**1. Record expert demos** (`smolvla3d`, GPU). `mixed_v1` is 720 layouts (seeds 21000–21719), recorded in shards of 60:

```bash
for s in $(seq 21000 60 21660); do
  python scripts/record_demos.py --config configs/demos/mixed_v1.yaml --seed-start $s --num-attempts 60 \
      --out $SMOLVLA3D_ROOT/data/demos/mixed_v1/ouapick_mixed_v1_s$s-$((s + 59)).h5
done
```

**2. Train SmolVLA** (`smolvla3d-vla`, one GPU, 2–6 h). Add `--oracle-waypoint` for the grasp-input policy; leave it out for plain SmolVLA:

```bash
python scripts/train_smolvla.py --cameras C4 --demos $SMOLVLA3D_ROOT/data/demos/mixed_v1/*.h5 --oracle-waypoint \
    --batch-size 32 --steps 20000 --lr 1e-4 --warmup 1000 --val-every 1000 --val-batches 16 --save-every 500 \
    --aim-episodes 64 --seed 0 --resume --out-dir $SMOLVLA3D_ROOT/outputs/smolvla/e0_c4_oracle_b32_s20k
```

**3. Train the RGB-D grasp head and the target mask head** (`smolvla3d-vla`, GPU; the mask head also trains on a CPU). `prepare.py` caches frozen SigLIP features; it loads them from any SmolVLA checkpoint fine-tuned from `smolvla_base`, since the vision encoder is never trained (path set in `prepare.py`):

```bash
python experiments/grasp_models/prepare.py      # features + labels for every mixed_v1 layout
python experiments/grasp_models/train.py        # multi-view heatmap + yaw head, layout split
python experiments/grasp_models/observed.py     # depth refiner
python experiments/grasp_models/target_mask.py  # instruction-conditioned target mask
```

**4. Completion + confidence, then the 3D grasp heads** (only needed for the 3D grasp path):

```bash
R=$SMOLVLA3D_ROOT/outputs/trajectory_conf_v1
python experiments/small_layouts/prepare.py                                   # demo splits (smolvla3d)
for split in train val calibration; do
  python scripts/build_completion_from_demos.py --demos experiments/small_layouts/inputs/$split.h5 --out-dir $R/data/$split  # smolvla3d
  python scripts/precompute_vision_features.py --split-dir $R/data/$split                                              # smolvla3d-vla
done
python scripts/train_completion_mv.py --data-root $R/data --model fused --features both --epochs 20 --batch-size 16 \
    --cameras base_camera left_camera right_camera hand_camera --seed 0 --out-dir $R/model                            # smolvla3d
python scripts/fit_confidence.py --checkpoint $R/model/best.pt --data-root $R/data --split calibration --out-dir $R/conf
python experiments/grasp_models/grasp_data.py                                 # smolvla3d-vla
python experiments/grasp_models/grasp_head.py --head vote                     # per-point head; omit --head for regression
```

**5. Evaluate** on the development scenes:

```bash
# expert / plain SmolVLA / SmolVLA + expert's grasp (scripts/eval_policy.py)
python scripts/eval_policy.py --policy expert --layout-config configs/demos/mixed_v1.yaml \
    --seed-start 500 --num-episodes 100 --name expert --out-dir $SMOLVLA3D_ROOT/outputs/eval
python scripts/eval_policy.py --policy smolvla --checkpoint $SMOLVLA3D_ROOT/outputs/smolvla/e0_c4_oracle_b32_s20k/policy_best_aim \
    --obs-mode rgb --n-action-steps 10 --layout-config configs/demos/mixed_v1.yaml \
    --seed-start 500 --num-episodes 100 --name expert_grasp --out-dir $SMOLVLA3D_ROOT/outputs/eval

# SmolVLA driven by a learned grasp model: --source rgbd | grasp3d_<arm> | grasp3dvote_<arm>
python experiments/grasp_models/predicted_oracle.py --source rgbd \
    --checkpoint $SMOLVLA3D_ROOT/outputs/smolvla/e0_c4_oracle_b32_s20k/policy_best_aim \
    --out $SMOLVLA3D_ROOT/outputs/eval/predicted_rgbd
```

The other SmolVLA variants in [docs/RESULTS.md](docs/RESULTS.md) use the same training command with one change each: `--cameras C4M` (mask image), `--waypoint-noise 0.01 0.005 20`, `--state-dropout 0.5 --state-noise-std 0.1`, `--lora-rank 16 --ground-weight 0.1 --ground-layers 10 13 15`, or another demo set (`dart_v1`, `canon_v1`, `single_v1`, or `mixed_v1` plus DAgger data from `scripts/dagger_rollouts.py`).

## Limitations

Simulation only; objects seen in training; 19 instruction names rather than free language; the expert's top-down grasps cap the data (the expert itself fails 28% of the development scenes); one training seed per run; occlusion is not stressed by these scenes.

## License

[MIT](LICENSE). SmolVLA / LeRobot, ManiSkill and the YCB object models are used under their own licenses.
