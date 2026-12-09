# Results

All policy numbers are on the same development scenes (seeds 500–599, mixed layouts; 92 of the 100 layouts can be placed) unless stated. The per-episode records behind every closed-loop number are in [`results/closed_loop/`](../results/closed_loop); recount them with

```bash
PYTHONPATH=src python scripts/summarize_results.py results/closed_loop/*.jsonl
```

The method is in [METHOD.md](METHOD.md).

**Checkpoints.** Each SmolVLA run keeps two checkpoints: the lowest validation loss and the lowest aim error on held-out training layouts (`aim` / `val` in the file names). Where both were evaluated, both are reported. All predicted-grasp runs use the lowest-aim-error checkpoint of the grasp-input policy, which scores 59 / 92 with the expert's grasp.

**Held-out evaluation.** The reserved final seeds (50000+) have not been run. Every number here is a development-set number.

## Summary

| Policy | Success | Clean | Collided |
|---|---|---|---|
| Scripted expert (privileged: true meshes and poses) | 66 / 92 | 63 | 5 |
| SmolVLA + expert's grasp, lowest-aim-error checkpoint (upper bound) | 59 / 92 | 50 | 28 |
| same, lowest-validation-loss checkpoint | 63 / 92 | 55 | 27 |
| SmolVLA + RGB-D grasp head | 49 / 92 | 38 | 40 |
| SmolVLA + 3D per-point grasp head (completed points) | 47 / 92 | 36 | 44 |
| SmolVLA + 3D regression grasp head (completed points) | 44 / 92 | 35 | 36 |
| SmolVLA + simulator target-mask image (privileged) | 33 / 92 (27 other checkpoint) | 28 | 40 |
| Plain SmolVLA | 2 / 92 | 2 | 64 |
| Plain SmolVLA + language-model LoRA and grounding loss | 0–2 / 92 | 0–2 | 58–65 |
| Plain SmolVLA on single-object scenes, trained on them | 58 / 100 (54 other checkpoint) | 58 | 0 |

## Findings

1. **Plain SmolVLA cannot choose the instructed object.** Its first planned approach correlates 0.26 / 0.21 (x / y) with the offset to the target's grasp; swapping only the instruction moves the plan 8.6 cm (expert: 51 cm). The cause is not the number of objects (0 / 32 with 5 objects) and not a pipeline bug (rendering, state, replay and predictions match the recordings exactly). It is not drift either: the plan is already wrong at the first frame.
2. **It can find and pick a lone object** (58 / 100, aim correlation 0.98 / 0.99) and aims well when the target is highlighted (mask image: 4.1 cm aim error). The missing step is linking the instruction to an object.
3. **Given a grasp pose it executes almost like the expert** (64–68% vs 72%). The remaining gap is execution: 14 dropped objects vs the expert's 1, and 30% collisions vs 5%.
4. **Learned grasp models close most of that gap with nothing privileged** (47–53% for the best heads). The grasp lands on the instructed object in 88 / 92 scenes. Within 5 mm of the expert's grasp, success matches the expert's grasp (25 / 40 vs 28 / 40); beyond 10 mm it halves (10 / 31 vs 20 / 31). Mug and banana (several valid grasps) and small round objects cause most losses.
5. **Recovery-style fixes did nothing** for plain SmolVLA: DART 3, DAgger 3, state dropout + noise 3, cleaner labels 2–3 (of 92). The plan is wrong at the first frame, before any drift.
6. **3D tokens through zero-init injection were ignored:** a ±3 cm shift of the injected geometry changed the commanded motion by < 1 mm.
7. **Noise on the grasp input during training hurts:** 64% → 46% with the expert's grasp, 53% → 37% with the RGB-D grasp.
8. **Completion and confidence work but are not yet decisive:** 0.95 mm median error and calibration error 0.010 over whole episodes. But four cameras leave little occlusion (mean clutter occlusion 0.03–0.08), and confidence as a grasp-head input changed nothing.
9. **The language model can learn which object is meant; the action expert still ignores it.** With LoRA and a grounding loss on layers the action expert reads (10 / 13 / 15), those states mark the instructed object on 80–83% of first-frame camera views, and the mark moves with the instruction 81–87% of the time. Aim barely moved (correlation 0.34 / 0.30, instruction swap 11.6 cm vs the expert's 51 cm) and success stayed at 2 / 92.

## Environment and expert

| Expert run | Success | Clean |
|---|---|---|
| Single object, seeds 1000–1199 | 98.5% | 98.5% |
| 5-object clutter, seeds 1000–1199 | 87.5% | 86.0% |
| Mixed development scenes | 66 / 92 | 63 / 92 |
| Single-object development scenes | 100 / 100 | 100 / 100 |
| Random policy, seeds 1000–1199 | 0 / 200 | — |

Given a feasible top-down grasp, the expert succeeds 96–99% in every layout cell. At K = 12 only 56–58% of placed scenes have one, and 15–25% of 12-object seeds cannot be placed. Demo replay is bit-exact. The expert uses its own end-effector controller rather than a motion planner.

Demo sets: `mixed_v1` 1,365 episodes from 720 layouts (per cell K5 uniform / K5 near / K8 uniform / K8 near / K12 uniform / K12 near: 302 / 269 / 265 / 245 / 136 / 148), `dart_v1` 1,388, DAgger iteration 1 1,602 in total, `canon_v1` 1,409 (frames with both axes clipped 11% → 0%, rotation at its limit 29% → 17%), `single_v1` 1,371, `recovery_v1` 278.

## Occlusion

Clutter occlusion over 200 development scenes per cell, with counts in the bins low / medium / high (< 0.3, 0.3–0.6, 0.6–0.9), four cameras: 200/0/0 (K5 uniform), 196/4/0 (K5 near), 199/1/0 (K8 uniform), 196/4/0 (K8 near), 147/3/0 (K12 uniform), 166/4/0 (K12 near). Fewer cameras hide more of the object's own back (seen-alone fraction 0.76 → 0.51 → 0.39 for 4 / 2 / 1 cameras) but not more of it behind clutter. Only 0–2.6% of scenes hide ≥ 30% of the grasp-contact region. Because the scenes are so little occluded, no evaluation binned by occlusion was run.

## Completion and uncertainty

| Completion model (validation, 500 objects) | Mean error | Hidden-region error |
|---|---|---|
| A: no fusion, front + wrist cameras, 20 epochs (3 seeds) | 1.59 mm | 2.51 mm |
| B: 4 cameras pooled, no fusion, 20 epochs | 2.00 mm | 2.33 mm |
| C: 4-camera fusion, 20 epochs | 1.68 mm | 2.05 mm |
| A, 140 epochs (same wall-clock time as C) | 0.54 mm | 1.75 mm |

Fusion learns faster per epoch; whether it is better at convergence is open. Ablations (stem only, SigLIP features only, no cross-view loss) changed nothing at 20 epochs.

| Episode phase (136 held-out episodes) | First-frame model: median / ECE | Whole-episode model: median / ECE / AUROC |
|---|---|---|
| start | 0.63 mm / 0.007 | 1.05 mm / 0.018 / 0.96 |
| 50% | 1.77 mm / 0.083 | 0.77 mm / 0.013 / 0.93 |
| 75% (grasped) | 20.2 mm / 0.403 | 1.25 mm / 0.030 / 0.86 |
| 95% (lifted) | 35.0 mm / 0.625 | 1.11 mm / 0.006 / 0.92 |
| all | 2.94 mm / 0.225 | 0.95 mm / 0.010 / 0.92 |

ECE and AUROC are for c = P(error ≤ 5 mm). At τ = 5 mm, 91% of points qualify (median c 0.99); at τ = 1 mm, ECE is 0.091 and AUROC 0.69. Learned σ ranks errors far better than the distance to the nearest observed point (Spearman 0.46–0.61 vs 0.08) and better than MC-dropout (0.47). Recalibration makes even a useless heuristic look calibrated, so ranking and Brier skill are the measures that matter. On the learned mask, 81–100% of points lie on the target, and the completion differs from the simulator-mask completion by 1.4–3.8 mm.

Latency (A6000): target points 1.8 ms, target completion 3.0 ms, full-scene completion 12.9 ms, one SmolVLA chunk 314 ms (352 ms with the injection blocks).

## SmolVLA runs

| Run | Change | Success | Aim error | Aim corr x / y | Instruction swap |
|---|---|---|---|---|---|
| Plain SmolVLA | 1,365 mixed demos | 2 / 92 | 35.5 cm | 0.26 / 0.21 | 8.6 cm |
| State regularisation | state dropout 0.5 + noise 0.1 | 3 / 92 | | | |
| DART | noise-injected demos | 3 / 92 | | | |
| DAgger | one relabelling round | 3 / 92 | | | |
| Cleaner labels | `canon_v1` | 3 / 92 (2 other checkpoint) | 34.1 cm | 0.02 / 0.19 | 12.0 cm |
| Mask image | + simulator target mask (privileged) | 33 / 92 (27) | 4.1 cm | 0.97 / 0.99 | 48.2 cm |
| Grasp input | + expert's grasp (upper bound) | 59–63 / 92 | 2.6 cm | 0.99 / 1.00 | 49.6 cm |
| Grasp input + noise | 1 cm / 5 mm / 20° training noise | 42 / 92 (20) | 3.5 cm | 0.98 / 1.00 | 48.6 cm |
| Single object | `single_v1` | 58 / 100 (54) | 3.3 cm | 0.98 / 0.99 | n/a |
| Plain SmolVLA on single objects | no retraining | 0 / 100 | | | |
| LoRA + grounding | rank-16 LoRA on the language model; grounding heads at layers 8 / 12 / 16, weight 0.1 | 2 / 92 (0) | 32.1 cm | 0.20 / 0.26 | 11.0 cm |
| LoRA + grounding, heads on read layers | same, heads at layers 10 / 13 / 15 | 2 / 92 (both checkpoints) | 31.4 cm | 0.34 / 0.30 | 11.6 cm |

The expert's own instruction swap is 47–51 cm. Validation loss falls while aim stays at chance, which is why checkpoints are also selected by aim error. Plain SmolVLA by layout size: 0 / 32 (5 objects), 1 / 34 (8), 1 / 26 (12), against the expert's 25, 26, 15.

**Diagnosis of plain SmolVLA.** On six of its own training scenes the model saw images and states identical to the recordings, and the recorded actions replayed to success 6 / 6, yet the model failed all six. Blanking all cameras barely changed its x / y predictions (first-10-step error 0.016 / 0.029 → 0.018 / 0.040), while its z and gripper errors tripled.

**LoRA + grounding, heads at layers 8 / 12 / 16** (A40, 5.7 h, 13.4 GiB). The grounding heads' accuracy over all held-out frames rose to 90 / 93 / 98%, but that includes frames where the gripper is already at the target. On first frames only (`experiments/grasp_models/grounding_probe.py`, 141 held-out episodes, 557 camera views):

| Layer | Top token on the instructed object | Top token on another target of the same layout (instruction swap) | Top token unchanged by the swap |
|---|---|---|---|
| 8 | 44% | 37% | 71% |
| 12 | 49% | 34% | 67% |
| 16 | 78% | 22% | 15% |

The link between instruction and object forms only after layer 12. The action expert reads each language-model layer's keys and values, computed from that layer's input, so it sees layer 12's output (weak, mostly instruction-independent) but never layer 16's output, where the mark is.

**LoRA + grounding, heads at layers 10 / 13 / 15** (RTX PRO 6000, 1.8 h). First frames, both checkpoints:

| Layer | Top token on the instructed object | On another target after the swap | Unchanged by the swap |
|---|---|---|---|
| 10 | 82% | 22–24% | 13–17% |
| 13 | 80–83% | 22–24% | 14–19% |
| 15 | 81–83% | 22–24% | 15–17% |

So the states the action expert attends to now carry an instruction-dependent mark on the target, about as accurate as the 8 × 8 token grid allows, yet the commanded approach still does not follow it.

**8 × 8 token check** (`experiments/grasp_models/grid_probe.py`): a mask head trained on the SigLIP features regrouped into SmolVLA's 8 × 8 token layout picks the right object 77–79% of the time (100% on the 32 × 32 grid), worst on 12-object uniform layouts (56–61%). The coarse grid costs something, but does not explain chance-level aim.

## Grasp models

Offline, 136 held-out episodes ([`results/grasp_models/`](../results/grasp_models), [`results/scripted_controller_panel/depth_offline.json`](../results/scripted_controller_panel/depth_offline.json)):

| Grasp model | xy median | z median | yaw median | xy ≤ 10 mm |
|---|---|---|---|---|
| RGB heatmap head | 11.6 mm | 9.3 mm | 43° | |
| RGB + depth refiner | 2.2 mm | 2.9 mm | 43° | |
| 3D regression: observed / + completed / + confidence | 4.8 / 4.6 / 4.5 mm | 3.2 / 2.7 / 3.3 mm | 34 / 35 / 36° | 76 / 79 / 79% |
| 3D per-point: + completed / + confidence | 4.0 / 4.0 mm | 3.3 / 2.9 mm | 30 / 33° | 81 / 85% |

Target mask head: the instructed object covers most predicted pixels in 136 / 136 episodes (pixel recall 0.94, precision 0.71). Yaw errors are large because the expert's yaw is nearly arbitrary on round objects.

Driving SmolVLA (92 development scenes; xy error against the expert's planned grasp):

| Grasp source | Success | Collided | xy median | > 30 mm | On instructed object |
|---|---|---|---|---|---|
| RGB-D head | 49 | 40 | 2.8 mm | 9 | |
| 3D regression: observed / completed / confidence | 44 / 44 / 45 | 34 / 36 / 38 | 9.1 / 7.7 / 7.2 mm | 13 / 12 / 13 | |
| 3D per-point: completed / confidence | 47 / 43 | 44 / 39 | 6.0 / 6.8 mm | 12 / 12 | 88 / 92 |
| Noise-trained SmolVLA: RGB-D / 3D regression / per-point completed / per-point confidence | 34 / 32 / 32 / 31 | | | | |

Per-point head by grasp error (its success vs the expert's grasp on the same scenes): < 5 mm 25 / 40 vs 28 / 40; 5–10 mm 12 / 21 vs 11 / 21; 10–30 mm 7 / 19 vs 12 / 19; > 30 mm 3 / 12 vs 8 / 12. Mugs: 2 / 6 vs 6 / 6 (the heads pick another rim or handle point about 5 cm from the expert's). Wrong-object picks: 4 / 92 (two strawberries with confidence 0.01 and 0.11, a banana, a mug). Scenes above the median confidence succeed 53–56%, below it 43%.

With a scripted controller instead of SmolVLA (diagnostic, 24-episode panel, [`results/scripted_controller_panel/`](../results/scripted_controller_panel)): expert grasp 24 / 24 clean; RGB head 11 clean, + true yaw 14, + true position 16; RGB + depth 13 and 14 (vs 12); plain SmolVLA 0 / 24. Live RGB-D picker: 7 of 11 placeable scenes (6 clean).

## 3D-token arms (E1, E2, E2U)

Trained 2,000 steps × batch 8 on 278 recovery demos, with the simulator mask image; 37 held-out pairs, two hardware replicas each:

| Arm | Normal start | Near-miss start |
|---|---|---|
| E1, normal demos | 3 / 37, 3 / 37 | 3 / 37, 3 / 37 |
| E1, + recovery demos | 1 / 37, 0 / 37 | 5 / 37, 4 / 37 |
| E2 | 0 / 37, 0 / 37 | 6 / 37, 6 / 37 |
| E2U | 1 / 37, 1 / 37 | 6 / 37, 5 / 37 |
| E2U + supervised grasp head | 2 / 37 | 5 / 37 |

From near-miss starts they stay ~36 mm off after 10 steps. Centring the gripper first with a hand-written controller raised near-miss success from 5 / 17 to 10 / 17. A small 750-step pilot (RGB, mask image, E1; 14 paired episodes each) had 0 successes.

## Open work

1. A geometry-conditioned comparison (`experiments/grasp_models/{policy_clouds,train_policy_clouds,eval_policy_clouds,report_policy_clouds}.py`) is implemented but not yet evaluated: the grasp-input SmolVLA fine-tuned with predicted grasps alone, + observed points, + completed points, + confidence, with removal and shuffling controls.
2. Make the action expert use the grounding mark: a loss on its own states (`--target-weight`, implemented, not yet evaluated), or feed the grounding map in explicitly, as the mask image was.
3. Check whether the heads' mug and banana grasps are valid by executing them with the expert's controller.
4. Fall back to the RGB-D grasp when the 3D path's confidence is near zero.
5. Final numbers on the held-out seeds 50000+.

**Limits:** simulation only; seen objects; 19 instruction names, not free language; the expert's top-down grasps cap the data (it fails 28% of development scenes); one training seed per run; occlusion not stressed.
