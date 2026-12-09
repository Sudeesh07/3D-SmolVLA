# Code guide

What each part of the repository does and how the parts connect. The method behind them is in [METHOD.md](METHOD.md).

## How the pieces fit

```
configs/demos/*.yaml ──► scripts/record_demos.py ──► demos (HDF5, src/smolvla3d/data/demo_io.py)
                         (privileged scripted expert)        │
                                                             ├──► scripts/train_smolvla.py ──► SmolVLA checkpoints
                                                             │
                                                             ├──► experiments/grasp_models/prepare.py, train.py, observed.py,
                                                             │    target_mask.py ──► RGB-D grasp head, target mask head
                                                             │
                                                             └──► scripts/build_completion_from_demos.py
                                                                  + precompute_vision_features.py
                                                                  ──► scripts/train_completion_mv.py ──► completion model
                                                                  ──► scripts/fit_confidence.py ──► confidence calibrator
                                                                        │
                       experiments/grasp_models/grasp_data.py, grasp_head.py ──► 3D grasp heads

Evaluation:  scripts/eval_policy.py                    expert, random or a SmolVLA checkpoint on seeded scenes
             experiments/grasp_models/predicted_oracle.py  grasp-input SmolVLA driven by a learned grasp model
             scripts/summarize_results.py                recount success rates from the episode files
```

Two Python environments are used, because ManiSkill's renderer and LeRobot pin different stacks: `smolvla3d` (Python 3.10) for simulation, perception, completion and confidence, and `smolvla3d-vla` (Python 3.12) for anything that loads SmolVLA. Every module under `src/smolvla3d` that both need imports with numpy / torch only. Generated files go under `$SMOLVLA3D_ROOT` (`src/smolvla3d/utils/paths.py`).

## `src/smolvla3d` (the library)

### `envs/`: the task
| File | What it does |
|---|---|
| `ouapick.py` | Registers `OUAPickClutter-v0` and `OUAPickSingle-v0` (ManiSkill 3): seeded YCB layouts, target and instruction, four cameras, success / collision / displacement bookkeeping, and the `target_slot` reset option for instruction swaps on an unchanged scene. |
| `layout.py` | Seeded, collision-free placement of upright objects (rectangle footprints, separating-axis test), uniform or near-target. Pure numpy. |
| `object_sets.py` | The YCB object sets, their instruction names, and which objects can be targets. |
| `amodal.py` | Re-renders views with chosen actors hidden (the target alone, or without the robot), used for occlusion labels. |

### `experts/`: privileged data generation
| File | What it does |
|---|---|
| `topdown_grasp.py` | Top-down parallel-jaw grasp search on true mesh points: finger / hand / wrist-camera clearance, contact coverage, scoring. |
| `scripted_picker.py` | Phase controller (pre-grasp → descend → close → lift → hold) acting in the policy's action space. |
| `action_noise.py` | DART-style noise on executed actions while recording (labels stay clean). |
| `corrective.py` | DAgger labeller: infers the expert's phase from any state and simulates the expert's next action chunk from there. |

### `data/`
`demo_io.py`: the HDF5 demo format (images, depth, segmentation, states, actions, camera parameters, privileged poses, metadata) and its reader / writer.

### `perception/`: points and occlusion
| File | What it does |
|---|---|
| `geometry.py` | Depth back-projection, projection, voxel thinning (camera conventions verified against the meshes). |
| `occlusion.py` | Surface-visibility labels, clutter occlusion, sensor-only free-space labels and an occlusion gate. |
| `completion_data.py` | Builds one completion training sample (observed points, true surface samples, visibility labels) from a recorded frame. |
| `geometry_pipeline.py` | Target points for the policy, and `GeometryPipeline`: frozen fusion + completion + confidence → geometry tokens. |
| `meshes.py` | Loads YCB visual meshes at simulation scale and samples posed surfaces. |

### `fusion/`: multi-view 3D memory
| File | What it does |
|---|---|
| `lift.py` | Cuts every view into 16 × 16 patches and lifts each to a 3D anchor (median-depth pixel). |
| `model.py` | `MultiViewSpatialFusion`: transformer over all views' patch tokens with 3D rotary attention; memory sampling; cross-view contrastive loss. |
| `visibility.py` | Per-point counts of views that measure / hide / see through a 3D point (torch). |
| `tokens.py` | `GeometryTokenizer`: scene, observed-point and inferred-point tokens for the injection blocks. |

### `completion/`: completing the target's shape
| File | What it does |
|---|---|
| `fused.py` | `FusedCompletionNet`: PointNet code + coarse decoder + 3D-query refiner reading the fused memory, with a σ head. The model used downstream. |
| `model.py` | `CompletionNet`: the simpler single-stream baseline (also supports MC-dropout). |
| `losses.py` | Chamfer, hidden-surface completeness and the detached σ likelihood. |
| `data.py` | On-disk completion dataset format, network input normalisation, torch `Dataset`, camera subsetting. |
| `evaluate.py` | Geometry, free-space consistency and uncertainty metrics on a stored split. |
| `exact_distance.py` | Exact point-to-mesh errors (pose recovered from the stored surface samples). |

### `uncertainty/`: calibrating σ
| File | What it does |
|---|---|
| `calibration.py` | Exponential NLL, coverage, calibration error, Spearman, sparsification / AUSE. |
| `isotonic.py` | Pool-adjacent-violators isotonic regression; `ConfidenceCalibrator` (c = P(error ≤ τ \| σ)) and quantile recalibration. |
| `compare.py` | Compares uncertainty signals on a scene-level calibration / evaluation split. |
| `likelihood.py` | Alternative error distributions (half-normal, gamma, log-normal) for the σ scale. |

### `vla/`: SmolVLA integration
| File | What it does |
|---|---|
| `smolvla_policy.py` | Demo frames in RAM for training, camera sets, feature config, state augmentation, the grasp-input state, and the closed-loop agents (`SmolVLAAgent`, `OracleWaypointAgent`, `load_agent`). |
| `aim.py` | The aim check: does the first predicted chunk head for the instructed object? |
| `lora.py` | LoRA adapters for the frozen language model, saved beside the policy and re-applied at load time. |
| `grounding.py` | Training-only grounding heads on the language model's image tokens, and the action-expert target head. |
| `injection.py` | Backbone-independent zero-initialised cross-attention injection of geometry tokens. |
| `smolvla_injection.py` | Hooks the injection blocks onto SmolVLA's action-expert layers. |
| `geometry_smolvla.py` | Glue for the 3D-token arms: geometry inputs from demos, save / load, and the rollout agent. |
| `vision_features.py` | Frozen SigLIP patch features from SmolVLA's own vision encoder. |

### `eval/` and `utils/`
| File | What it does |
|---|---|
| `eval/rollout.py` | `run_episode` (one closed-loop episode → one record), expert and random policies, `summarize`. |
| `eval/layouts.py` | Layout cells from a demo config (seed s → cell s mod 6) and a pool of environments, one per cell. |
| `eval/stats.py` | Wilson intervals, bootstrap and paired scene bootstrap. |
| `eval/results.py` | Parquet result tables with run metadata. |
| `eval/latency.py` | GPU / CPU latency timing. |
| `utils/paths.py` | `$SMOLVLA3D_ROOT` and the data / output folders under it. |
| `utils/run_info.py` | Git commit stamping and the shared `--smoke` preset (a tiny run that exercises the whole code path). |

## `scripts/`: entry points

| Script | Env | What it does |
|---|---|---|
| `record_demos.py` | smolvla3d | Records expert demos for a config (resumable shards; clean successes only). |
| `dagger_rollouts.py` | smolvla3d-vla | Rolls out a SmolVLA checkpoint and labels its states with the corrective expert. |
| `train_smolvla.py` | smolvla3d-vla | Fine-tunes SmolVLA: plain, grasp input, mask image, LoRA + grounding, target loss, 3D-token arms; checkpoints and resumes. |
| `probe_aim.py` | smolvla3d-vla | Aim check of saved checkpoints on their run's held-out layouts. |
| `eval_policy.py` | either | Closed-loop evaluation of the expert, a random policy or a SmolVLA checkpoint. |
| `summarize_results.py` | either | Recounts success / clean / collided with Wilson intervals from episode files. |
| `build_completion_dataset.py` | smolvla3d | Completion samples from freshly reset scenes (first frame, every object). |
| `build_completion_from_demos.py` | smolvla3d | Completion samples from demo frames across whole episodes. |
| `precompute_vision_features.py` | smolvla3d-vla | SigLIP features for every view of a completion split. |
| `train_completion_mv.py` | smolvla3d | Trains and evaluates completion with or without multi-view fusion. |
| `fit_confidence.py` | smolvla3d | Fits and scores the isotonic confidence calibrator. |
| `measure_clutter_occlusion.py` | smolvla3d | Clutter occlusion of the evaluation layouts per camera set. |
| `benchmark_perception_latency.py` | smolvla3d | Latency of the 3D perception path. |

## `experiments/`: the studies behind the results

| Folder | What it holds |
|---|---|
| `grasp_models/` | The learned grasp models and their evaluation: feature cache (`prepare.py`), RGB heatmap head (`train.py`), depth refiner (`observed.py`), target mask head (`target_mask.py`), completion on the learned mask (`mask_completion.py`), 3D grasp heads (`grasp_data.py`, `grasp_head.py`), the live picker with a scripted controller (`live_demo.py`), SmolVLA driven by predicted grasps (`predicted_oracle.py`), the 24-episode scripted-controller panel (`evaluate.py`, `summarize.py`, `compare_*.py`), probes of SmolVLA's token grid and grounding (`grid_probe.py`, `grounding_probe.py`), and the geometry-conditioned policy comparison (`*policy_clouds.py`, not yet evaluated). Run them from the repository root as `PYTHONPATH=src python experiments/grasp_models/<script>.py`; Python puts the script's own folder on the path, so their imports of each other resolve. |
| `recovery/` | Normal vs near-miss starts for the 3D-token arms. |
| `small_layouts/` | Data splits for the whole-episode completion model, the small policy pilot and its geometry-steering probe. |
| `grounded_pick/` | A grasp pipeline with a scripted controller (grounding → segmentation → completion → top-down grasp search). Built; not part of the reported results. |
| `report/` | Figures and rollout videos for the project report. |

## `tests/`

Unit tests for every library module (`python -m unittest discover -s tests -t .`). Tests that need ManiSkill and a GPU, or LeRobot, skip themselves when those are missing, so the suite also runs on a CPU-only machine.
