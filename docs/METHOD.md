# Method

How the system works, as implemented. Results are in [RESULTS.md](RESULTS.md); where each piece lives in the code is in [CODE.md](CODE.md).

Rule for every evaluation: **no expert and no simulator information reaches the policy at test time.** The scripted expert and the simulator's instance masks, meshes and poses only produce training data and labels. Runs that break this rule are upper bounds and are labelled as such ("SmolVLA + expert's grasp", "SmolVLA + simulator mask image").

## 1. Task

- **Environment:** `OUAPickClutter-v0` (`src/smolvla3d/envs/ouapick.py`), ManiSkill 3.0.1, Franka Panda with a wrist camera. Simulator 100 Hz, controller 20 Hz, 150 steps per episode.
- **Scenes:** object set v1: 27 YCB objects with unique category names, 19 of which can be targets (the rest have no top-down grasp the expert can execute and appear only as clutter). K ∈ {5, 8, 12} objects, uniform or near-target layout (3 neighbours within 6–12 cm of the target); seed s uses layout cell s mod 6. Objects stand upright with random yaw, rejection-sampled in x ∈ [−0.12, 0.12], y ∈ [−0.20, 0.20] m with ≥ 5 mm gaps. Some 12-object layouts cannot be placed; they are counted, not hidden.
- **Instruction:** "pick up the {category}". The reset option `target_slot` changes the target on an otherwise identical scene, which gives instruction-swap pairs.
- **Cameras:** front (across the table, 90° field of view), left and right (50°), wrist (90°, moves with the hand); RGB, depth (mm) and segmentation at 256 × 256.
- **State:** joint positions (9) + TCP pose (7). **Action:** `pd_ee_delta_pose` in [−1, 1]⁷: translation × 0.1 m, rotation × −0.1 rad, gripper (+1 open, −1 closed).
- **Success:** target grasped and lifted ≥ 10 cm for 10 consecutive steps. **Collision:** robot contact (> 0.01 N) with any other object. **Clean success:** success without collision.

## 2. Expert and training data

- **Grasp planner** (`experts/topdown_grasp.py`): top-down parallel-jaw candidates on the true mesh: 12 yaws × 1 cm grid × 3 depths. A candidate is feasible when the finger, hand and wrist-camera columns are free of every object, ≥ 5 target points lie between the fingers, and contact spans ≥ 1.2 cm across the pads. Score = −2·off-centre − distance to centroid + 0.5·depth + coverage.
- **Controller** (`experts/scripted_picker.py`): pre-grasp 10 cm above → descend → close (8 steps) → lift 18 cm → hold, proportional control in the policy's action space, translation clipped to 3 cm per step (per axis, or by norm in the "cleaner labels" option, which also prefers the least-rotation grasp among near-ties).
- **Recording** (`scripts/record_demos.py`): the observation before each action from all cameras, full simulator states (bit-exact replay) and the planned grasp. Clean successes only; up to 3 targets per layout.
- **Demo sets** (`configs/demos/`): `mixed_v1` (1,365 episodes, the main set), `dart_v1` (noise on the executed action during the approach, clean labels; `experts/action_noise.py`), DAgger iteration 1 (policy rollouts relabelled by `experts/corrective.py`), `canon_v1` (cleaner labels), `single_v1` (one object), `recovery_v1` (starts beside the grasp).

## 3. Perception

### 3.1 Points
Depth pixel (row v, column u) → camera point `((u+0.5−cx)/fx·z, (v+0.5−cy)/fy·z, z)` → world `Rᵀ(p − t)` (median 0.45 mm from the true mesh). The target's points are the pixels in the target mask (simulator mask in training; the learned mask at test time, with table pixels below 4 mm removed), thinned on a 3 mm voxel grid per camera (the measured point nearest each voxel centroid is kept) and resampled to 1,024. Fewer than 32 points = unobserved. Per-point input: position relative to the centroid / 0.1 m, the viewing ray from its camera, height / 0.1 m.

### 3.2 Multi-view fusion (`fusion/model.py`)
- Each view is cut into 16 × 16-pixel patches (1,024 tokens for four views). A patch is valid if ≥ 50% of its pixels have depth; its anchor is the 3D point of its median-depth pixel.
- Token = conv stem on [RGB, depth, valid] + projected SmolVLA SigLIP feature (frozen, 2 × 2-pooled to the patch grid) + view embedding + viewing ray + absolute 3D Fourier embedding of the anchor.
- 4 pre-LN transformer layers (width 192, 4 heads) over all views, with 3D rotary embeddings of the anchors, so attention depends on anchor differences only. Invalid tokens are masked. 2.1 M parameters.
- Training adds a cross-view InfoNCE loss on token pairs from different views whose anchors are within 1 cm.
- A 3D point reads the memory as the inverse-distance average of its 8 nearest anchors.

### 3.3 Completion (`completion/fused.py`)
- Two-stage PointNet over the observed points (each with its memory feature) → object code (1,024).
- MLP decoder → 1,024 coarse points. Each becomes a 3D query; 2 refiner blocks (cross-attention to the memory and self-attention, both with 3D rotary embeddings) move it by at most 2 cm (`2 cm · tanh(W h)`, W zero at start).
- Observed points are never modified; the network only adds points.
- Loss: Chamfer on observed ∪ inferred, completeness of the hidden surface by inferred points only (hidden = not visible to any camera, from rendered depth), 0.5 × the same on the coarse points, 0.1 × σ likelihood, 0.1 × cross-view loss. Adam 1e-3 with cosine decay, 20 epochs.
- The model used downstream is trained on 4 frames per demo spread over whole episodes, so it also works while the gripper holds the object.
- A simpler baseline without fusion (`completion/model.py`) is a single PointNet + MLP decoder on the points of chosen cameras.

### 3.4 Confidence (`uncertainty/isotonic.py`, `scripts/fit_confidence.py`)
- σ head: MLP on detached inputs (query feature, object code, distance to the nearest observed point, fraction of views that see / hide / see through the point), trained with the exponential likelihood `d/σ + log σ` on the detached error, so σ never changes the geometry.
- Calibrated confidence `c = P(error ≤ 5 mm | σ)`: isotonic regression (pool-adjacent-violators, non-increasing in σ) fitted on held-out calibration scenes with exact point-to-mesh errors and scored on a disjoint half of those scenes.

## 4. Grasp models (`experiments/grasp_models`)

All read frozen SigLIP features of the three fixed cameras at the first frame (32 × 32 × 768 per view, layer-normalised, projected to 96 with a fixed random orthonormal matrix). The instruction is an index into the 19 known target names; it selects a per-name output channel or embedding. The `mixed_v1` demos are split by layout: 1,095 / 134 / 136 episodes (train / validation / test).

- **Target mask head** (`target_mask.py`): small conv net, one output channel per name, trained with BCE (positive weight 10) on each 8 × 8-pixel patch's target coverage. Test time: upsample, threshold 0.5.
- **RGB-D grasp head** (`train.py`, `observed.py`, `live_demo.py`): per view and name, a 32 × 32 grasp heatmap (trained against a Gaussian at the projected expert grasp, σ 0.85 cells) and a yaw field (cos 2ψ, sin 2ψ). Decoding sums the three views' logits at the projections of a 5 mm 3D grid and takes the maximum. A depth refiner finds the object blob in a 3 mm height map near the guess, and an MLP corrects the position (capped at 4 cm sideways, 6 cm vertically).
- **3D grasp heads** (`grasp_data.py`, `grasp_head.py`): PointNet on the learned-mask points, the completed points and their confidence, plus a name embedding. Regression head: one offset from the centroid + yaw. Per-point head: every point scores how close it is to the grasp (target: softmax of −xy distance² / 2(1 cm)²) and predicts its own offset and yaw; the best point wins.

## 5. Policy: SmolVLA (`vla/smolvla_policy.py`, `scripts/train_smolvla.py`)

- `lerobot/smolvla_base`: SigLIP + SmolVLM2 (16 layers) frozen; action expert (16 layers, width 720) and projections trained (99.9 M parameters). Each 256² camera → 512² → 64 tokens; instruction ≤ 48 tokens; state → 1 token.
- Flow matching: `x_t = t·ε + (1−t)·A`, regress `ε − A`, `t ~ 0.999·Beta(1.5, 1) + 0.001`. Inference: 10 Euler steps from noise; chunk of 50 actions, execute 10, replan.
- Recipe: batch 32, 20k steps, AdamW lr 1e-4 (β 0.9 / 0.95), 1k warm-up, cosine decay, bf16; 10% of layouts held out. Two checkpoints are kept: lowest validation loss (`policy_best`) and lowest aim error on held-out layouts (`policy_best_aim`, §7).
- **Grasp input** (`--oracle-waypoint`): five numbers `((g − p_t)/0.1 m, cos 2ψ, sin 2ψ)` appended to the normalised state every step, through state-projection columns that start at zero. Training uses the expert's recorded grasp; evaluation uses the expert's grasp (upper bound) or a grasp model's prediction from the first frame (`experiments/grasp_models/predicted_oracle.py`).
- **Variants tried for plain SmolVLA** (all trained the same way): state dropout + noise (`--state-dropout`, `--state-noise-std`), DART and DAgger demos, cleaner labels (`canon_v1`), the simulator's target mask as an extra image (privileged), and single-object scenes.
- **LoRA + grounding** (`--lora-rank`, `--ground-weight`, `--ground-layers`; `vla/lora.py`, `vla/grounding.py`): low-rank adapters on the language model's q / k / v / o projections (zero at start, saved as `lora.pt` beside the policy and re-applied by `load_agent`). Grounding heads (LayerNorm → 960→256 → GELU → 1), one per tapped layer and shared by all instructions, score each image token; the loss is the cross-entropy between each camera's softmax over its 64 tokens and the target's per-token coverage from the segmentation (training only). Total loss: flow matching + weight × grounding. The action expert reads each language-model layer's keys and values computed from that layer's input, so a head on layer L trains a state the expert sees only if L < 16.
- **Target loss on the action expert** (`--target-weight`): a head (LayerNorm → 720→256 → GELU → 3) on the action expert's final states, mean-pooled over the chunk, regresses the offset from the TCP to the target's grasp point (0.1 m units, smooth L1). A quarter of each batch is set to flow time 1 (pure noise, as at the first denoising step) and only those samples train it, so the target can come only from the images, instruction and state, not from the noised actions. Training only.

## 6. 3D tokens and injection (built; the policies did not use them)

- **Tokens** (`fusion/tokens.py`): 64 scene tokens (farthest-point-sampled memory anchors), 32 observed-point and 32 inferred-point tokens (farthest-point centres, mini-PointNet over 16 neighbours of the same stream), each with provenance and role embeddings and a gripper-relative position encoding; inferred tokens also carry their mean confidence.
- **Injection** (`vla/injection.py`, `vla/smolvla_injection.py`): cross-attention blocks on the MLP outputs of action-expert layers 8, 10, 13, 15. Query = action tokens; keys / values = geometry tokens + a learned null token; attention bias log c on inferred tokens; output through a zero-initialised layer (× a confidence gate in E2U). At initialisation the policy equals plain SmolVLA exactly.
- Arms (`train_smolvla.py --arm`): E0 = plain SmolVLA; E1 = + scene and observed tokens; E2 = + inferred tokens; E2U = + confidence bias, feature and gate. Observed and inferred geometry stay in separate tensors and token groups throughout.

## 7. Evaluation

- **Development scenes:** seeds 500–599 in the mixed layout cells (92 can be placed), 10 actions executed per chunk, the same scenes for every model. Seeds 50000+ are reserved for a final held-out evaluation that has not been run.
- Per episode: success, clean success, grasp, collision, failure type; for predicted grasps also the error against the expert's planned grasp and which object the grasp lands on (measured from the simulator, never shown to the models).
- Rates with 95% Wilson intervals; paired comparisons by scene bootstrap (`eval/stats.py`). Two runs of one model differ on ~22 of 92 episodes, so differences under ~10 points are noise.
- **Aim check** (`vla/aim.py`, `scripts/probe_aim.py`): on held-out first frames, the policy's commanded x / y over 20 steps against the expert's (median error), its correlation with the offset to the grasp, and how far the plan moves when only the instruction changes.
- **Clutter occlusion** (`perception/occlusion.py`, `scripts/measure_clutter_occlusion.py`): 1 − (target surface seen in the scene) / (seen with every other object and the robot removed), over the same cameras.

## 8. Not built

Instruction-conditioned completion, interaction-relevance prediction, camera dropout, and free-text instruction conditioning of the grasp models.
