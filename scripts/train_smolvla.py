"""Fine-tune SmolVLA on OUAPick expert demos (plain SmolVLA, "E0": RGB + proprioception). `smolvla3d-vla` env.

Starts from `lerobot/smolvla_base`, replaces its features with ours (smolvla3d.vla.smolvla_policy),
normalises state / action with stats from the training demos, keeps LeRobot's defaults for what is
trained (vision encoder and VLM frozen, action expert + state / action projections trained), AdamW
with linear warm-up then cosine decay, bf16 autocast. A fixed fraction of demo *layouts* (seeds; all
targets recorded on a seed together) is held out for validation loss. Saves the policy + processors with LeRobot's save_pretrained, a JSON log
a loss curve, and the lowest-validation-loss checkpoint in <out-dir>/policy_best (final step in <out-dir>/policy).

    export HF_HOME=$SMOLVLA3D_ROOT/hf_cache
    PYTHONPATH=src python scripts/train_smolvla.py \
        --demos $SMOLVLA3D_ROOT/data/demos/pilot/ouapick_clutter_pilot_v2.h5 \
        --steps 2000 --out-dir $SMOLVLA3D_ROOT/outputs/smolvla/e0_pilot
--cameras C2 (base + wrist, the pilot) or C4 (base, left, right, wrist; needs layout-v3 demos).

Checkpoint / resume (for batch jobs): every --save-every steps the trainable parameters, optimiser, scheduler, RNG
states, log and best-so-far go to <out-dir>/checkpoint/last.pt (written atomically). Rerunning the same command with
--resume continues from it; the episode split, normalisation stats and validation batches are recomputed identically
from the seed. --stop-after N ends this invocation after N more steps (tests the resume path).
--smoke: 4 episodes, 30 steps, batch 4.

E0 targeting options (2026-11-29): --aim-episodes N runs the aim check (smolvla3d.vla.aim: does the first predicted chunk
head for the instructed object?) at every validation and keeps the lowest-aim-error checkpoint in policy_best_aim,
since the flow-matching loss falls while E0 still ignores the target. --oracle-waypoint appends the expert's planned
grasp (smolvla_policy.oracle_waypoint) to the normalised state through zero-initialised state-projection columns; the
saved policy carries oracle_waypoint.json and load_agent() returns an agent that plans the same grasp at reset.
--image-shift N randomly shifts training images by up to N pixels. --waypoint-noise XY Z DEG perturbs that grasp input
during training only (Gaussian std: x / y and z in m, yaw in degrees; the action labels stay the expert's), so the policy
learns to act on an inexact predicted grasp rather than trust it to the millimetre.

3D arms (--arm e1 | e2 | e2u; need --cameras C4 and layout-v3 demos): the same recipe plus the 3D pathway
(perception.geometry_pipeline): frozen multi-view fusion + fused completion (--completion-ckpt) and, for e2u, the
calibrated confidence (--calibrator); the geometry tokenizer and zero-initialised injection blocks in the action
expert are trained with the policy. Step 0 checks that the injected policy reproduces the base policy's loss
exactly (zero init). Depth / segmentation are read lazily by --geo-workers processes; the batch for the next step is
prefetched while the current one trains. Saves geometry.pt next to each policy directory.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from smolvla3d.utils.run_info import add_smoke_flag, apply_smoke, git_info
from smolvla3d.vla.smolvla_policy import (CAMERA_SETS, MASK_CAMERA, ORACLE_DIM, ORACLE_FILE, STATE_DIM, STATE_KEY,
                                      DemoFrames, augment_state, make_config, oracle_waypoint, shift_images)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--demos", nargs="+", required=True)
    p.add_argument("--model-id", default="lerobot/smolvla_base")
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--cameras", choices=sorted(CAMERA_SETS), default="C2")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=1e-10)
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--val-every", type=int, default=200)
    p.add_argument("--val-batches", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--resume", action="store_true", help="continue from <out-dir>/checkpoint/last.pt if it exists")
    p.add_argument("--stop-after", type=int, default=None, help="end this invocation after N steps (resume test)")
    p.add_argument("--waypoint", action="store_true", help="Supervise a grasp offset and yaw, and condition actions on it")
    p.add_argument("--recovery-fraction", type=float, default=0.0,
                   help="Probability of explicitly sampling the first five steps of a recovery")
    p.add_argument("--state-noise-std", type=float, default=0.0,
                   help="training only: Gaussian noise added to the normalised state (std, normalised units)")
    p.add_argument("--state-dropout", type=float, default=0.0,
                   help="training only: probability of replacing a sample's whole normalised state with 0 (the mean)")
    p.add_argument("--oracle-waypoint", action="store_true",
                   help="E0 diagnostic: append the expert's planned grasp (smolvla_policy.oracle_waypoint) to the state")
    p.add_argument("--waypoint-noise", type=float, nargs=3, default=None, metavar=("XY_M", "Z_M", "YAW_DEG"),
                   help="with --oracle-waypoint, training only: Gaussian noise (std) on the grasp given as input")
    p.add_argument("--image-shift", type=int, default=0,
                   help="training only: shift every camera image by up to N pixels at random (replicate padding)")
    p.add_argument("--aim-episodes", type=int, default=0,
                   help="E0: at every validation, the aim check (smolvla3d.vla.aim) on the first frame of up to N held-out "
                        "episodes; the lowest-aim-error checkpoint is kept in <out-dir>/policy_best_aim")
    p.add_argument("--lora-rank", type=int, default=0,
                   help="E0: LoRA adapters of this rank on the language model's attention projections (0 = frozen)")
    p.add_argument("--lora-alpha", type=float, default=None, help="LoRA scale numerator (default: the rank, scale 1)")
    p.add_argument("--ground-weight", type=float, default=0.0,
                   help="E0: weight of the grounding loss (vla.grounding: heads on the language model's image tokens, "
                        "labels from the target's segmentation, training only)")
    p.add_argument("--ground-layers", type=int, nargs="+", default=[8, 12, 16],
                   help="language-model layers (1-based) read by the grounding heads")
    p.add_argument("--target-weight", type=float, default=0.0,
                   help="E0: weight of a loss on the action expert's final states (vla.grounding.TargetHead): regress "
                        "the offset from the TCP to the target's grasp point; the first quarter of each batch is set to "
                        "flow-matching time 1 (pure noise) and only those samples train the head")
    p.add_argument("--arm", choices=["e0", "e1", "e2", "e2u"], default="e0")
    p.add_argument("--completion-ckpt", default=None, help="3D arms: scripts/train_completion_mv.py --model fused best.pt")
    p.add_argument("--calibrator", default=None, help="e2u: scripts/fit_confidence.py calibrator_tau<x>mm.json")
    p.add_argument("--geo-workers", type=int, default=6)
    p.add_argument("--out-dir", required=True)
    add_smoke_flag(p)
    a = p.parse_args()
    a.smoke_overrides = apply_smoke(a, max_episodes=4, steps=30, batch_size=4, val_every=10, val_batches=1, warmup=5,
                                    save_every=10)
    if a.state_noise_std < 0 or not 0 <= a.state_dropout < 1:
        p.error("--state-noise-std must be >= 0 and --state-dropout in [0, 1)")
    if not 0 <= a.recovery_fraction < 1 or (a.waypoint and a.arm == "e0"):
        p.error("Use a recovery fraction in [0, 1) and a geometry arm for waypoint training")
    if (a.oracle_waypoint or a.aim_episodes) and a.arm != "e0":
        p.error("--oracle-waypoint and --aim-episodes are for E0 (--arm e0)")
    if a.waypoint_noise is not None and (not a.oracle_waypoint or min(a.waypoint_noise) < 0):
        p.error("--waypoint-noise needs --oracle-waypoint and non-negative values")
    if (a.lora_rank or a.ground_weight or a.target_weight) and a.arm != "e0":
        p.error("--lora-rank, --ground-weight and --target-weight are for E0 (--arm e0)")
    if a.lora_rank < 0 or a.ground_weight < 0 or a.target_weight < 0:
        p.error("--lora-rank, --ground-weight and --target-weight must be >= 0")
    if a.image_shift < 0 or a.aim_episodes < 0:
        p.error("--image-shift and --aim-episodes must be >= 0")
    if a.arm != "e0":
        if a.cameras not in ("C4", "C4M") or a.completion_ckpt is None:
            raise SystemExit("3D arms need --cameras C4 or C4M and --completion-ckpt")
        if a.arm == "e2u" and a.calibrator is None:
            raise SystemExit("--arm e2u needs --calibrator")
    return a


# arguments added after E0 checkpoints existed: absent from an old checkpoint == their E0 default
NEW_ARG_DEFAULTS = dict(waypoint=False, recovery_fraction=0.0, arm="e0", completion_ckpt=None, calibrator=None, geo_workers=6,
                        state_noise_std=0.0, state_dropout=0.0, oracle_waypoint=False, image_shift=0, aim_episodes=0,
                        waypoint_noise=None, lora_rank=0, lora_alpha=None, ground_weight=0.0, ground_layers=[8, 12, 16],
                        target_weight=0.0)


def read_grasps(ep_names: list[str]):
    """Per episode the expert's planned grasp (tcp position, closing axis; NaN where absent, e.g. DAgger rollouts)
    and the set of expert-option JSON strings the episodes were recorded with ('{}' = the original expert)."""
    import h5py

    pos = np.full((len(ep_names), 3), np.nan, np.float32)
    closing = np.full((len(ep_names), 3), np.nan, np.float32)
    options, by_path = set(), {}
    for i, identifier in enumerate(ep_names):
        path, name = identifier.rsplit(":", 1)
        by_path.setdefault(path, []).append((i, name))
    for path, items in by_path.items():
        with h5py.File(path, "r") as f:
            for i, name in items:
                attrs = f[name].attrs
                if "grasp_tcp_position" in attrs:
                    pos[i], closing[i] = json.loads(attrs["grasp_tcp_position"]), json.loads(attrs["grasp_closing"])
                options.add(json.dumps(json.loads(attrs.get("expert_options", "{}")), sort_keys=True))
    return pos, closing, options


def main():
    a = parse_args()
    ckpt_path = os.path.join(a.out_dir, "checkpoint", "last.pt")
    resuming = a.resume and os.path.exists(ckpt_path)
    if not resuming and os.path.exists(a.out_dir) and os.listdir(a.out_dir):
        raise FileExistsError(f"{a.out_dir} is not empty (use --resume to continue a run)")
    os.makedirs(os.path.join(a.out_dir, "checkpoint"), exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "cuda"

    from lerobot.policies.smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

    t0 = time.time()
    cameras = CAMERA_SETS[a.cameras]
    data = DemoFrames(a.demos, max_episodes=a.max_episodes, cameras=cameras, coverage=a.ground_weight > 0)
    # hold out whole layouts: every target recorded on a held-out seed goes to validation. With one episode per
    # seed the groups are the episodes in order, so this is the same split as an episode-level permutation.
    n_groups = int(data.group_of_ep.max()) + 1
    groups = rng.permutation(n_groups)
    n_val_groups = max(1, int(round(a.val_fraction * n_groups)))
    val_eps = np.sort(np.nonzero(np.isin(data.group_of_ep, groups[:n_val_groups]))[0])
    n_val = len(val_eps)
    train_ids = np.nonzero(~np.isin(data.ep_of, val_eps))[0]
    val_ids = np.nonzero(np.isin(data.ep_of, val_eps))[0]
    # normalisation stats from training episodes only
    train_view = DemoFrames.__new__(DemoFrames)
    train_view.state = data.state[train_ids]
    train_view.actions_per_ep = [data.actions_per_ep[e] for e in range(data.num_episodes) if e not in set(val_eps)]
    stats = train_view.stats()

    expert_options = None
    if a.oracle_waypoint or a.aim_episodes or a.target_weight:
        grasp_pos, grasp_closing, option_set = read_grasps(data.ep_names)
        if a.oracle_waypoint:
            if np.isnan(grasp_pos[data.ep_of[train_ids]]).any() or len(option_set) != 1:
                raise ValueError(f"--oracle-waypoint needs demos with a recorded grasp, all from one expert ({option_set})")
            expert_options = json.loads(option_set.pop())  # the eval agent plans its grasp with the same expert

    def oracle_extra(ids, noisy=False):
        ep = data.ep_of[ids]
        g, c = grasp_pos[ep], grasp_closing[ep]
        if noisy and a.waypoint_noise:  # training batches only: the grasp as an imperfect predictor would give it
            xy, z, deg = a.waypoint_noise
            g = g + rng.normal(0.0, [xy, xy, z], g.shape).astype(np.float32)
            yaw = np.arctan2(c[:, 1], c[:, 0]) + np.radians(deg) * rng.standard_normal(len(ids))
            c = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], 1).astype(np.float32)
        return torch.from_numpy(oracle_waypoint(g, c, data.state[ids, 9:12]))

    aim_set = None
    if a.aim_episodes:
        from smolvla3d.vla.aim import HORIZON, aim_report, commanded_xy, predict_chunks

        eps, firsts = [], []
        for e in val_eps:  # demo episodes only (a DAgger rollout's first frame is not an expert frame)
            t0_ids = np.flatnonzero((data.ep_of == e) & (data.t_of == 0))
            if (len(t0_ids) and data.chunks_per_ep[e] is None and not np.isnan(grasp_pos[e]).any()
                    and len(data.actions_per_ep[e]) >= HORIZON and len(eps) < a.aim_episodes):
                eps.append(e)
                firsts.append(t0_ids[0])
        eps, firsts = np.array(eps), np.array(firsts)
        aim_set = dict(ids=firsts, expert=commanded_xy(np.stack([data.actions_per_ep[e][:HORIZON] for e in eps])),
                       goal=grasp_pos[eps, :2] - data.state[firsts, 9:11], groups=data.group_of_ep[eps])
        print(f"aim check on {len(eps)} held-out episodes ({len(np.unique(aim_set['groups']))} layouts)", flush=True)

    if a.waypoint or a.recovery_fraction:
        import h5py
        labels = np.zeros((data.num_episodes, 5), np.float32)
        first_close = np.zeros(data.num_episodes, dtype=int)
        recovery = np.zeros(data.num_episodes, dtype=bool)
        for i, identifier in enumerate(data.ep_names):
            path, name = identifier.rsplit(":", 1)
            with h5py.File(path) as f:
                attrs = f[name].attrs
                recovery[i] = "recovery_start_tcp" in attrs
                if a.waypoint:
                    labels[i, :3] = json.loads(attrs["grasp_tcp_position"])
                    axis = json.loads(attrs["grasp_closing"])
                    yaw = math.atan2(axis[1], axis[0])
                    labels[i, 3:] = [math.cos(2*yaw), math.sin(2*yaw)]
                    closes = np.flatnonzero(data.actions_per_ep[i][:, 6] < 0)
                    first_close[i] = closes[0] if len(closes) else data.ep_len[i]
        early = train_ids[recovery[data.ep_of[train_ids]] & (data.t_of[train_ids] < 5)]
        if a.recovery_fraction and not len(early):
            raise ValueError("No recovery starts in training layouts")

    def sample_ids():
        ids = rng.choice(train_ids, a.batch_size)
        if a.recovery_fraction:
            pick = rng.random(a.batch_size) < a.recovery_fraction
            ids[pick] = rng.choice(early, pick.sum())
        return ids

    cfg = make_config(a.model_id, cameras=cameras, optimizer_lr=a.lr)
    policy = SmolVLAPolicy.from_pretrained(a.model_id, config=cfg).to(device)
    policy.train()
    pre, post = make_smolvla_pre_post_processors(policy.config, dataset_stats=stats)
    if a.oracle_waypoint:  # the oracle enters through state-projection columns that start at zero
        proj = policy.model.state_proj
        assert STATE_DIM + ORACLE_DIM <= proj.in_features
        with torch.no_grad():
            proj.weight[:, STATE_DIM:STATE_DIM + ORACLE_DIM].zero_()
    geo = None
    if a.arm != "e0":
        from smolvla3d.vla.geometry_smolvla import GeometryFrameReader, build_geometry

        meta = dict(waypoint=a.waypoint, arm=a.arm, completion_ckpt=a.completion_ckpt, calibrator=a.calibrator, d_geo=128, min_obs_points=32)
        pipeline, injector = build_geometry(policy, meta, device=device)
        pipeline.train()
        if a.waypoint:
            dim = data.state.shape[1]
            proj = policy.model.state_proj
            assert dim + 5 <= proj.in_features
            with torch.no_grad():
                proj.weight[:, dim:dim + 5].zero_()
        reader = GeometryFrameReader(data, pipeline.num_obs, workers=a.geo_workers, seed=a.seed)
        geo = dict(pipeline=pipeline, injector=injector, reader=reader)
    text_model = policy.model.vlm_with_expert.get_vlm_model().text_model
    if a.lora_rank:  # adapters on the frozen language model; merged into plain weights whenever a policy is saved
        from smolvla3d.vla.lora import apply_lora

        print(f"LoRA rank {a.lora_rank} on {len(apply_lora(text_model, a.lora_rank, a.lora_alpha))} projections", flush=True)
    ground = None
    if a.ground_weight:
        from smolvla3d.vla.grounding import GroundingHeads, StateTap

        ground = dict(tap=StateTap(text_model, a.ground_layers), n_img=sum(c != MASK_CAMERA for c in cameras.values()),
                      heads=GroundingHeads(a.ground_layers, text_model.config.hidden_size).to(device))
    target = None
    if a.target_weight:
        from smolvla3d.vla.grounding import InputTap, TargetHead

        out_proj = policy.model.action_out_proj
        target = dict(tap=InputTap(out_proj), head=TargetHead(out_proj.in_features).to(device))
    aux = {}  # last auxiliary-loss values of loss_on
    params = [p for p in policy.parameters() if p.requires_grad]
    if ground is not None:
        params += list(ground["heads"].parameters())
    if target is not None:
        params += list(target["head"].parameters())
    if geo is not None:
        params += geo["pipeline"].trainable_parameters() + [p for p in geo["injector"].parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * (0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)) * 0.975 + 0.025))
    chunk = policy.config.chunk_size
    print(f"cameras {a.cameras}: episodes {data.num_episodes} (val {n_val}), frames train {len(train_ids)} val {len(val_ids)}, "
          f"images {sum(v.nbytes for v in data.images.values()) / 2**30:.1f} GiB, trainable params {n_train / 1e6:.1f} M, "
          f"load {time.time() - t0:.0f} s", flush=True)

    def loss_on(ids, frames=None, auxiliary=True, augment=False):
        raw = data.sample(ids, chunk)
        if augment and a.image_shift:
            for key, cam in cameras.items():
                if cam != MASK_CAMERA:
                    raw[key] = shift_images(raw[key], a.image_shift)
        batch = pre(raw)
        if augment:  # training batches only; validation and the zero-init check see the true state
            batch[STATE_KEY] = augment_state(batch[STATE_KEY], a.state_noise_std, a.state_dropout)
        if a.oracle_waypoint:  # after the state augmentation: the oracle is never dropped, noised only by --waypoint-noise
            batch[STATE_KEY] = torch.cat([batch[STATE_KEY], oracle_extra(ids, augment).to(batch[STATE_KEY])], dim=-1)
        if geo is None and (ground is not None or target is not None):
            from contextlib import ExitStack

            from smolvla3d.vla.grounding import grounding_loss

            B, time, q = len(ids), None, len(ids) // 4
            if target is not None:  # first quarter at t = 1: pure noise, as at the first denoising step
                time = policy.model.sample_time(B, device)
                time[:q] = 1.0
            with ExitStack() as stack:
                states = stack.enter_context(ground["tap"].capture()) if ground is not None else None
                hid = stack.enter_context(target["tap"].capture()) if target is not None else None
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    per_sample, _ = policy.forward(batch, time=time, reduction="none")
            loss = per_sample.mean()
            # flow-matching loss on the samples at the usual times (comparable with runs without the target loss)
            last = dict(flow=(per_sample[q:] if target is not None else per_sample).mean().item())
            total = loss
            if ground is not None:
                cov = torch.from_numpy(data.coverage[ids].astype(np.float32)).to(device)
                g_loss, info = grounding_loss(ground["heads"](states, ground["n_img"]), cov)
                last.update(ground=g_loss.item(), top1=info["top1"])
                total = total + a.ground_weight * g_loss
            if target is not None:
                first = np.asarray(ids)[:q]
                goal = torch.from_numpy((grasp_pos[data.ep_of[first]] - data.state[first, 9:12]) / 0.1).float().to(device)
                ok = ~torch.isnan(goal).any(-1)
                pred = target["head"](hid.x[:q])
                if ok.any():
                    t_loss = torch.nn.functional.smooth_l1_loss(pred[ok], goal[ok])
                    err_cm = float(10 * (pred[ok] - goal[ok]).detach().norm(dim=-1).median())
                else:
                    t_loss, err_cm = pred.sum() * 0.0, float("nan")
                last.update(target=t_loss.item(), target_cm=err_cm)
                total = total + a.target_weight * t_loss
            aux["last"] = last
            return total
        if geo is None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = policy.forward(batch)
            return loss
        from smolvla3d.vla.geometry_smolvla import fusion_rgb, geometry_context, geometry_inputs

        rgb = fusion_rgb({k: v.to(device) for k, v in raw.items() if k.startswith("observation.images.")}, cameras)
        ctx, diag = geometry_context(geo["pipeline"], policy, rgb, geometry_inputs(frames, device))
        if a.waypoint:
            batch["observation.state"] = torch.cat([batch["observation.state"], diag["waypoint"]], dim=-1)
        with geo["injector"].geometry(ctx), torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = policy.forward(batch)
        if a.waypoint and auxiliary:
            ep = data.ep_of[ids]
            targets = labels[ep].copy()
            targets[:, :3] = (targets[:, :3] - np.stack([f["ee"] for f in frames])) / 0.1
            valid = diag["obs_ok"] & torch.as_tensor(data.t_of[ids] < first_close[ep], device=device)
            errors = torch.nn.functional.smooth_l1_loss(diag["waypoint"], torch.as_tensor(targets, device=device),
                                                        reduction="none").mean(-1)
            loss = loss + (errors * valid).sum() / valid.sum().clamp_min(1)
        return loss

    vrng = np.random.default_rng(a.seed + 1)
    val_sets = [vrng.choice(val_ids, a.batch_size) for _ in range(a.val_batches)]
    val_frames = [geo["reader"].read(ids, 10**9) for ids in val_sets] if geo is not None else [None] * len(val_sets)

    def validate():
        """Same batches and same flow-matching noise every time; training RNG state is restored."""
        cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state()
        torch.manual_seed(1234)
        policy.eval()
        if geo is not None:
            geo["pipeline"].eval()
        with torch.no_grad():
            vals, alog = [], []
            for ids, fr in zip(val_sets, val_frames):
                total = loss_on(ids, fr).item()
                if ground is not None or target is not None:  # checkpoints are selected on flow matching only
                    vals.append(aux["last"]["flow"])
                    alog.append(aux["last"])
                else:
                    vals.append(total)
            v = float(np.mean(vals))
            if ground is not None:
                ground["val"] = (float(np.mean([x["ground"] for x in alog])),
                                 {L: float(np.nanmean([x["top1"][L] for x in alog])) for L in a.ground_layers})
            if target is not None:
                target["val"] = (float(np.mean([x["target"] for x in alog])),
                                 float(np.nanmean([x["target_cm"] for x in alog])))
        policy.train()
        if geo is not None:
            geo["pipeline"].train()
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state(cuda_state)
        return v

    def aim_check():
        """smolvla3d.vla.aim on the held-out first frames (fixed noise); training RNG state is restored."""
        cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state()
        policy.eval()
        preds = []
        for k in range(0, len(aim_set["ids"]), a.batch_size):
            sub = aim_set["ids"][k:k + a.batch_size]
            raw = data.sample(sub, chunk)
            preds.append(predict_chunks(policy, pre, post, raw, oracle_extra(sub) if a.oracle_waypoint else None))
        policy.train()
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state(cuda_state)
        return aim_report(commanded_xy(np.concatenate(preds)), aim_set["expert"], aim_set["goal"], aim_set["groups"])

    def zero_init_check():
        """At initialisation the injected policy must give exactly the base policy's loss (same noise)."""
        ids, fr = val_sets[0], val_frames[0]
        policy.eval()
        geo["pipeline"].eval()
        cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state()
        losses = []
        with torch.no_grad():
            for use_geo in (False, True):
                torch.manual_seed(4321)
                if use_geo:
                    losses.append(loss_on(ids, fr, auxiliary=False).item())
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        losses.append(policy.forward(pre(data.sample(ids, chunk)))[0].item())
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state(cuda_state)
        policy.train()
        geo["pipeline"].train()
        if losses[0] != losses[1] or geo["injector"].calls == 0:
            raise RuntimeError(f"zero-init check failed: base loss {losses[0]} vs injected {losses[1]} "
                               f"(injection calls {geo['injector'].calls})")
        print(f"zero-init check: base loss == injected loss == {losses[0]:.6f} "
              f"({geo['injector'].calls} injection-block calls)", flush=True)

    def save(sub):
        d = os.path.join(a.out_dir, sub)
        if a.lora_rank:  # base weights as an ordinary SmolVLA checkpoint + the adapters (load_agent re-applies them)
            from smolvla3d.vla.lora import LORA_FILE, adapter_state, unwrapped

            with unwrapped(text_model):
                policy.save_pretrained(d)
            torch.save(adapter_state(text_model), os.path.join(d, LORA_FILE))
        else:
            policy.save_pretrained(d)
        if ground is not None:  # diagnostic only: the policy does not need the heads to act
            torch.save(dict(layers=a.ground_layers, heads=ground["heads"].state_dict()), os.path.join(d, "grounding_heads.pt"))
        if target is not None:
            torch.save(dict(head=target["head"].state_dict()), os.path.join(d, "target_head.pt"))
        pre.save_pretrained(d)
        post.save_pretrained(d)
        if a.oracle_waypoint:
            with open(os.path.join(d, ORACLE_FILE), "w") as f:
                json.dump(dict(expert_options=expert_options, dims=["dx/0.1", "dy/0.1", "dz/0.1", "cos2yaw", "sin2yaw"]), f)
        if geo is not None:
            from smolvla3d.vla.geometry_smolvla import save_geometry

            save_geometry(d, geo["pipeline"], geo["injector"])

    trainable = {n for n, p in policy.named_parameters() if p.requires_grad}

    def save_checkpoint(step):
        state = dict(step=step, model={n: p.detach().cpu() for n, p in policy.named_parameters() if n in trainable},
                     ground=None if ground is None else ground["heads"].state_dict(),
                     target=None if target is None else target["head"].state_dict(),
                     geo=None if geo is None else dict(tokenizer=geo["pipeline"].tokenizer.state_dict(),
                                                       injector=geo["injector"].state_dict(), next_ids=pending["ids"]),
                     opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.bit_generator.state,
                     torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), log=log, best=best,
                     best_aim=best_aim, args={k: v for k, v in vars(a).items() if k not in ("resume", "stop_after")})
        tmp = ckpt_path + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, ckpt_path)

    log = dict(train=[], val=[], aim=[], ground=[], target=[])
    best_aim = (None, math.inf)  # (step, aim error m) of policy_best_aim
    pending = dict(ids=None)  # 3D arms: the next batch's frame ids (drawn one step ahead for prefetching)
    start = 1

    def check_aim(step):
        nonlocal best_aim
        r = aim_check()
        log["aim"].append((step, r))
        print(f"step {step} aim: error {100 * r['err_m']:.1f} cm, corr x {r['corr_x']:.2f} y {r['corr_y']:.2f}, "
              f"instruction swap {100 * (r['swap_pred_m'] or 0):.1f} cm (expert {100 * (r['swap_expert_m'] or 0):.1f})",
              flush=True)
        if r["err_m"] < best_aim[1]:
            best_aim = (step, r["err_m"])
            save("policy_best_aim")
    if resuming:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        same = {k: v for k, v in vars(a).items() if k not in ("resume", "stop_after", "steps")}
        diff = {k: (ck["args"].get(k), v) for k, v in same.items() if ck["args"].get(k) != v
                and not (k not in ck["args"] and NEW_ARG_DEFAULTS.get(k, object()) == v)}
        if diff:
            raise ValueError(f"--resume with different arguments than the checkpoint: {diff}")
        missing = policy.load_state_dict(ck["model"], strict=False)
        if missing.unexpected_keys:
            raise ValueError(f"unexpected keys in checkpoint: {missing.unexpected_keys[:5]}")
        if ground is not None:
            ground["heads"].load_state_dict(ck["ground"])
        if target is not None:
            target["head"].load_state_dict(ck["target"])
        if geo is not None:
            geo["pipeline"].tokenizer.load_state_dict(ck["geo"]["tokenizer"])
            geo["injector"].load_state_dict(ck["geo"]["injector"])
            pending["ids"] = ck["geo"]["next_ids"]
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        log, best, start = ck["log"], tuple(ck["best"]), ck["step"] + 1
        log.setdefault("aim", [])
        log.setdefault("ground", [])
        log.setdefault("target", [])
        best_aim = tuple(ck.get("best_aim") or best_aim)
        torch.set_rng_state(ck["torch_rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
        print(f"resumed from step {ck['step']} (best val {best[1]:.4f} at step {best[0]})", flush=True)
    else:
        if geo is not None:
            zero_init_check()
        log["val"].append((0, validate()))
        best = (0, log["val"][-1][1])
        print(f"step 0 val {log['val'][-1][1]:.4f}", flush=True)
        if ground is not None:
            log["ground"].append((0, *ground["val"]))
            print(f"step 0 grounding val loss {ground['val'][0]:.3f}, top-1 on target {ground['val'][1]}", flush=True)
        if target is not None:
            log["target"].append((0, *target["val"]))
            print(f"step 0 target val loss {target['val'][0]:.3f}, median error {target['val'][1]:.1f} cm", flush=True)
        if aim_set is not None:
            check_aim(0)
    t1 = time.time()
    end = a.steps if a.stop_after is None else min(a.steps, start - 1 + a.stop_after)
    if geo is not None:
        if pending["ids"] is None:
            pending["ids"] = sample_ids()
        future = geo["reader"].submit(pending["ids"], start)
    for step in range(start, end + 1):
        if geo is None:
            loss = loss_on(sample_ids(), augment=True)
        else:
            ids, frames = pending["ids"], future.get()
            pending["ids"] = sample_ids()  # prefetch the next batch while this one trains
            future = geo["reader"].submit(pending["ids"], step + 1)
            loss = loss_on(ids, frames, augment=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, a.grad_clip)
        opt.step()
        sched.step()
        log["train"].append((step, loss.item(), float(gn), sched.get_last_lr()[0]))
        if step % a.val_every == 0 or step == a.steps:
            log["val"].append((step, validate()))
            recent = np.mean([x[1] for x in log["train"][-a.val_every:]])
            print(f"step {step} train {recent:.4f} val {log['val'][-1][1]:.4f} "
                  f"({(time.time() - t1) / (step - start + 1):.2f} s/step, {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)", flush=True)
            if ground is not None:
                log["ground"].append((step, *ground["val"]))
                print(f"step {step} grounding val loss {ground['val'][0]:.3f}, top-1 on target "
                      f"{ {L: round(t, 3) for L, t in ground['val'][1].items()} }", flush=True)
            if target is not None:
                log["target"].append((step, *target["val"]))
                print(f"step {step} target val loss {target['val'][0]:.3f}, median error {target['val'][1]:.1f} cm",
                      flush=True)
            if log["val"][-1][1] < best[1]:  # keep the lowest held-out-loss checkpoint as well
                best = log["val"][-1]
                save("policy_best")
            if aim_set is not None:
                check_aim(step)
        if step % a.save_every == 0 or step == end:
            save_checkpoint(step)
    if end < a.steps:
        print(f"stopped after step {end} (--stop-after); rerun with --resume to continue", flush=True)
        if geo is not None:
            geo["reader"].close()
        return

    save("policy")  # final step
    if geo is not None:
        geo["reader"].close()
    report = dict(meta=dict(script="train_smolvla", args=vars(a), smoke=bool(a.smoke), **git_info()),
                  episodes=data.num_episodes, val_episodes=[data.ep_names[e] for e in val_eps],
                  frames_train=int(len(train_ids)), frames_val=int(len(val_ids)), trainable_params=int(n_train),
                  seconds=round(time.time() - t0, 1), seconds_per_step=round((time.time() - t1) / max(1, a.steps - start + 1), 3),
                  cameras=a.cameras, arm=a.arm, resumed_from=start - 1 if resuming else None,
                  max_memory_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2), log=log,
                  best_val=dict(step=int(best[0]), loss=float(best[1])),
                  best_aim=dict(step=best_aim[0], err_m=best_aim[1]) if aim_set is not None else None,
                  stats={k: {kk: vv.tolist() for kk, vv in v.items()} for k, v in stats.items()})
    with open(os.path.join(a.out_dir, "train_log.json"), "w") as f:
        json.dump(report, f, indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        tr = np.array([x[:2] for x in log["train"]])
        k = max(1, len(tr) // 100)
        sm = np.convolve(tr[:, 1], np.ones(k) / k, mode="valid")
        plt.figure(figsize=(6, 3.5))
        plt.plot(tr[k - 1:, 0], sm, label=f"train (mean of {k})")
        vl = np.array(log["val"])
        plt.plot(vl[:, 0], vl[:, 1], "o-", label="val (held-out episodes)")
        plt.yscale("log")
        plt.xlabel("step")
        plt.ylabel("flow-matching loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(a.out_dir, "loss.png"), dpi=120)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)
    print(json.dumps({k: report[k] for k in ("episodes", "frames_train", "trainable_params", "seconds",
                                             "seconds_per_step", "max_memory_gib")}))
    print("val loss:", [(s, round(v, 4)) for s, v in log["val"]])


if __name__ == "__main__":
    main()
