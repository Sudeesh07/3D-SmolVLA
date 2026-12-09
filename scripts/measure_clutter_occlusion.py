"""Measure fused / self / clutter occlusion (and the contact-relevant versions) on OUAPick scenes (`smolvla3d` env, GPU).

Per scene seed of one config cell (K, layout mode), at t = 0:
  1. render all four cameras normally and with every other object and the robot hidden ("alone");
  2. label the target's GT surface samples per camera with the strict rule (perception.occlusion.surface_visibility,
     strict=True: depth within tol and pixel in the target mask);
  3. for each camera config (C4 / C2 / C1) compute seen_in_scene, seen_alone, fused_occ, self_hidden, clutter_occ
     (NaN if seen_alone < floor) and its bin (perception.occlusion.occlusion_record);
  4. run the scripted expert once on the same seed (separate env without rendering) to get the gripper-target
     contact points, mapped into the target's t = 0 pose; relevance r(x) on the GT samples gives the relevant-region
     versions of step 3 (NaN when the expert found no grasp or never touched the target).
Expert feasibility / success / clean success are recorded too (needed for the per-bin acceptance check later).

Resumable: one JSON line per seed, flushed; seeds already in --out-dir/<cell>.jsonl are skipped.
--summarize only rebuilds <cell>_summary.json from the JSONL files.

    PYTHONPATH=src python scripts/measure_clutter_occlusion.py --config configs/measurement/clutter_occlusion_v1.yaml \
        --cell k5_uniform --out-dir $SMOLVLA3D_ROOT/outputs/occlusion/clutter_v1
"""

import argparse
import json
import os
import time

import gymnasium as gym
import numpy as np
import yaml

import smolvla3d.envs.ouapick  # noqa: F401  (registers envs)
from smolvla3d.data.demo_io import RECORDED_CAMERAS
from smolvla3d.envs.amodal import render_views, segmentation_ids
from smolvla3d.eval.stats import wilson_interval
from smolvla3d.experts.scripted_picker import ScriptedPicker
from smolvla3d.perception.geometry import pose_to_matrix, transform_points
from smolvla3d.perception.meshes import sample_posed_surface
from smolvla3d.perception.occlusion import clutter_bin, clutter_feature, occlusion_record, relevance_weights, surface_visibility
from smolvla3d.utils.run_info import add_smoke_flag, apply_smoke, git_info

QUANTITIES = ("seen_in_scene", "seen_alone", "fused_occ", "self_hidden", "clutter_occ")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--cell", required=True, help="cell name in the config, or 'all' (with --summarize)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--num", type=int, default=None, help="override the config's seed count")
    p.add_argument("--summarize", action="store_true", help="only rebuild the summary from existing JSONL")
    p.add_argument("--force", action="store_true", help="with --backfill: recompute records that already have the stats")
    p.add_argument("--backfill", action="store_true",
                   help="add relevance stats / defined flags to records written before they existed (expert rerun)")
    add_smoke_flag(p)
    a = p.parse_args()
    a.smoke_overrides = apply_smoke(a, num=3)
    return a


def make_env(cfg, cell, obs_mode):
    kw = dict(num_objects=cell["num_objects"], layout_mode=cell["layout_mode"], region=tuple(cfg["region"]),
              min_gap=cfg["min_gap"])
    if cell["layout_mode"] == "near_target":
        kw.update(near_count=cell["near_count"], near_radius=tuple(cell["near_radius"]))
    return gym.make(cfg["env_id"], obs_mode=obs_mode, control_mode="pd_ee_delta_pose", **kw), kw


def camera_params(obs, cams):
    return {c: (obs["sensor_param"][c]["intrinsic_cv"][0].cpu().numpy().astype(np.float64),
                obs["sensor_param"][c]["extrinsic_cv"][0].cpu().numpy().astype(np.float64)) for c in cams}


def expert_contacts(env, seed: int, max_sep: float) -> dict:
    """Run the scripted expert on `seed`; return feasibility, outcome and touching gripper-target contact points
    expressed in the target's t = 0 world pose."""
    env.reset(seed=seed)
    u = env.unwrapped
    tslot = int(u.target_idx[0])
    tent = u._scene_objs[0][tslot]._objs[0].name
    T0 = pose_to_matrix(u.target_pose()[0].cpu().numpy())
    picker = ScriptedPicker(env, seed=seed)
    if picker.plan() is None:
        return dict(feasible_grasp=False, expert_success=False, expert_clean=False, n_contacts=0, contacts_t0=[])
    pts, done, info, steps = [], False, {}, 0
    while not done:
        _, _, te, tr, info = env.step(picker.act())
        done, steps = bool(te[0] or tr[0]), steps + 1
        step_pts = []
        for c in u.scene.px.get_contacts():
            names = [b.entity.name if b.entity is not None else "" for b in c.bodies]
            if tent in names and any(n.endswith("finger") for n in names):
                step_pts += [np.asarray(q.position, dtype=np.float64) for q in c.points if q.separation <= max_sep]
        if step_pts:  # world -> target frame at this step -> world at t = 0
            Tt = pose_to_matrix(u.target_pose()[0].cpu().numpy())
            pts.append(transform_points(T0 @ np.linalg.inv(Tt), np.stack(step_pts)))
    contacts = np.concatenate(pts) if pts else np.zeros((0, 3))
    success = bool(info["success"][0])
    return dict(feasible_grasp=True, expert_success=success, expert_clean=success and not bool(info["collided"][0]),
                expert_steps=steps, n_contacts=int(len(contacts)), contacts_t0=contacts)


def relevance_stats(w) -> dict:
    """Fraction of GT surface samples with r > 0.5 and mean r (None without contacts)."""
    if w is None:
        return dict(relevance_frac_r_gt_0_5=None, relevance_mean=None)
    return dict(relevance_frac_r_gt_0_5=float(np.mean(w > 0.5)), relevance_mean=float(np.mean(w)))


def backfill_relevance(env_expert, cfg, rec: dict, force: bool = False) -> dict:
    """Add relevance_stats to a record written before they existed: rerun only the expert on the seed (the expert
    rollout is deterministic; the contact count must match the stored one) and recompute r on the GT samples."""
    if rec.get("layout_failed") or ("relevance_frac_r_gt_0_5" in rec and not force):
        return rec
    env_expert.reset(seed=rec["seed"])  # target pose at t = 0 (contacts are expressed in this pose)
    pose_t0 = env_expert.unwrapped.target_pose()[0].cpu().numpy()
    ex = expert_contacts(env_expert, rec["seed"], cfg["relevance"]["contact_max_separation"])
    if ex["n_contacts"] != rec["n_contacts"]:
        raise RuntimeError(f"seed {rec['seed']}: contact count {ex['n_contacts']} != stored {rec['n_contacts']}")
    surface = sample_posed_surface(rec["target"], pose_t0, cfg["surface_points"], seed=rec["seed"] * 16 + rec["target_slot"])
    w = relevance_weights(surface, ex["contacts_t0"], cfg["relevance"]["s"]) if ex["n_contacts"] else None
    old = rec.get("relevance_frac_r_gt_0_5")
    rec.update(relevance_stats(w))
    rec["relevance_stats_source"] = "backfill"
    if old is not None and rec["relevance_frac_r_gt_0_5"] is not None:
        rec["_backfill_change"] = abs(old - rec["relevance_frac_r_gt_0_5"])
    for r in rec["configs"].values():  # policy features for records written before they existed
        for prefix in ("", "relevant_"):
            if f"{prefix}clutter_occ" in r and f"{prefix}clutter_occ_feature" not in r:
                feat, defined = clutter_feature(r[f"{prefix}clutter_occ"] if r[f"{prefix}clutter_occ"] is not None else float("nan"))
                r[f"{prefix}clutter_occ_feature"], r[f"{prefix}clutter_occ_defined"] = feat, defined
    return rec


def measure_scene(env, env_expert, cfg, seed: int) -> dict:
    try:
        obs, _ = env.reset(seed=seed)
    except RuntimeError as e:  # layout sampler could not place the objects
        return dict(seed=seed, layout_failed=True, error=str(e))
    u = env.unwrapped
    tslot, tid = int(u.target_idx[0]), int(u.target_segmentation_ids()[0])
    model = u.target_model_ids()[0]
    ids = segmentation_ids(u)
    cams = list(RECORDED_CAMERAS)
    params = camera_params(obs, cams)
    scene = render_views(u, cameras=cams)
    alone = render_views(u, cameras=cams, hide_objects=True, hide_robot=True, keep_slot=tslot)
    surface = sample_posed_surface(model, u.target_pose()[0].cpu().numpy(), cfg["surface_points"], seed=seed * 16 + tslot)
    lab = {}
    for name, views in (("scene", scene), ("alone", alone)):
        lab[name] = {c: surface_visibility(surface, views[c]["depth"], views[c]["segmentation"], *params[c], tid,
                                           ids["objects"], ids["robot"], tol=cfg["visibility_tol"], strict=True)
                     for c in cams}
    ex = expert_contacts(env_expert, seed, cfg["relevance"]["contact_max_separation"])
    if env_expert.unwrapped.target_model_ids()[0] != model:
        raise RuntimeError(f"seed {seed}: expert env built a different scene")
    contacts = ex.pop("contacts_t0")  # always removed from the record (an empty array is not JSON)
    # 1 mm (contact_max_separation) only decides which PhysX points count as touching; the relevance spread is s
    w = relevance_weights(surface, contacts, cfg["relevance"]["s"]) if ex["n_contacts"] else None
    ex.update(relevance_stats(w))
    bins = tuple(zip(("low", "medium", "high", "extreme"), [0.0] + cfg["bins"], cfg["bins"] + [float("inf")]))
    rec = dict(seed=seed, layout_failed=False, target=model, target_slot=tslot, scene=list(u.scene_model_ids[0]),
               instruction=u.instructions[0], **ex)
    rec["per_camera_seen"] = {c: dict(scene=float(np.mean(lab["scene"][c] == 0)), alone=float(np.mean(lab["alone"][c] == 0)))
                              for c in cams}
    rec["configs"] = {}
    for cname, ccams in cfg["camera_configs"].items():
        r = occlusion_record(lab["scene"], lab["alone"], ccams, weights=w, floor=cfg["seen_alone_floor"])
        r["clutter_bin"] = clutter_bin(r["clutter_occ"], bins)
        if w is not None:
            r["relevant_clutter_bin"] = clutter_bin(r["relevant_clutter_occ"], bins)
        rec["configs"][cname] = r
    return rec


def _stats(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), mean=round(float(x.mean()), 4), median=round(float(np.median(x)), 4),
                p10=round(float(np.quantile(x, 0.1)), 4), p90=round(float(np.quantile(x, 0.9)), 4))


def summarize(cfg, cell_name, path) -> dict:
    recs = [json.loads(l) for l in open(path)]
    ok = [r for r in recs if not r.get("layout_failed")]
    bins = ["low", "medium", "high", "extreme"]
    out = dict(cell=cell_name, cell_config=cfg["cells"][cell_name], scenes=len(recs), layout_failed=len(recs) - len(ok),
               feasible_grasp=sum(r["feasible_grasp"] for r in ok), expert_success=sum(r["expert_success"] for r in ok),
               expert_clean=sum(r["expert_clean"] for r in ok), with_contacts=sum(r["n_contacts"] > 0 for r in ok),
               configs={})
    with_c = [r for r in ok if r["n_contacts"] > 0]
    fr = [r.get("relevance_frac_r_gt_0_5") for r in with_c]
    out["contacts_per_demo_mean"] = round(float(np.mean([r["n_contacts"] for r in with_c])), 1) if with_c else None
    out["frac_samples_r_gt_0.5_mean"] = (round(float(np.mean([v for v in fr if v is not None])), 4)
                                         if any(v is not None for v in fr) else None)
    out["relevance_stats_missing"] = sum(v is None for v in fr)
    for cname in cfg["camera_configs"]:
        rows = [r["configs"][cname] for r in ok]
        c = {}
        for prefix in ("", "relevant_"):
            sub = [x for x in rows if f"{prefix}seen_in_scene" in x]
            c[f"{prefix}n"] = len(sub)
            for q in QUANTITIES:
                c[f"{prefix}{q}"] = _stats([x[f"{prefix}{q}"] for x in sub])
            c[f"{prefix}bin_counts"] = {b: sum(x[f"{prefix}clutter_bin"] == b for x in sub) for b in bins + ["undefined"]}
            c[f"{prefix}defined_flag_0_share"] = (round(c[f"{prefix}bin_counts"]["undefined"] / len(sub), 4) if sub else None)
        # expert outcome per clutter bin (whole-object), with Wilson intervals
        per_bin = {}
        for b in bins:
            sel = [r for r in ok if r["configs"][cname]["clutter_bin"] == b]
            k = sum(r["expert_success"] for r in sel)
            per_bin[b] = dict(n=len(sel), expert_success=k, wilson95=wilson_interval(k, len(sel)) if sel else None,
                              feasible_grasp=sum(r["feasible_grasp"] for r in sel))
        c["expert_by_clutter_bin"] = per_bin
        out["configs"][cname] = c
    # pre-registered rule: >= min_scenes_per_bin_c4 scenes in low, medium AND high under C4
    thr = cfg["min_scenes_per_bin_c4"]
    out["meets_target"] = {cn: all(out["configs"][cn]["bin_counts"][b] >= thr for b in ("low", "medium", "high"))
                           for cn in cfg["camera_configs"]}
    c4 = out["configs"].get("C4")
    if c4:
        thr = cfg["min_scenes_per_bin_c4"]
        out["flags_c4"] = [f"clutter bin '{b}': {n} < {thr}" for b, n in c4["bin_counts"].items() if b != "undefined" and n < thr]
        out["flags_c4"] += [f"relevant clutter bin '{b}': {n} < {thr}" for b, n in c4["relevant_bin_counts"].items()
                            if b != "undefined" and n < thr]
        rel = [r["configs"]["C4"].get("relevant_clutter_occ") for r in ok]
        rel = [v for v in rel if v is not None and np.isfinite(v)]
        out["c4_share_relevant_clutter_ge_0.3"] = round(float(np.mean(np.asarray(rel) >= 0.3)), 4) if rel else None
    return out


def report(cfg, summaries: list[dict], path: str):
    """One markdown table over all cells x camera configs (means / medians, bin counts, undefined counts, flags)."""
    bins = ["low", "medium", "high", "extreme"]
    L = ["# Clutter-occlusion measurement", "",
         "Means (medians) over scenes; bins on clutter_occ = 1 - seen_in_scene / seen_alone (same cameras), "
         f"undefined when seen_alone < {cfg['seen_alone_floor']}. Relevant = weighted by expert contact relevance.", ""]
    for prefix, title in (("", "Whole object"), ("relevant_", "Contact-relevant region")):
        L += [f"## {title}", "",
              "| cell | cams | n | seen_in_scene | seen_alone | fused_occ | clutter_occ | low | medium | high | extreme | undefined |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for sm in summaries:
            for cname, c in sm["configs"].items():
                f = lambda q: (f"{c[prefix + q]['mean']:.3f} ({c[prefix + q]['median']:.3f})" if c[prefix + q].get("n") else "-")
                bc = c[f"{prefix}bin_counts"]
                L.append(f"| {sm['cell']} | {cname} | {c[prefix + 'n']} | {f('seen_in_scene')} | {f('seen_alone')} | "
                         f"{f('fused_occ')} | {f('clutter_occ')} | " + " | ".join(str(bc[b]) for b in bins + ["undefined"]) + " |")
        L.append("")
    L += ["## relevant_self_hidden (1 - relevant_seen_alone): mean / p10 / median / p90", "",
          "| cell | cams | n | mean | p10 | median | p90 |", "|---|---|---|---|---|---|---|"]
    for sm in summaries:
        for cname, c in sm["configs"].items():
            st = c["relevant_self_hidden"]
            if st.get("n"):
                L.append(f"| {sm['cell']} | {cname} | {st['n']} | {st['mean']:.3f} | {st['p10']:.3f} | {st['median']:.3f} | {st['p90']:.3f} |")
    L += ["", "## clutter_occ_defined = 0 (share of scenes; feature set to 0)", "",
          "| cell | cams | whole object | relevant region |", "|---|---|---|---|"]
    for sm in summaries:
        for cname, c in sm["configs"].items():
            L.append(f"| {sm['cell']} | {cname} | {c['defined_flag_0_share']} | {c.get('relevant_defined_flag_0_share')} |")
    L += ["", "## Scenes, expert, contacts and flags (C4)", "",
          "| cell | scenes | layout failed | feasible grasp | expert success | with contacts | contacts / demo | frac samples r > 0.5 | share relevant clutter >= 0.3 | flags |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for sm in summaries:
        L.append(f"| {sm['cell']} | {sm['scenes']} | {sm['layout_failed']} | {sm['feasible_grasp']} | {sm['expert_success']} | "
                 f"{sm['with_contacts']} | {sm.get('contacts_per_demo_mean')} | {sm.get('frac_samples_r_gt_0.5_mean')} | "
                 f"{sm.get('c4_share_relevant_clutter_ge_0.3')} | {'; '.join(sm.get('flags_c4', []))} |")
    thr = cfg["min_scenes_per_bin_c4"]
    L += ["", f"## Pre-registered rule: >= {thr} scenes in each of low, medium, high (clutter_occ)", "",
          "| cell | " + " | ".join(cfg["camera_configs"]) + " |", "|---|" + "---|" * len(cfg["camera_configs"])]
    for sm in summaries:
        L.append(f"| {sm['cell']} | " + " | ".join("yes" if sm["meets_target"][cn] else "no" for cn in cfg["camera_configs"]) + " |")
    if not any(sm["meets_target"].get("C4") for sm in summaries):
        L += ["", "**No cell reaches the target under C4.** Sampler unchanged (rule). C2 / C1 bin counts are in the tables above."]
    open(path, "w").write("\n".join(L) + "\n")


def main():
    a = parse_args()
    cfg = yaml.safe_load(open(a.config))
    os.makedirs(a.out_dir, exist_ok=True)
    cells = list(cfg["cells"]) if a.cell == "all" else [a.cell]
    summaries = []
    for cell_name in cells:
        path = os.path.join(a.out_dir, f"{cell_name}{'_smoke' if a.smoke else ''}.jsonl")
        if a.backfill and os.path.exists(path):
            env_expert, _ = make_env(cfg, cfg["cells"][cell_name], "none")
            recs = [backfill_relevance(env_expert, cfg, json.loads(l), force=a.force) for l in open(path)]
            env_expert.close()
            ch = [r.pop("_backfill_change") for r in recs if "_backfill_change" in r]
            print(f"[{cell_name}] recomputed with an old value: {len(ch)}, changed (> 1e-12): "
                  f"{sum(c > 1e-12 for c in ch)}, max change {max(ch, default=0.0):.4f}", flush=True)
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in recs)
            os.replace(tmp, path)
            print(f"[{cell_name}] backfilled {len(recs)} records", flush=True)
        elif not a.summarize and not a.backfill:
            cell = cfg["cells"][cell_name]
            done = {json.loads(l)["seed"] for l in open(path)} if os.path.exists(path) else set()
            n = a.num if a.num is not None else cfg["seeds"]["num"]
            seeds = [s for s in range(cfg["seeds"]["start"], cfg["seeds"]["start"] + n) if s not in done]
            env, env_kw = make_env(cfg, cell, "rgb+depth+segmentation")
            env_expert, _ = make_env(cfg, cell, "none")
            meta_path = path.replace(".jsonl", "_meta.json")
            if not os.path.exists(meta_path):
                json.dump(dict(script="measure_clutter_occlusion", config=cfg, cell=cell_name, env_kwargs=env_kw,
                               smoke=bool(a.smoke), **git_info()), open(meta_path, "w"), indent=2)
            t0 = time.time()
            with open(path, "a") as f:
                for i, seed in enumerate(seeds):
                    rec = measure_scene(env, env_expert, cfg, seed)
                    rec["smoke"] = bool(a.smoke)
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    if (i + 1) % 10 == 0 or i + 1 == len(seeds):
                        print(f"[{cell_name}] {i + 1}/{len(seeds)} seeds, {(time.time() - t0) / (i + 1):.1f} s/scene", flush=True)
            env.close()
            env_expert.close()
        if os.path.exists(path):
            summary = summarize(cfg, cell_name, path)
            json.dump(summary, open(path.replace(".jsonl", "_summary.json"), "w"), indent=2)
            summaries.append(summary)
            print(json.dumps({k: summary[k] for k in ("cell", "scenes", "layout_failed", "feasible_grasp", "expert_success")}))
    if a.cell == "all" and summaries:
        report(cfg, summaries, os.path.join(a.out_dir, f"report{'_smoke' if a.smoke else ''}.md"))


if __name__ == "__main__":
    main()
