"""Closed-loop policy evaluation on OUAPick: one row per episode with success, grasp success, collision,
displacement, steps and policy latency.

Scenes come either from a seed range or from a scene list (JSON list, or {"scenes": [...]}, of entries with
`seed` and an optional `bin` label). Writes <out-dir>/<name>.jsonl, .parquet (needs pyarrow, `smolvla3d` env only;
skipped with a warning elsewhere) and _summary.json (overall, per bin and per layout cell, Wilson 95 %
intervals). Layouts that cannot be placed (some 12-object seeds) are counted as layout_failed. --smoke: 3 episodes.

Built-in policies: random (lower bound, should be ~0 %) and expert (privileged scripted picker,
upper bound). Learned policies use the same `smolvla3d.eval.rollout.Policy` interface.

    PYTHONPATH=src python scripts/eval_policy.py --policy random --seed-start 1000 --num-episodes 50 \
        --out-dir $SMOLVLA3D_ROOT/outputs/eval/random
    PYTHONPATH=src python scripts/eval_policy.py --policy expert --layout-config configs/demos/mixed_v1.yaml \
        --seed-start 500 --num-episodes 100 --name expert_dev --out-dir $SMOLVLA3D_ROOT/outputs/eval
"""

import argparse
import json
import os
import time
from collections import defaultdict
from datetime import datetime

import gymnasium as gym

import smolvla3d.envs.ouapick  # noqa: F401  (registers envs)
from smolvla3d.eval.rollout import ExpertPolicy, RandomPolicy, run_episode, summarize
from smolvla3d.utils.run_info import add_smoke_flag, apply_smoke, git_info

POLICIES = {"random": RandomPolicy, "expert": ExpertPolicy}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--policy", choices=sorted(POLICIES) + ["smolvla"], required=True)
    p.add_argument("--checkpoint", help="smolvla: <train out-dir>/policy (smolvla3d-vla env; use --obs-mode rgb)")
    p.add_argument("--n-action-steps", type=int, default=None, help="smolvla: actions executed per chunk")
    p.add_argument("--env-id", default="OUAPickClutter-v0")
    p.add_argument("--obs-mode", default="none", help="'none' for random/expert; 'rgbd' for learned policies")
    p.add_argument("--seed-start", type=int, default=1000)
    p.add_argument("--num-episodes", type=int, default=50)
    p.add_argument("--scenes", help="scene list JSON (entries with seed and optional bin); overrides seeds")
    p.add_argument("--max-scenes", type=int, default=None)
    p.add_argument("--layout-config", default=None,
                   help="YAML with `cells` (e.g. configs/demos/mixed_v1.yaml): seed s uses cell s %% len(cells); "
                        "default: the env's own layout (K=5 uniform) for every seed")
    p.add_argument("--name", default=None, help="output file stem (default: <policy>_<env>_<time>)")
    p.add_argument("--out-dir", required=True)
    add_smoke_flag(p)
    args = p.parse_args()
    args.smoke_overrides = apply_smoke(args, num_episodes=3, max_scenes=3)
    return args


def load_scenes(path: str) -> list[dict]:
    with open(path) as f:
        d = json.load(f)
    scenes = d["scenes"] if isinstance(d, dict) else d
    return [dict(seed=int(s["seed"]), bin=s.get("bin"), env_id=s.get("env_id")) for s in scenes]


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.scenes:
        scenes = load_scenes(args.scenes)[: args.max_scenes]
        env_ids = {s["env_id"] for s in scenes if s["env_id"]}
        if env_ids and env_ids != {args.env_id}:
            raise ValueError(f"scene list is for {env_ids}, --env-id is {args.env_id}")
    else:
        scenes = [dict(seed=s, bin=None)
                  for s in range(args.seed_start, args.seed_start + args.num_episodes)]
    name = args.name or f"{args.policy}_{args.env_id}_{datetime.now():%Y%m%d_%H%M%S}"
    path = os.path.join(args.out_dir, name + ".jsonl")
    if os.path.exists(path):
        raise FileExistsError(path)

    from smolvla3d.eval.layouts import EnvPool, cell_for_seed, load_cells

    cells = load_cells(args.layout_config) if args.layout_config else [("default", {})]
    pool = EnvPool(args.env_id, obs_mode=args.obs_mode, control_mode="pd_ee_delta_pose")
    if args.policy == "smolvla":
        from smolvla3d.vla.smolvla_policy import load_agent

        if args.obs_mode not in ("rgb", "rgb+depth+segmentation"):
            raise ValueError("smolvla needs --obs-mode rgb (plain SmolVLA) or rgb+depth+segmentation (3D-token arms)")
        policy = load_agent(args.checkpoint, n_action_steps=args.n_action_steps)
    elif args.policy == "expert" and args.layout_config:  # the demo config's expert options (clip, yaw_margin)
        import yaml

        policy = ExpertPolicy(**(yaml.safe_load(open(args.layout_config)).get("expert") or {}))
    else:
        policy = POLICIES[args.policy]()
    records, layout_failed, t0 = [], [], time.time()
    with open(path, "w") as f:
        for i, s in enumerate(scenes):
            cell, cell_kwargs = cell_for_seed(s["seed"], cells)
            env = pool.get(cell_kwargs)
            try:  # K = 12 does not always fit the region: counted, not hidden (same as record_demos.py)
                env.reset(seed=s["seed"])
            except RuntimeError as e:
                if not str(e).startswith("could not place"):
                    raise
                fail = dict(seed=s["seed"], cell=cell, scene_index=i, layout_failed=True, error=str(e)[:200],
                            smoke=bool(args.smoke))
                layout_failed.append(fail)
                f.write(json.dumps(fail) + "\n")
                f.flush()
                continue
            rec = run_episode(env, policy, s["seed"])
            rec.update(bin=s["bin"], cell=cell, smoke=bool(args.smoke), scene_index=i)
            records.append(rec)
            f.write(json.dumps(rec) + "\n")
            f.flush()
    pool.close()

    meta = dict(script="eval_policy", args=vars(args), smoke=bool(args.smoke), **git_info())
    try:
        from smolvla3d.eval.results import write_table

        write_table(records, path.replace(".jsonl", ".parquet"), meta)
    except ImportError as e:
        print(f"warning: parquet not written ({e})")
    groups = defaultdict(list)
    for r in records:
        groups[str(r["bin"])].append(r)
    summary = dict(meta=meta, overall=summarize(records),
                   per_group={k: summarize(v) for k, v in sorted(groups.items())},
                   per_cell={c: summarize([r for r in records if r["cell"] == c])
                             for c in sorted({r["cell"] for r in records})},
                   layout_failed=dict(total=len(layout_failed),
                                      per_cell={c: sum(x["cell"] == c for x in layout_failed)
                                                for c in sorted({x["cell"] for x in layout_failed})},
                                      seeds=[x["seed"] for x in layout_failed]),
                   seconds_per_episode=round((time.time() - t0) / max(len(records), 1), 2),
                   episodes_file=path)
    with open(path.replace(".jsonl", "_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    o = summary["overall"]
    print(f"{args.policy}: n={o['episodes']}  success {o['success']['rate']:.3f} {o['success']['wilson95']}  "
          f"grasp {o['grasp_success']['rate']:.3f}  collision {o['collided']['rate']:.3f}  "
          f"failures {o['failures']}  layout_failed {len(layout_failed)}  "
          f"({summary['seconds_per_episode']} s/episode)")


if __name__ == "__main__":
    main()
