"""Recount closed-loop results from per-episode JSONL files (CPU, numpy only).

Each line of an episode file is one episode from scripts/eval_policy.py or experiments/grasp_models/predicted_oracle.py.
Layouts that could not be placed (some 12-object seeds) are excluded from the denominator. Prints success, clean
success (success without touching another object) and collisions, with Wilson 95 % intervals for success.

    PYTHONPATH=src python scripts/summarize_results.py results/closed_loop/*.jsonl
"""

import argparse
import json
import os

from smolvla3d.eval.stats import wilson_interval


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+")
    a = p.parse_args()
    print(f"{'file':62s} {'placed':>6s} {'success':>8s} {'95% CI':>13s} {'clean':>6s} {'collided':>8s}")
    for path in a.files:
        with open(path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        placed = [r for r in rows if not r.get("layout_failed")]
        n = len(placed)
        k = sum(bool(r["success"]) for r in placed)
        clean = sum(bool(r["success"]) and not bool(r["collided"]) for r in placed)
        collided = sum(bool(r["collided"]) for r in placed)
        lo, hi = wilson_interval(k, n)
        print(f"{os.path.basename(path):62s} {n:6d} {k:8d} {f'{100 * lo:.0f}-{100 * hi:.0f}%':>13s} {clean:6d} {collided:8d}")


if __name__ == "__main__":
    main()
