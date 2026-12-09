"""Run metadata and the shared `--smoke` convention for expensive scripts (stdlib only).

Every expensive script accepts `--smoke`: a small preset that finishes in <= 2 minutes on
one GPU, exercises the full code path and marks every output as a smoke run (never a
result). Overrides are applied unconditionally to the size arguments, so a smoke run is
the same size whatever else is on the command line, and the applied overrides are
recorded in the run's config/summary.
"""

import argparse
import os
import subprocess

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def git_info(repo: str = REPO_ROOT) -> dict:
    """{'git_commit': sha or 'unknown', 'git_dirty': bool or None}."""
    try:
        commit = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", repo, "status", "--porcelain"], capture_output=True,
                                    text=True, check=True).stdout.strip())
        return dict(git_commit=commit, git_dirty=dirty)
    except (OSError, subprocess.CalledProcessError):
        return dict(git_commit="unknown", git_dirty=None)


def add_smoke_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--smoke", action="store_true",
                        help="tiny preset (<= 2 min, 1 GPU) to check the code path; outputs are marked smoke=True")


def apply_smoke(args: argparse.Namespace, **overrides) -> dict:
    """If args.smoke, set each override on args and return {name: (old, new)}; else {}."""
    if not getattr(args, "smoke", False):
        return {}
    applied = {}
    for name, value in overrides.items():
        if not hasattr(args, name):
            raise AttributeError(f"smoke override for unknown argument {name!r}")
        old = getattr(args, name)
        setattr(args, name, value)
        applied[name] = [old, value]
    print(f"[smoke] overrides: {applied}", flush=True)
    return applied
