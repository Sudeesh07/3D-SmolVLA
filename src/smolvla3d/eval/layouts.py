"""Mixed layout cells for evaluation: seed s uses cell number s % len(cells) (as scripts/record_demos.py does).

A cell is a set of OUAPick env kwargs (num_objects, layout_mode, ...) from a config with a `cells` mapping, e.g.
configs/demos/mixed_v1.yaml. EnvPool keeps one env per distinct kwargs, built on first use.
"""

import json

import yaml


def load_cells(path: str) -> list[tuple[str, dict]]:
    cfg = yaml.safe_load(open(path))
    cells = []
    for name, kw in cfg["cells"].items():
        kw = dict(kw)
        if "near_radius" in kw:
            kw["near_radius"] = tuple(kw["near_radius"])
        cells.append((name, kw))
    return cells


def cell_for_seed(seed: int, cells: list[tuple[str, dict]]) -> tuple[str, dict]:
    return cells[seed % len(cells)]


class EnvPool:
    """gym envs keyed by their cell kwargs; base kwargs (obs mode, cameras, ...) are shared."""

    def __init__(self, env_id: str, **base_kwargs):
        self.env_id, self.base, self.envs = env_id, base_kwargs, {}

    def get(self, cell_kwargs: dict | None = None):
        import gymnasium as gym

        key = json.dumps(cell_kwargs or {}, sort_keys=True, default=list)
        if key not in self.envs:
            self.envs[key] = gym.make(self.env_id, **self.base, **(cell_kwargs or {}))
        return self.envs[key]

    def close(self):
        for env in self.envs.values():
            env.close()
        self.envs = {}
