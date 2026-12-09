"""Result tables: one row per evaluation unit (episode, sample, ...) stored as parquet.

Tables and plots are generated from these files, never typed in by hand. Each file carries the
run's metadata (config, git commit, seeds, smoke flag) in the parquet schema metadata
under the key b"smolvla3d", so a table can always be traced back to the run that produced it.

Needs pandas + pyarrow (installed in the `smolvla3d` env only, 2026-11-02).
"""

import json
import os

import numpy as np

from smolvla3d.eval.stats import paired_bootstrap, wilson_interval

METADATA_KEY = b"smolvla3d"


def _require_pyarrow():
    try:
        import pyarrow  # noqa: F401
        import pandas  # noqa: F401
    except ImportError as e:  # pragma: no cover - env dependent
        raise ImportError("result tables need pandas + pyarrow (available in the `smolvla3d` env)") from e


def _clean(value):
    """JSON/parquet-friendly scalars (numpy -> python; lists/dicts -> JSON strings)."""
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value)
    return value


def write_table(rows: list[dict], path: str, metadata: dict, overwrite: bool = False) -> str:
    """Write rows to parquet with run metadata. Refuses to overwrite unless asked."""
    _require_pyarrow()
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not rows:
        raise ValueError("no rows to write")
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} exists; refusing to overwrite")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    table = pa.Table.from_pylist([{k: _clean(r.get(k)) for k in keys} for r in rows])
    meta = dict(table.schema.metadata or {})
    meta[METADATA_KEY] = json.dumps(metadata, default=str).encode()
    pq.write_table(table.replace_schema_metadata(meta), path)
    return path


def read_table(path: str):
    """-> (pandas.DataFrame, metadata dict)."""
    _require_pyarrow()
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    meta = table.schema.metadata or {}
    return table.to_pandas(), json.loads(meta.get(METADATA_KEY, b"{}"))


def rate_table(df, metric: str, by: list[str], confidence: float = 0.95) -> list[dict]:
    """Success-style rate of a boolean/0-1 column per group, with Wilson intervals."""
    out = []
    groups = df.groupby(by, dropna=False, sort=True) if by else [((), df)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        vals = g[metric].dropna().astype(float)
        if not np.all(np.isin(vals, (0.0, 1.0))):
            raise ValueError(f"{metric} is not binary")
        k, n = int(vals.sum()), int(len(vals))
        lo, hi = wilson_interval(k, n, confidence)
        out.append(dict(zip(by, key), metric=metric, k=k, n=n, rate=k / n if n else float("nan"),
                        ci_lo=lo, ci_hi=hi, confidence=confidence))
    return out


def paired_comparison(df, metric: str, config_col: str, baseline: str, candidate: str,
                      pair_on: list[str], strata_col: str | None = None, n_boot: int = 10000,
                      seed: int = 0) -> dict:
    """Paired bootstrap of candidate - baseline on episodes matched by `pair_on` columns."""
    a = df[df[config_col] == baseline].set_index(pair_on)
    b = df[df[config_col] == candidate].set_index(pair_on)
    common = a.index.intersection(b.index).sort_values()
    if len(common) == 0:
        raise ValueError(f"no paired episodes between {baseline!r} and {candidate!r} on {pair_on}")
    strata = a.loc[common, strata_col].to_numpy() if strata_col else None
    res = paired_bootstrap(a.loc[common, metric].astype(float).to_numpy(),
                           b.loc[common, metric].astype(float).to_numpy(), n_boot=n_boot, seed=seed, strata=strata)
    res.update(metric=metric, baseline=baseline, candidate=candidate, pair_on=pair_on,
               unpaired_dropped=int(len(a) + len(b) - 2 * len(common)))
    return res
