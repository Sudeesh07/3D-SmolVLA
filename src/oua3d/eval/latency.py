"""Latency harness: warm-up, then N timed calls (CUDA events on GPU, perf_counter on CPU).

On CUDA each call is bracketed by its own pair of events on the current stream and the
stream is synchronised after every call, so the measured time is the full GPU time of
that call (not overlapped with the next one). Host-side work inside `fn` (numpy
pre-processing, transfers) is included, because the end event is recorded after `fn`
returns.
"""

import time
from typing import Callable

import numpy as np


def _stats(ms: np.ndarray) -> dict:
    return dict(n=int(len(ms)), mean_ms=float(ms.mean()), std_ms=float(ms.std()), median_ms=float(np.median(ms)),
                p90_ms=float(np.quantile(ms, 0.9)), p99_ms=float(np.quantile(ms, 0.99)),
                min_ms=float(ms.min()), max_ms=float(ms.max()))


def measure_latency(fn: Callable[[], object], warmup: int = 20, iters: int = 200, device: str = "cuda") -> dict:
    """Time fn() `iters` times after `warmup` untimed calls. device: 'cuda', 'cuda:N' or 'cpu'."""
    if iters < 1 or warmup < 0:
        raise ValueError("need iters >= 1 and warmup >= 0")
    use_cuda = str(device).startswith("cuda")
    if use_cuda:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA timing requested but no CUDA device is available")
        dev = torch.device(device)
    for _ in range(warmup):
        fn()
    times = np.zeros(iters)
    if use_cuda:
        torch.cuda.synchronize(dev)
        for i in range(iters):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize(dev)
            times[i] = start.elapsed_time(end)
    else:
        for i in range(iters):
            t = time.perf_counter()
            fn()
            times[i] = 1e3 * (time.perf_counter() - t)
    out = _stats(times)
    out.update(warmup=warmup, timer="cuda_events" if use_cuda else "perf_counter", device=str(device))
    return out
