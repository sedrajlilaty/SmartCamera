from time import perf_counter
import numpy as np


def benchmark(operation, repetitions: int = 100, warmup: int = 5):
    if repetitions < 1 or warmup < 0:
        raise ValueError("Invalid repetition count")
    for _ in range(warmup):
        operation()
    times = []
    for _ in range(repetitions):
        start = perf_counter()
        operation()
        times.append((perf_counter() - start) * 1000)
    return {"mean_ms": float(np.mean(times)), "p95_ms": float(np.percentile(times, 95)), "samples": repetitions}
