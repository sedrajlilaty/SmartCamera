from backend.evaluation.benchmark import benchmark


def test_benchmark():
    calls = []
    result = benchmark(lambda: calls.append(1), repetitions=3, warmup=2)
    assert len(calls) == 5
    assert result["samples"] == 3
    assert result["p95_ms"] >= 0
