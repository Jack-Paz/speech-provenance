import numpy as np

from voicebench.cache import DiskCache
from voicebench.metrics.stats import accept_rate, bootstrap_ci, eer, threshold_at_far


def test_bootstrap_ci_covers_mean():
    x = np.random.default_rng(0).normal(1.0, 0.1, 200)
    m, lo, hi = bootstrap_ci(x)
    assert lo < m < hi
    assert lo < 1.0 < hi


def test_eer_separable_and_overlapping():
    assert eer([0.9, 0.8, 0.7], [0.1, 0.2, 0.3])[0] == 0.0
    rng = np.random.default_rng(0)
    e, _ = eer(rng.normal(0, 1, 5000), rng.normal(0, 1, 5000))
    assert abs(e - 0.5) < 0.03
    # Two unit Gaussians 2 sd apart have EER = Phi(-1) = 0.1587.
    e, thr = eer(rng.normal(2, 1, 20000), rng.normal(0, 1, 20000))
    assert abs(e - 0.1587) < 0.01
    assert abs(thr - 1.0) < 0.1


def test_threshold_at_far():
    non = np.linspace(0, 1, 1001)
    thr = threshold_at_far(non, 0.01)
    assert abs(accept_rate(non, thr) - 0.01) < 0.002


def test_cache_calls_once(tmp_path):
    cache = DiskCache(tmp_path)
    calls = []

    def call():
        calls.append(1)
        return b"body"

    for _ in range(3):
        assert cache.get_or_call("p", "op", {"a": 1}, b"x", call, "json") == b"body"
    assert len(calls) == 1
    cache.get_or_call("p", "op", {"a": 2}, b"x", call, "json")
    cache.get_or_call("p", "op", {"a": 1}, b"y", call, "json")
    assert len(calls) == 3
