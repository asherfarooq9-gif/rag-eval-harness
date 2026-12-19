import pytest

from rag_eval.stats import cohen_kappa, kappa_interval, mean, paired_bootstrap, percentile


def test_percentile_and_mean():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    assert percentile([], 50) is None and mean([]) is None
    assert percentile(list(range(101)), 95) == 95


def test_bootstrap_detects_clear_difference():
    a = [0.5] * 30
    b = [0.9 + 0.01 * (i % 3) for i in range(30)]
    res = paired_bootstrap(a, b, seed=1)
    assert res is not None and res.significant and res.ci_low > 0.3


def test_bootstrap_identical_is_not_significant():
    res = paired_bootstrap([0.1, 0.9, 0.5, 0.7], [0.1, 0.9, 0.5, 0.7])
    assert res is not None and res.mean_diff == 0 and not res.significant


def test_bootstrap_noisy_small_sample_is_not_significant():
    res = paired_bootstrap([0.2, 0.9, 0.4, 0.8, 0.3], [0.3, 0.7, 0.5, 0.6, 0.4], seed=2)
    assert res is not None and not res.significant


def test_bootstrap_is_deterministic_and_validates():
    a, b = [0.1, 0.4, 0.2], [0.3, 0.2, 0.9]
    assert paired_bootstrap(a, b, seed=3) == paired_bootstrap(a, b, seed=3)
    assert paired_bootstrap([], []) is None
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 2.0])


def test_kappa_known_values():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    # hand-computed: po=0.70, pe=0.7*0.6+0.3*0.4=0.54 -> (0.70-0.54)/0.46
    human = [True] * 25 + [True] * 10 + [False] * 5 + [False] * 10
    auto = [True] * 25 + [False] * 10 + [True] * 5 + [False] * 10
    assert cohen_kappa(human, auto) == pytest.approx(0.16 / 0.46)
    assert cohen_kappa([True, True], [True, True]) is None  # chance agreement 1: undefined
    with pytest.raises(ValueError):
        cohen_kappa([True], [True, False])


def test_kappa_interval_brackets_estimate():
    human = [True] * 20 + [False] * 20
    auto = [True] * 17 + [False] * 3 + [False] * 17 + [True] * 3
    lo, hi = kappa_interval(human, auto) or (0, 0)
    k = cohen_kappa(human, auto)
    assert k is not None and lo <= k <= hi
