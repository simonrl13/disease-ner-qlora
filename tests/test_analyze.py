import pytest

from ner import analyze
from ner.analyze import ci, fp_breakdown, micro_f1, overlap_with_train, paired_bootstrap, percentile


def test_preregistered_settings():
    assert analyze.N_RESAMPLES == 10_000 and analyze.SEED == 20261126
    assert analyze.BASE == "B0" and analyze.Q_ADAPTER == "lr2e-04-ep2"


def test_percentile_linear():
    xs = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert percentile(xs, 0.0) == 0.0 and percentile(xs, 1.0) == 4.0
    assert percentile(xs, 0.5) == 2.0
    assert percentile(xs, 0.025) == pytest.approx(0.1)  # h = 4 * 0.025
    assert percentile([0.0, 10.0], 0.975) == pytest.approx(9.75)


def test_micro_f1_from_summed_counts():
    # summed, not averaged per sentence: (1+0, 0+1, 0+1) -> P 0.5, R 0.5
    assert micro_f1([(1, 0, 0), (0, 1, 1)]) == pytest.approx(0.5)


def test_bootstrap_paired_identical_systems_give_zero():
    rows = [(1, 0, 0), (0, 1, 1), (2, 1, 0)] * 10
    assert set(paired_bootstrap(rows, rows, n=200)) == {0.0}


def test_bootstrap_deterministic_and_seeded():
    a = [(1, 0, 0), (0, 1, 1), (2, 0, 1)] * 5
    b = [(0, 1, 1), (1, 0, 0), (1, 1, 1)] * 5
    assert paired_bootstrap(a, b, n=50) == paired_bootstrap(a, b, n=50)
    assert paired_bootstrap(a, b, n=50) != paired_bootstrap(a, b, n=50, seed=1)


def test_bootstrap_rejects_unpaired():
    with pytest.raises(ValueError):
        paired_bootstrap([(1, 0, 0)], [(1, 0, 0), (0, 0, 1)])


def test_ci_verdicts():
    better = [(1, 0, 0)] * 50
    worse = [(0, 1, 1)] * 50
    assert ci(better, worse)["verdict"] == "fine-tuning helped"
    assert ci(worse, better)["verdict"] == "fine-tuning hurt"
    assert ci(better, better)["verdict"] == "inconclusive"  # interval [0, 0] is neither > 0 nor < 0


def test_fp_breakdown_classes():
    rec = {"gold_spans": [[2, 4], [8, 9]], "pred_spans": [[2, 4], [3, 5], [0, 1], [8, 9], [6, 7]], "phantoms": 2}
    # [2,4] and [8,9] correct; [3,5] overlaps gold [2,4]; [0,1] and [6,7] touch no gold span
    assert fp_breakdown(rec) == {"no_overlap": 2, "boundary": 1, "phantom": 2}


def test_fp_breakdown_adjacent_is_not_overlap():
    rec = {"gold_spans": [[2, 4]], "pred_spans": [[4, 5], [1, 2]], "phantoms": 0}
    assert fp_breakdown(rec) == {"no_overlap": 2, "boundary": 0, "phantom": 0}


def test_overlap_with_train():
    train = [["a", "b"], ["c"]]
    assert overlap_with_train([["c"], ["a"], ["a", "b"], ["b", "a"]], train) == [0, 2]
