import pytest
from backend.evaluation.calibration import evaluate_thresholds, approximate_eer


def test_separated_scores():
    rows = evaluate_thresholds([.8,.9], [.1,.2], [.5])
    assert rows[0]["far"] == rows[0]["frr"] == 0
    assert approximate_eer(rows) == (.5, 0)


def test_empty_scores():
    with pytest.raises(ValueError):
        evaluate_thresholds([], [.2], [.5])


def test_identity_grid():
    from backend.evaluation.calibration import evaluate_identity_grid
    rows = evaluate_identity_grid([.9,.9], [.2,-.1], [.8,.8], [.01,.2], [.6], [.05])
    assert rows[0]['far'] == .5
    assert rows[0]['frr'] == .5
