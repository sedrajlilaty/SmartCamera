
from dataclasses import FrozenInstanceError

import pytest

from backend.attendance.voting import (
    FrameVote,
    PendingVoteAggregator,
    VoteDecision,
    VotingConfig,
    result_to_vote,
)

from backend.recognition.service import (
    RecognitionResult,
    RecognitionStatus,
)


def make_result(
    status=RecognitionStatus.MATCHED,
    employee_id=1,
    score=0.8,
    face_count=1,
):
    return RecognitionResult(
        status=status,
        employee_id=employee_id,
        score=score,
        face_count=face_count,
    )


def test_default_voting_config():

    config = VotingConfig()

    assert config.window_size == 10
    assert config.required_votes == 7


def test_custom_voting_config():

    config = VotingConfig(
        window_size=5,
        required_votes=4,
        threshold=0.75,
    )

    assert config.window_size == 5
    assert config.required_votes == 4
    assert config.threshold == 0.75


@pytest.mark.parametrize(
    "window_size",
    [0, -1, 1.5, True],
)
def test_invalid_window_size(window_size):

    with pytest.raises(ValueError):

        VotingConfig(
            window_size=window_size,
        )


@pytest.mark.parametrize(
    "required_votes",
    [0, -1, 11, 5, 4, 7.5, True],
)
def test_invalid_required_votes(required_votes):

    with pytest.raises(ValueError):

        VotingConfig(
            required_votes=required_votes,
        )


@pytest.mark.parametrize(
    "threshold",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_config_threshold(threshold):

    with pytest.raises(ValueError):

        VotingConfig(
            threshold=threshold,
        )


def test_config_is_immutable():

    config = VotingConfig()

    with pytest.raises(FrozenInstanceError):

        config.window_size = 20


def test_known_vote():

    vote = FrameVote(
        employee_id=1,
        score=0.8,
    )

    assert vote.is_known is True
    assert vote.employee_id == 1
    assert vote.score == 0.8


def test_unknown_vote():

    vote = FrameVote()

    assert vote.is_known is False
    assert vote.employee_id is None
    assert vote.score is None


def test_unknown_vote_cannot_have_score():

    with pytest.raises(ValueError):

        FrameVote(
            employee_id=None,
            score=0.8,
        )


def test_known_vote_requires_score():

    with pytest.raises(ValueError):

        FrameVote(
            employee_id=1,
        )


@pytest.mark.parametrize(
    "employee_id",
    [0, -1, 1.5, True],
)
def test_invalid_vote_employee_id(employee_id):

    with pytest.raises(ValueError):

        FrameVote(
            employee_id=employee_id,
            score=0.8,
        )


@pytest.mark.parametrize(
    "score",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_vote_score(score):

    with pytest.raises(ValueError):

        FrameVote(
            employee_id=1,
            score=score,
        )


def test_vote_is_immutable():

    vote = FrameVote(
        employee_id=1,
        score=0.8,
    )

    with pytest.raises(FrozenInstanceError):

        vote.employee_id = 2


def test_matched_result_to_vote():

    result = make_result()

    vote = result_to_vote(
        result,
        threshold=0.6,
    )

    assert vote == FrameVote(
        employee_id=1,
        score=0.8,
    )


def test_threshold_boundary():

    result = make_result(
        score=0.6,
    )

    vote = result_to_vote(
        result,
        threshold=0.6,
    )

    assert vote.is_known is True


def test_below_threshold_becomes_unknown():

    result = make_result(
        score=0.59,
    )

    vote = result_to_vote(
        result,
        threshold=0.6,
    )

    assert vote == FrameVote()


@pytest.mark.parametrize(
    "status",
    [
        RecognitionStatus.UNKNOWN,
        RecognitionStatus.NO_FACE,
        RecognitionStatus.MULTIPLE_FACES,
    ],
)
def test_unrecognized_result_becomes_unknown(status):

    result = make_result(
        status=status,
    )

    assert result_to_vote(result) == FrameVote()


@pytest.mark.parametrize(
    "status",
    [
        RecognitionStatus.INVALID_FRAME,
        RecognitionStatus.FRAME_TOO_LARGE,
    ],
)
def test_invalid_frame_is_ignored(status):

    result = make_result(
        status=status,
    )

    assert result_to_vote(result) is None


@pytest.mark.parametrize(
    "face_count",
    [0, 2, 3],
)
def test_matched_result_requires_single_face(face_count):

    result = make_result(
        face_count=face_count,
    )

    assert result_to_vote(result) == FrameVote()


@pytest.mark.parametrize(
    "employee_id",
    [None, 0, -1, True, 1.5],
)
def test_invalid_result_employee_id(employee_id):

    result = make_result(
        employee_id=employee_id,
    )

    assert result_to_vote(result) == FrameVote()


@pytest.mark.parametrize(
    "score",
    [
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.1,
        1.1,
    ],
)
def test_invalid_result_score(score):

    result = make_result(
        score=score,
    )

    assert result_to_vote(result) == FrameVote()


@pytest.mark.parametrize(
    "threshold",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_conversion_threshold(threshold):

    with pytest.raises(ValueError):

        result_to_vote(
            make_result(),
            threshold=threshold,
        )


def test_invalid_recognition_status():

    result = make_result(
        status="invalid-status",
    )

    with pytest.raises(ValueError):

        result_to_vote(result)


def test_vote_decision():

    decision = VoteDecision(
        employee_id=1,
        score=0.8,
        supporting_votes=7,
        total_votes=10,
    )

    assert decision.employee_id == 1
    assert decision.score == 0.8
    assert decision.agreement == pytest.approx(0.7)


@pytest.mark.parametrize(
    "supporting_votes,total_votes",
    [
        (0, 10),
        (-1, 10),
        (11, 10),
        (5, 10),
        (4, 10),
        (1, 0),
        (1, -1),
        (7.5, 10),
        (7, 10.5),
    ],
)
def test_invalid_decision_counts(
    supporting_votes,
    total_votes,
):

    with pytest.raises(ValueError):

        VoteDecision(
            employee_id=1,
            score=0.8,
            supporting_votes=supporting_votes,
            total_votes=total_votes,
        )


def test_decision_requires_employee():

    with pytest.raises(ValueError):

        VoteDecision(
            employee_id=None,
            score=0.8,
            supporting_votes=7,
            total_votes=10,
        )


def test_decision_is_immutable():

    decision = VoteDecision(
        employee_id=1,
        score=0.8,
        supporting_votes=7,
        total_votes=10,
    )

    with pytest.raises(FrozenInstanceError):

        decision.employee_id = 2


def test_pending_aggregator_initial_count():

    aggregator = PendingVoteAggregator()

    assert aggregator.vote_count == 0


def test_pending_aggregator_fails_closed():

    aggregator = PendingVoteAggregator()

    with pytest.raises(NotImplementedError):

        aggregator.add_vote(
            FrameVote(
                employee_id=1,
                score=0.8,
            )
        )


def test_pending_aggregator_reset():

    aggregator = PendingVoteAggregator()

    aggregator.reset()

    assert aggregator.vote_count == 0
