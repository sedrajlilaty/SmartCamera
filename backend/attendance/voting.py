from dataclasses import dataclass
from math import isfinite
from typing import Protocol

from config import MATCH_THRESHOLD

from backend.recognition.service import (
    RecognitionResult,
    RecognitionStatus,
)


@dataclass(frozen=True, slots=True)
class VotingConfig:
    """Configuration for recognition voting."""

    window_size: int = 10

    required_votes: int = 7

    threshold: float = MATCH_THRESHOLD

    def __post_init__(self) -> None:

        if type(self.window_size) is not int:
            raise ValueError(
                "Window size must be an integer"
            )

        if self.window_size <= 0:
            raise ValueError(
                "Window size must be positive"
            )

        if type(self.required_votes) is not int:
            raise ValueError(
                "Required votes must be an integer"
            )

        if not 1 <= self.required_votes <= self.window_size:
            raise ValueError(
                "Required votes must be within window size"
            )

        if self.required_votes <= self.window_size / 2:
            raise ValueError(
                "Required votes must form a strict majority"
            )

        if not isfinite(self.threshold):
            raise ValueError(
                "Threshold must be finite"
            )

        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(
                "Threshold must be between 0 and 1"
            )


@dataclass(frozen=True, slots=True)
class FrameVote:
    """A normalized vote from one valid frame."""

    employee_id: int | None = None

    score: float | None = None

    def __post_init__(self) -> None:

        if self.employee_id is None:

            if self.score is not None:
                raise ValueError(
                    "Unknown votes cannot contain a score"
                )

            return

        if (
            type(self.employee_id) is not int
            or self.employee_id <= 0
        ):
            raise ValueError(
                "Employee ID must be a positive integer"
            )

        if self.score is None:
            raise ValueError(
                "Matched votes require a score"
            )

        if not isfinite(self.score):
            raise ValueError(
                "Vote score must be finite"
            )

        if not 0.0 <= self.score <= 1.0:
            raise ValueError(
                "Vote score must be between 0 and 1"
            )

    @property
    def is_known(self) -> bool:
        return self.employee_id is not None


@dataclass(frozen=True, slots=True)
class VoteDecision:
    """An accepted recognition candidate."""

    employee_id: int

    score: float

    supporting_votes: int

    total_votes: int

    def __post_init__(self) -> None:

        FrameVote(
            employee_id=self.employee_id,
            score=self.score,
        )

        if self.employee_id is None:
            raise ValueError(
                "A decision requires an employee ID"
            )

        if (
            type(self.total_votes) is not int
            or self.total_votes <= 0
        ):
            raise ValueError(
                "Total votes must be a positive integer"
            )

        if (
            type(self.supporting_votes) is not int
            or not 1 <= self.supporting_votes <= self.total_votes
        ):
            raise ValueError(
                "Invalid supporting vote count"
            )

        if self.supporting_votes <= self.total_votes / 2:
            raise ValueError(
                "Decision requires a strict majority"
            )

    @property
    def agreement(self) -> float:

        return (
            self.supporting_votes
            / self.total_votes
        )


def result_to_vote(
    result: RecognitionResult,
    threshold: float = MATCH_THRESHOLD,
) -> FrameVote | None:
    """Convert a recognition result into a normalized vote."""

    if not isfinite(threshold):
        raise ValueError(
            "Threshold must be finite"
        )

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            "Threshold must be between 0 and 1"
        )

    if not isinstance(
        result.status,
        RecognitionStatus,
    ):
        raise ValueError(
            "Invalid recognition status"
        )

    if result.status in (
        RecognitionStatus.INVALID_FRAME,
        RecognitionStatus.FRAME_TOO_LARGE,
    ):
        return None

    if result.status != RecognitionStatus.MATCHED:
        return FrameVote()

    if result.face_count != 1:
        return FrameVote()

    if result.employee_id is None:
        return FrameVote()

    if result.score is None:
        return FrameVote()

    if not isfinite(result.score):
        return FrameVote()

    if not threshold <= result.score <= 1.0:
        return FrameVote()

    if (
        type(result.employee_id) is not int
        or result.employee_id <= 0
    ):
        return FrameVote()

    return FrameVote(
        employee_id=result.employee_id,
        score=result.score,
    )


class VoteAggregator(Protocol):
    """Contract for a session-specific vote aggregator."""

    def add_vote(
        self,
        vote: FrameVote,
    ) -> VoteDecision | None:
        ...

    def reset(self) -> None:
        ...

    @property
    def vote_count(self) -> int:
        ...


class PendingVoteAggregator:
    """Fail-closed placeholder until voting is implemented."""

    def __init__(
        self,
        config: VotingConfig | None = None,
    ) -> None:

        self._config = (
            config
            if config is not None
            else VotingConfig()
        )

    def add_vote(
        self,
        vote: FrameVote,
    ) -> VoteDecision | None:

        raise NotImplementedError(
            "Recognition voting is not implemented yet"
        )

    def reset(self) -> None:
        pass

    @property
    def vote_count(self) -> int:
        return 0


class SlidingWindowVoting:
    def __init__(self, config: VotingConfig | None = None) -> None:
        from collections import deque
        self.config = config or VotingConfig()
        self._votes = deque(maxlen=self.config.window_size)

    @property
    def vote_count(self) -> int:
        return len(self._votes)

    def reset(self) -> None:
        self._votes.clear()

    def add_vote(self, vote: FrameVote) -> VoteDecision | None:
        from collections import Counter
        if not isinstance(vote, FrameVote):
            raise TypeError("Expected FrameVote")
        self._votes.append(vote if vote.is_known and vote.score >= self.config.threshold else FrameVote())
        if self.vote_count < self.config.window_size:
            return None
        counts = Counter(v.employee_id for v in self._votes if v.is_known)
        if not counts:
            return None
        employee_id, count = counts.most_common(1)[0]
        if count < self.config.required_votes:
            return None
        score = sum(v.score for v in self._votes if v.employee_id == employee_id) / count
        return VoteDecision(employee_id, score, count, self.vote_count)
