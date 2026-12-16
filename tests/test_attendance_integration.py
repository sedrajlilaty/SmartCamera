from datetime import datetime, timezone
import numpy as np
import pytest
from sqlalchemy import select, func
from backend.attendance.sessions import SessionManager, SessionState, InvalidSessionStateError
from backend.attendance.voting import VotingConfig, SlidingWindowVoting, FrameVote, VoteDecision
from backend.attendance.service import AttendanceService
from backend.recognition.cache import EmbeddingCache
from backend.recognition.service import RecognitionResult, RecognitionStatus
from backend.recognition.embeddings import embedding_to_bytes
from backend.models import Employee, Embedding, AttendanceEvent, AttendanceType


def test_sliding_window():
    voting = SlidingWindowVoting()
    for _ in range(3):
        assert voting.add_vote(FrameVote()) is None
    for _ in range(6):
        assert voting.add_vote(FrameVote(1, .9)) is None
    assert voting.add_vote(FrameVote(1, .8)).supporting_votes == 7
    voting.reset()
    assert voting.vote_count == 0


@pytest.mark.parametrize("cancel", [True, False])
def test_session_confirmation(cancel):
    now = [0.0]
    manager = SessionManager(clock=lambda: now[0], voting_config=VotingConfig())
    sid = manager.create(AttendanceType.IN).session_id
    for i in range(10):
        now[0] = i * .2
        token = manager.begin_frame(sid)
        snapshot = manager.finish_frame(sid, token, result=RecognitionResult(RecognitionStatus.MATCHED, 1, .9, 1))
    assert snapshot.state == SessionState.PENDING
    calls = []
    def save(*args):
        calls.append(args)
        return True
    with pytest.raises(InvalidSessionStateError):
        manager.finalize(sid, save)
    if cancel:
        manager.cancel(sid)
    now[0] += 5.1
    if cancel:
        with pytest.raises(InvalidSessionStateError):
            manager.finalize(sid, save)
        assert not calls
    else:
        assert manager.finalize(sid, save).state == SessionState.CONFIRMED
        manager.finalize(sid, save)
        assert len(calls) == 1


def test_persistence_dedup_and_consent(db):
    employee = Employee(name="Synthetic", consent_at=datetime.now(timezone.utc))
    db.add(employee)
    db.flush()
    db.add(Embedding(employee_id=employee.id, vector=embedding_to_bytes(np.ones(128, dtype=np.float32))))
    db.commit()
    decision = VoteDecision(employee.id, .9, 7, 10)
    service = AttendanceService(EmbeddingCache())
    assert service.save(db, "a"*32, AttendanceType.IN, decision)
    assert service.save(db, "a"*32, AttendanceType.IN, decision)
    assert service.save(db, "b"*32, AttendanceType.IN, decision)
    assert db.scalar(select(func.count()).select_from(AttendanceEvent)) == 1
    employee.active = False
    db.commit()
    assert not service.save(db, "c"*32, AttendanceType.OUT, decision)
    assert db.scalar(select(func.count()).select_from(AttendanceEvent)) == 1
