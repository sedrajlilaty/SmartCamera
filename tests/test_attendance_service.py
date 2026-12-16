from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
from sqlalchemy import select, func
from backend.models import Employee, Embedding, AttendanceEvent, AttendanceReceipt, AttendanceType
from backend.attendance.service import AttendanceService
from backend.attendance.voting import VoteDecision, VotingConfig
from backend.attendance.sessions import SessionManager, SessionState
from backend.attendance.worker import finalize_ready
from backend.recognition.cache import EmbeddingCache
from backend.recognition.embeddings import embedding_to_bytes
from backend.recognition.service import RecognitionResult, RecognitionStatus


@pytest.fixture
def setup(db):
    now = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
    employee = Employee(name="Synthetic", consent_at=now[0])
    db.add(employee)
    db.flush()
    db.add(Embedding(employee_id=employee.id, vector=embedding_to_bytes(np.ones(128, dtype=np.float32))))
    db.commit()
    return AttendanceService(EmbeddingCache(), clock=lambda: now[0]), VoteDecision(employee.id, .9, 7, 10), now


def count(db, model):
    return db.scalar(select(func.count()).select_from(model))


def test_alternating_events(db, setup):
    service, decision, now = setup
    for n, kind in enumerate([AttendanceType.IN, AttendanceType.OUT, AttendanceType.IN]):
        assert not service.record(db, str(n)*32, kind, decision).deduplicated
        now[0] += timedelta(seconds=30)
    assert count(db, AttendanceEvent) == 3


def test_duplicate_receipt_survives_interval(db, setup):
    service, decision, now = setup
    service.record(db, 'a'*32, AttendanceType.IN, decision)
    assert service.record(db, 'b'*32, AttendanceType.IN, decision).deduplicated
    now[0] += timedelta(seconds=120)
    assert service.record(db, 'b'*32, AttendanceType.IN, decision).deduplicated
    assert not service.record(db, 'c'*32, AttendanceType.IN, decision).deduplicated
    assert count(db, AttendanceEvent) == 2
    assert count(db, AttendanceReceipt) == 3


def test_cache_preserved(db, setup):
    service, decision, _ = setup
    service.cache.size(db)
    service.record(db, 'a'*32, AttendanceType.IN, decision)
    assert service.cache.is_loaded


def test_concurrent_duplicate(database_harness, db, setup):
    service, decision, _ = setup
    def record(n):
        with database_harness.sessions() as session:
            return service.record(session, str(n)*32, AttendanceType.IN, decision)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(record, range(4)))
    assert sum(not r.deduplicated for r in results) == 1
    assert count(db, AttendanceReceipt) == 4


@pytest.mark.parametrize('withdraw', [False, True])
def test_worker_finalizes(database_harness, db, setup, withdraw):
    service, decision, _ = setup
    clock = [0.0]
    manager = SessionManager(clock=lambda: clock[0], voting_config=VotingConfig())
    sid = manager.create(AttendanceType.IN).session_id
    for n in range(10):
        clock[0] = n*.2
        token = manager.begin_frame(sid)
        manager.finish_frame(sid, token, result=RecognitionResult(RecognitionStatus.MATCHED, decision.employee_id, .9, 1))
    finalize_ready(manager, service, database_harness.sessions)
    assert manager.get(sid).state == SessionState.PENDING
    if withdraw:
        employee = db.get(Employee, decision.employee_id)
        employee.consent_withdrawn_at = datetime.now(timezone.utc)
        db.commit()
    clock[0] += 5.1
    finalize_ready(manager, service, database_harness.sessions)
    snapshot = manager.get(sid)
    assert snapshot.state == (SessionState.CANCELLED if withdraw else SessionState.CONFIRMED)
    assert snapshot.employee_name == (None if withdraw else 'Synthetic')
    assert count(db, AttendanceEvent) == (0 if withdraw else 1)


def test_commit_failure_rolls_back(db, setup, monkeypatch):
    service, decision, _ = setup
    def fail():
        raise RuntimeError('synthetic failure')
    with monkeypatch.context() as patch:
        patch.setattr(db, 'commit', fail)
        with pytest.raises(RuntimeError):
            service.record(db, 'a'*32, AttendanceType.IN, decision)
    assert count(db, AttendanceEvent) == 0
    assert count(db, AttendanceReceipt) == 0
    assert service.record(db, 'a'*32, AttendanceType.IN, decision)
