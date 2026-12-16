# Development plan - attendance system

Goal: turn the face recognition project into an attendance system with check-in and check-out. The person presses "Check in" or "Check out" on the screen; the button sets only the event type. The identity always comes from the face.

## Stack (change here if you decide otherwise)
- Backend: FastAPI, SQLAlchemy, SQLite (PostgreSQL-ready), pytest.
- Frontend: React + Vite + TypeScript, Tailwind CSS, react-i18next.
- Face recognition stays in Python and reuses FaceEngine.

## Phase 0 - Preparation (manual, before the agent starts)
- Tag the working demo as demo-v1 and work on the branch "attendance".
- Recalibrate the threshold with a better camera and at least 5 different people.
Done when: demo-v1 exists and the new threshold is recorded in README.md.

## Phase 1 - Backend skeleton
- FastAPI app, config from environment, database models, migrations.
- Tables: employees (id, name, active, consent_at, created_at), embeddings (id, employee_id, vector float32 bytes, created_at), attendance_events (id, employee_id, type in/out, timestamp, score, flagged, note), admins (id, username, password_hash).
- Admin login and employees CRUD.
Done when: tests pass and the API docs page lists all endpoints.

## Phase 2 - Recognition and attendance sessions
- One-off script to import existing enrolled/*.npy into the database.
- Endpoint that accepts a JPEG frame (in memory only) and returns the best match and score. Compare against all embeddings with vectorized cosine similarity.
- Note: Phase 2 matching only loads embeddings of active employees.
- Attendance session: a kiosk starts a session with a type (in/out), sends frames about 5 per second for up to 10 seconds. The server keeps votes in memory. An employee is confirmed when they win at least ATTENDANCE_VOTE_MIN of the last ATTENDANCE_VOTE_WINDOW frames (defaults 7 of 10) with score >= ATTENDANCE_MATCH_THRESHOLD (default = MATCH_THRESHOLD).
- Saving an event: ignore a duplicate of the same type for the same employee within ATTENDANCE_DEDUP_SECONDS (default 120). Odd sequences (out without in, in twice) are saved with flagged = true, never hidden.
Done when: a registered person is confirmed and saved once; an unregistered person saves nothing; no frame is written anywhere.

## Phase 3 - Kiosk UI
- Screens as described in docs/DESIGN.md: home, scanning, confirmation with 5 second cancel, not recognized, errors.
Done when: the full flow works with a real camera in the browser.

## Phase 4 - Admin dashboard
- Login, dashboard, employees, enrollment from the browser (15 frames in varied poses, embeddings only), attendance log with filters and CSV export, daily summary (first in, last out, total hours, flagged), manual correction with an audit note, settings.
Done when: every page handles loading, empty and error states.

## Phase 5 - Quality
- Tests for duplicate rule, voting and API. Complete README run instructions. Manual test checklist.

## Phase 6 - Hardening (optional, after the demo)
- Liveness check against printed photos, encryption of embeddings at rest, retention policy, PostgreSQL, Docker.

## Open decisions
- Final threshold per camera.
- Single kiosk or several.
- Hosting: local only for now.
## Motion
- Tier 1 items of docs/MOTION.md are built with the kiosk (Phase 3) and the dashboard (Phase 4).
- Tier 2 items are built in Phase 5.
- Tier 3 items come after the demo.

### Phase 2 acceptance follow-up

Verify automatic confirmation, cancellation, consent withdrawal, duplicate receipts and alternating attendance events. Run a real-camera trial before closing Phase 2. Use a single application worker; restart recovery of pending sessions and multi-worker coordination remain future hardening tasks.
