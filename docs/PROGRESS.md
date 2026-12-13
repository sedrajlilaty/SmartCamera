# Progress log

Update this file at the end of every phase: what was done, how to run and test it, assumptions made, and open issues. Read it at the start of every new thread.

## Phase 0
- demo-v1 is tagged. The branch "attendance" holds the docs and the motion spec.

## Phase 1 - Backend skeleton

Completed on 2026-12-13.

### What was done

- Added a FastAPI application under `backend/` with environment-based settings and restricted, configurable CORS.
- Added SQLAlchemy models and an initial Alembic migration for employees, embeddings, attendance events, and administrators. Embeddings are constrained to 512 bytes (128 float32 values), and their employee foreign key uses database-level `ON DELETE CASCADE`.
- Added administrator authentication using Argon2 password hashes and a signed, short-lived HttpOnly cookie. Login attempts are limited per client IP and username.
- Added an interactive command-line tool for creating the first administrator, with no default or command-line password.
- Added protected employee create, list, read, update, and delete endpoints. Employee creation rejects missing consent dates.
- Added automated tests for hashing, login, rate limiting, authentication on every employee endpoint, required consent, CRUD, and database-level embedding cascade deletion.
- Added `.env.example`, backend dependencies, ignore rules for local state, backend run instructions, and pytest discovery configuration.

### Run and test

Follow the exact PowerShell commands in the README section "Run the backend." Run `python -m pytest -q` from the project root. The Phase 1 result is 12 passing tests.

### Assumptions

- The application is a local, single-process deployment for now, matching the plan's hosting decision. The in-memory login limiter therefore does not coordinate across multiple workers or machines; a shared store can replace it if deployment expands.
- A signed session cookie with a 30-minute default lifetime is preferable to exposing a token to browser JavaScript. Production HTTPS deployments must set `ATTENDANCE_COOKIE_SECURE=true`.
- Consent timestamps must include an explicit timezone. Employee names are trimmed and cannot be blank.
- Attendance events are retained and are not cascaded when an employee is deleted; the hard privacy rule specifically requires employee enrollment data and embeddings to be removed. The database prevents deleting an employee who already has retained attendance events unless those records are handled deliberately in a later phase.
- SQLite is the default database. SQLAlchemy types and Alembic migrations avoid SQLite-only application code so a PostgreSQL URL can be used later with an appropriate driver.
- `test_engine.py` is an interactive camera utility, not an automated test. Pytest discovery is restricted to `tests/` so it does not open the camera during the backend suite.

### Open issues and deviations

- There are no Phase 1 deviations from `docs/PLAN.md`.
- Phase 0 says the recalibrated threshold is recorded in README, but README does not state the resulting numeric value. This pre-existing Phase 0 documentation gap was not changed during Phase 1.
- Several original project documents still contain literal PowerShell here-string wrapper text. Only README was cleaned because Phase 1 required editing it; broader documentation cleanup is outside this phase.
- The test suite emits one dependency deprecation warning from Starlette's test client and AnyIO. It does not affect the passing tests or server behavior.

## Phase 1 verification

Completed on 2026-12-13. The test harness now uses a project-local temporary directory, disables pytest's cache provider, supplies throwaway settings without reading `.env`, creates a temporary SQLite file, and applies the production Alembic migration before each test. Sixteen end-to-end API scenarios plus the existing unit tests pass with `python -m pytest -q` (29 tests total).

Verification found and fixed one bug: logout removed the browser cookie but a copied old signed cookie could still be replayed. Logged-out session tokens are now revoked in memory until their short expiry. This matches the current single-process deployment assumption; a shared revocation store would be required for multiple workers.

The current attendance-event deletion behavior was documented without changing it. If an employee has an attendance event, the database foreign key prevents deletion, the API currently returns 500, and both the employee and event remain. A product policy and friendlier API response remain open decisions.
