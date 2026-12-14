# RULES.md - mandatory rules

## Privacy (hard requirements)
- Never write face images or video frames to disk or to the database. Process frames in memory only.
- Store only embeddings. They are biometric data: treat them as sensitive.
- Never save snapshots of unknown people.
- Every employee needs a recorded consent date before enrollment.
- Deleting an employee deletes their embeddings and their enrollment data.
- Never commit enrolled/, database files, .env files, or any personal data. Keep .gitignore up to date.

## Security
- Hash admin passwords with bcrypt or argon2. Never store or log plain passwords.
- Secrets come from environment variables, never from the repository.
- Admin endpoints require authentication. Kiosk endpoints expose no personal data besides the confirmed name.
- Validate all inputs. Limit login attempts. Restrict CORS to the known frontend origin.
- Never log embeddings or raw frames.

## Scope of changes
- Do not modify the behavior of face_engine.py or tracker.py. Import and reuse them.
- Add new settings to config.py; do not change existing values.
- New backend code goes in backend/, the React app in web/, tests in tests/.

## Git
- Work on the branch "attendance". Small commits, one per logical step.
- Commit messages: plain English, a short title line plus a short paragraph. No bullet lists.
- Never force-push. Never commit generated or personal files.

## Code quality
- Python: type hints, small functions, no duplicated logic, clear names.
- Frontend: TypeScript, reusable components, all texts through i18n (Arabic and English).
- Keep requirements.txt and package.json accurate.

## Testing and definition of done
- Write tests for the duplicate-event rule, the voting logic, and the main API endpoints.
- A phase is done only when the tests pass, the app runs from the README instructions, and the acceptance points in docs/PLAN.md are met.

## Communication
- At the end of every phase write a short summary: what changed, how to run it, and every assumption you made.
- If a requirement is unclear, choose the safest option and state it in the summary.
## Local personal data
- Do not open, read, print or summarize anything inside enrolled/ or known_faces/. They hold biometric data.

## Data retention
- Embeddings can be deleted at any time (for example after consent withdrawal).
- Attendance records are kept while the employee exists and are never silently deleted.
