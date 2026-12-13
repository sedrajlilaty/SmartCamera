@'
# AGENTS.md - read this first

Project: Face Attendance, an extension of the Smart Discrimination Camera graduation project.

Read these files in this order before changing anything:
1. README.md - what already exists and how it works
2. RULES.md - hard rules (privacy, security, scope, git, testing)
3. docs/PLAN.md - what to build and in which order
4. docs/DESIGN.md - UI layout, theme, copy

## Existing core (do not change its behavior)
- config.py: settings and paths. You may ADD new keys. Never change existing values.
- face_engine.py: class FaceEngine with detect(frame), get_embedding(frame, face), similarity(emb1, emb2).
- tracker.py: Track and FaceTracker (ID per face, vote window).
- enroll.py, recognize.py: command-line scripts.
- models/: YuNet and SFace ONNX files. enrolled/: personal embeddings (gitignored).

## Facts to respect
- Embeddings are float32 vectors of shape (1,128). Similarity is cosine similarity.
- MATCH_THRESHOLD was calibrated on a weak laptop camera and must stay configurable.
- OpenCV 5 is installed. The warning "Targets are not supported by the new graph engine" is harmless.
- Frames are BGR numpy arrays.

## Working mode
- Work on the branch "attendance". One phase of docs/PLAN.md at a time.
- Stop after each phase, run the tests, commit, and summarize what you did and every assumption you made.
'@ | Set-Content -Path AGENTS.md -Encoding utf8
Also read docs/PROGRESS.md at the start of every thread, and update it at the end of every phase.
