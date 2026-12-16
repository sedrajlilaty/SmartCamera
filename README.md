# Smart Discrimination Camera

Team: Sedra Jlilaty, Malek Al-Shaar

A camera that knows who is allowed and raises an alert only when it sees a stranger, instead of alerting on any motion.

## How it works
Camera -> face detection -> face embedding -> matching with enrolled people -> tracking and voting -> decision.

- Detection: YuNet (OpenCV). Gives a box, a confidence score and 5 landmarks.
- Embedding: SFace (OpenCV), a MobileFaceNet network that turns an aligned face into 128 numbers.
- Matching: cosine similarity against stored embeddings, compared with a threshold.
- Tracking and voting: each face gets an ID; a stranger is confirmed when at least 10 of the last 15 frames are "Unknown".
- Both models are pretrained. We did not train them.

## Project structure
    config.py        settings and paths
    face_engine.py   detection, embedding, similarity
    tracker.py       face tracking and voting
    enroll.py        register a person (15 embeddings)
    recognize.py     live recognition and score measurement tool
    models/          ONNX model files
    enrolled/        one .npy file per person (not committed)

## Setup (PowerShell)
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

Download the two ONNX files from https://github.com/opencv/opencv_zoo (folders face_detection_yunet and face_recognition_sface) into models/. Check the sizes: YuNet is about 230 KB and SFace about 37 MB. A much smaller file means the download is incomplete.

## Run the backend (PowerShell)

From the project root, after activating the virtual environment and installing the requirements:

```powershell
Copy-Item .env.example .env
$secret = [Convert]::ToBase64String([Security.Cryptography.RandomNumberGenerator]::GetBytes(32))
(Get-Content .env) -replace 'replace-with-a-random-secret-at-least-32-characters', $secret | Set-Content .env
python -m alembic -c backend/alembic.ini upgrade head
python -m backend.cli.create_admin admin
python -m uvicorn backend.main:app --reload
```

Enter the first administrator password only when prompted; there is no default password. Open http://127.0.0.1:8000/docs for the interactive API documentation.

Admin session lifetime defaults to 30 minutes and is configured with `ATTENDANCE_SESSION_MINUTES` (allowed range 5 to 480). The session cookie stays HttpOnly with SameSite=Lax.

Run the backend tests with:

```powershell
python -m pytest -q
```

## Usage
    python enroll.py       register a person
    python recognize.py    live recognition

## Measured results (laptop camera, small sample)
- Registered person: similarity 0.7249 to 0.7485 (7 samples)
- Unregistered people: 0.3804 to 0.5299 (5 samples, including a relative)
- The default threshold 0.363 accepted a relative of a registered person, so the threshold was raised based on these measurements. It must be recalibrated for every camera.

## Limitations
- A printed photo or a screen can fool the system (no liveness check).
- Lighting, angles and relatives affect accuracy.
- The simple tracker can swap IDs when two faces cross.
- Measurements were made on a small number of people.

## Privacy
- Enrollment only with the person's consent.
- Only numeric embeddings are stored, never photos.
- No images of strangers are saved.
- All data stays local and is not committed to git.

## Roadmap
See docs/PLAN.md (attendance system with check-in and check-out).

## Attendance integration candidate

See `docs/ATTENDANCE_INTEGRATION.md` for the kiosk confirmation contract, single-worker limitation and migration instructions. Run `python -m pytest -q` before upgrading a backed-up database to the latest Alembic revision. Real-camera calibration and liveness are not complete.
