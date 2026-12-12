# FitVision AI

Real-time exercise monitoring built around browser-side pose capture and a FastAPI movement-analysis service.

## Current implementation

The current MVP contains a versioned pose-frame contract, landmark validation and smoothing, camera-aware joint-angle calculation, profile-driven rep phases, and trace scores that use measured range, the observed path of exercise-specific body joints, and tempo. Left-right symmetry is scored when both sides are visible. Push-ups and shoulder presses check shoulder-hip-ankle alignment; bicep curls show upper-arm/elbow stability feedback and require a calibrated extended start, a deep curl, and a near-full return. Bicep curls support a side view for single-arm tracking. It includes a FastAPI WebSocket, a React browser-camera dashboard, and SQLite-backed session and rep history. All six profiles and form thresholds are experimental and have only been exercised with synthetic traces so far. PostgreSQL is configurable but has not been integration-tested. Exercise auto-recognition, actual barbell detection, and human-movement validation are not implemented yet.

## Run the current tests

From `fitvision-ai/backend`, with Python 3.11 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[test]"
python -m unittest discover -s tests -v
```

The geometry and analysis tests use synthetic landmark fixtures. They verify deterministic behavior, not real-world exercise accuracy. MediaPipe and a webcam are not required by these tests.

## Run the services

Backend, from `fitvision-ai/backend`:

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Frontend, in a second terminal from `fitvision-ai/frontend`:

```powershell
npm ci
npm run dev
```

Open the Vite URL printed in the terminal. The browser asks for camera access after **Start session**. A compatible browser, network access for MediaPipe WASM/model assets, and a working camera are required for live capture. Exercise profiles use explicit camera views and joint-angle ranges, but have not been validated against real workout footage.

## Runtime stack

- Frontend: React + TypeScript + MediaPipe Pose Landmarker in the browser.
- Backend: FastAPI + Pydantic; only pose landmarks are sent to the backend.
- Persistence: SQLAlchemy repository; SQLite for local runs, PostgreSQL through `DATABASE_URL`.

The browser loads the MediaPipe WASM runtime and pose task asset from their configured remote URLs; neither is committed to this repository.

Local sessions and rep summaries persist in `backend/fitvision.db` by default. For PostgreSQL, set `DATABASE_URL` to a `postgresql+psycopg://...` URL before starting the backend; this configuration has not yet been tested against a live PostgreSQL server. The current schema is created on startup; migrations and user accounts are not implemented.

See [`docs/architecture/PHASE2_ARCHITECTURE.md`](docs/architecture/PHASE2_ARCHITECTURE.md) for contracts, decisions, reuse constraints, and validation gates.

## Third-party code and licenses

No source code from the three reference repositories has been copied into this initial slice. Any later adaptation must retain its license and attribution in [`third_party/notices/README.md`](third_party/notices/README.md). FormCheck has no license file in the inspected clone, so its code is not cleared for reuse.

