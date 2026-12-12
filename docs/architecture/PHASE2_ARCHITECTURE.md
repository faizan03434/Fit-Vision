# FitVision AI — Phase 2 Architecture

**Status:** implemented MVP architecture with remaining validation gates listed in Section 10  
**Scope:** architecture, module boundaries, shared interfaces, and current release limitations.

## 1. Design decisions

1. **One new application repository.** FitVision AI will have its own source tree and Git history. The three cloned repositories remain reference checkouts; their `.git` directories are not copied into the eventual application repository.
2. **Camera and pose capture run in the browser.** React requests webcam access and MediaPipe Pose Landmarker produces pose landmarks. The browser sends landmark frames to FastAPI, not camera video. This keeps video local and limits network traffic.
3. **The backend owns exercise intelligence.** FastAPI validates frames, smooths landmarks, estimates exercise and phase, counts reps, evaluates form, and emits measurements and feedback. The browser renders those results and charts; it does not independently score form.
4. **Every reported score comes from observed rep data.** A completed, sufficiently visible rep gets a 0–100 score from exercise-specific criteria evaluated over its movement trace. Each score includes component results and evidence confidence. If required joints are not visible, the system reports the rep status with `score: null` and the reason instead of manufacturing a score.
5. **Equipment tracking is a separate capability.** Body landmarks can show wrist/shoulder paths, but cannot establish where a barbell is. Barbell path scoring stays unavailable until an object detector or another explicit bar-position source is implemented and validated.
6. **Start with deterministic, inspectable rules.** Use angle signals, movement phases, thresholds calibrated from the user’s standing/setup pose, and explicit form criteria. Do not ship a learned classifier until its dataset, labels, and held-out evaluation are reviewed.

## 2. Proposed repository layout

```text
fitvision-ai/
  backend/
    app/
      api/                 # FastAPI REST and WebSocket routes / wire models
      vision/              # Landmark validation, angles, smoothing, view checks
      recognition/         # Reserved for future automatic exercise recognition
      exercises/           # Exercise profiles, rep state machines, form criteria
      sessions/            # Session orchestration and persistence interfaces
      persistence/         # SQLAlchemy session/rep repository (SQLite and PostgreSQL dialect)
      config.py
      main.py
    tests/
      unit/
      integration/
      fixtures/
    pyproject.toml
  frontend/
    src/
      camera/              # Webcam lifecycle and MediaPipe pose adapter
      stream/              # Versioned WebSocket client and reconnect handling
      components/           # Camera, skeleton, metrics, feedback
      charts/               # Angle, velocity, trajectory, and score trends
      session/              # Session UI state and API models
    package.json
  docs/
    architecture/           # contracts, exercise criteria, test protocol
  third_party/
    notices/                # only for code actually adapted or copied
  .gitignore
  README.md
  LICENSE                  # FitVision license decision still required
```

Keep pose capture and UI state in the frontend, exercise logic in backend profiles, and database access behind a session repository interface. A webcam, database, or detector should be replaceable without changing the rep state machines.

## 3. Processing flow

```text
Browser webcam
  -> MediaPipe pose + optional world landmarks
  -> versioned pose_frame WebSocket message
  -> input validation and visibility checks
  -> landmark smoothing and view estimate
  -> joint angles + movement signals
  -> user-selected exercise profile and phase state machine
  -> rep trace accumulator
  -> exercise-specific rep validation and 0–100 scoring
  -> feedback + live measurements + rep event
  -> React camera overlay, waveform, metrics, and history
  -> SQLite session/rep persistence (PostgreSQL URL supported, live integration pending)
```

The initial MVP has one active camera stream per session. Processing drops stale frames rather than building a queue: responsiveness matters more than processing an old frame. Each response carries its input `frame_id` so the UI can discard late results.

## 4. Shared wire contracts

Use JSON over WebSocket first. All messages have a `type` and integer `version`; reject unsupported versions with a clear protocol error. Timestamps are Unix milliseconds from the browser and frame IDs increase within a session.

### Client frame

```json
{
  "type": "pose_frame",
  "version": 1,
  "session_id": "local-session-1",
  "frame_id": 42,
  "captured_at_ms": 1797062400123,
  "camera_view": "side",
  "image": { "width": 1280, "height": 720, "mirrored": true },
  "landmarks": [
    { "x": 0.51, "y": 0.28, "z": -0.03, "visibility": 0.98 }
  ],
  "world_landmarks": [
    { "x": 0.02, "y": -0.41, "z": 0.08, "visibility": 0.98 }
  ]
}
```

Contract rules:

- `landmarks` has exactly 33 entries in MediaPipe Pose Landmarker index order; `x` and `y` are normalized image coordinates, `z` is the model’s relative depth, and visibility is in `[0,1]`.
- The implementation maintains one canonical index-to-joint-name table and tests it against MediaPipe’s documented landmark order. Do not use ad hoc index maps in exercise modules.
- `world_landmarks` is optional at the protocol boundary. A criterion that needs 3D world coordinates must declare that requirement; otherwise use image-space geometry and label it accordingly.
- `camera_view` is `auto`, `front`, `side`, or `three_quarter`. An explicit user setting is retained; `auto` allows the backend to estimate a view.
- Reject malformed, non-finite, out-of-range image coordinates, stale timestamps, and frames with too few usable joints. A missing or low-visibility landmark is represented as unavailable, not as `(0,0,0)`.

### Server frame result

```json
{
  "type": "pose_result",
  "version": 1,
  "session_id": "local-session-1",
  "frame_id": 42,
  "state": "active",
  "exercise": { "id": "squat", "confidence": 0.91, "source": "rules" },
  "phase": "eccentric",
  "rep_count": 3,
  "partial_rep_count": 1,
  "measurements": {
    "angles_deg": { "left_knee": 103.2, "right_knee": 99.8 },
    "primary_signal": { "name": "knee_flexion", "value": 99.8 },
    "velocity_per_second": -22.4,
    "trajectory": null
  },
  "feedback": [
    { "code": "increase_depth", "message": "Use a fuller squat range.", "joints": ["hip", "knee"] }
  ],
  "rep_event": null
}
```

`rep_event` is populated only on a rep completion or rejection. A completed score contains `score`, `scorable`, `valid`, `criteria`, and `evidence_confidence`; the criteria entries state their measured value, target/range, weight, and contribution. The UI can show both a score and why it changed.

### Session and REST contracts

- `POST /api/sessions` creates a session with the requested exercise mode and returns `session_id` plus the WebSocket URL.
- `GET /api/exercises` returns supported exercise IDs, required camera view, required landmarks, and criteria capabilities.
- `POST /api/sessions/{session_id}/finish` closes a session and returns totals and score summaries.
- `GET /api/sessions` and `GET /api/sessions/{session_id}` read persisted workout history.
- `GET /api/health` reports backend readiness and enabled capabilities.

The backend stores no raw video in this design. Session persistence records summary data and rep events; sampled measurements can be stored only where needed for the performance charts and user history.

## 5. Backend interfaces

Keep these contracts independent of FastAPI and MediaPipe-specific classes:

- `PoseFrame`: session/frame IDs, timestamp, image landmarks, optional world landmarks, view and image metadata.
- `LandmarkSet`: named joints with coordinates, visibility, and source coordinate space.
- `AngleSnapshot`: named joint angles in degrees plus per-angle validity/evidence.
- `ExerciseProfile`: exercise ID, required joints/view, primary signal, phase direction, calibration policy, rep thresholds, scoring criteria, and feedback rules.
- `RepTrace`: timestamped angle/signal/position samples from setup through completion, with visibility and any stable form violations.
- `RepResult`: count outcome, valid/partial reason, optional 0–100 score, criteria breakdown, tempo, and confidence.
- `SessionRepository`: create, append rep event, finish, and query session. Implement an in-memory adapter for isolated tests and PostgreSQL adapter for persistent runs.

Pipeline components should be stateless where possible. Stateful components (smoother, recognizer, rep counter, trace accumulator) are scoped to a single session and reset when a session or exercise changes.

## 6. Exercise profile and scoring policy

Every exercise declares what the camera can measure, which joints must be visible, calibration needs, and which checks are disabled for a given view. The first supported profiles should be introduced and validated one at a time:

| Exercise | Primary motion signal | Measurable rep criteria to implement |
|---|---|---|
| Squat | Knee flexion plus hip/knee positions | Depth/range, left-right knee angle difference, knee tracking where view permits, torso inclination/stability, eccentric/concentric timing |
| Bicep curl | Elbow flexion | Elbow range, upper-arm drift, torso/shoulder swing, left-right difference, tempo |
| Push-up | Elbow flexion plus shoulder-hip-ankle alignment | Depth/range, body-line deviation, elbow symmetry, phase timing |
| Shoulder press | Elbow extension and shoulder position | Start-to-lockout range, left-right symmetry, torso lean, tempo |
| Deadlift | Hip hinge plus knee/hip angles | Hinge/range, torso posture, knee/hip coordination, lockout, tempo; bar path only with actual object tracking |
| Bench press | Elbow flexion plus shoulder/wrist relationship | Range, elbow symmetry/flare when view permits, tempo; bar path only with actual object tracking and bench setup confirmed |

The current MVP implements shoulder-hip-ankle alignment for push-ups and shoulder presses, with a live correct/adjust cue and an alignment score. Bicep curls use side-view support, calibrated upper-arm angle stability feedback, a minimum extended-arm rest angle, a deep-curl limit, and a tight return tolerance. Alignment evidence must be visible for at least 70% of the rep; otherwise the rep is completed but left unscored. The angle targets are experimental defaults, not validated coaching standards.

Scoring rules:

1. A rep is a time series from its calibrated setup position, through its movement extreme, and back to the completion zone. Do not score from the final frame alone.
2. Each criterion maps its measured value to a bounded subscore using that exercise’s explicit target range. Targets must be documented and validated against representative movements, not selected to make synthetic demos look good.
3. The profile combines available criteria with documented weights. Missing required evidence makes the rep unscorable; optional unavailable criteria are omitted and the result reports which checks ran.
4. `valid` (rep completion) and `score` (quality) are separate. A full rep may have a low score; an incomplete rep is recorded as partial and does not increment completed reps.
5. Report confidence/evidence coverage separately from quality. Do not present a high confidence number as a quality score.
6. Smoothness and waveform shape are measurements, not correctness labels. Form judgments come from the exercise-specific criteria above.

Bench press and deadlift object path are capability-gated. If the detector is absent or the object is occluded, return `trajectory: null` and explain that equipment tracking is unavailable.

## 7. Frontend responsibilities

- Request camera permission only after the user starts a session; stop all tracks when the session ends.
- Run pose detection in the browser and draw the skeleton locally over the camera image.
- Send only the latest usable pose frame; cap frame rate based on observed processing latency.
- Reconnect with the same session only when the backend confirms session state; otherwise clearly offer to restart.
- Render live joint-angle/primary-signal waveform, velocity, phase, rep count, current feedback, and rep score history from backend measurements/events.
- Keep chart buffers bounded in memory. Fetch persisted summaries for history rather than retaining all session frames in the browser.
- Mark unavailable checks and camera-view limits in the UI rather than drawing inferred bar paths or false form certainty.

## 8. Database outline

The current implementation uses SQLAlchemy with SQLite for local runs and supports PostgreSQL through `DATABASE_URL`. Production acceptance still needs a live PostgreSQL integration test. Initial tables:

- `workout_sessions`: ID, user ID if authentication is introduced, start/end timestamps, exercise mode, totals, status.
- `rep_events`: session ID, exercise ID, rep ordinal, start/end timestamps, completed/partial/invalid status, score, evidence confidence, criteria JSON, feedback codes.
- `measurement_samples` (optional): session ID, timestamp/frame sequence, selected angles, primary signal, velocity, and visibility summary for replayable charts. Apply a retention policy before storing dense samples.

Do not persist camera frames or video by default. Use migrations and repository interfaces so tests can run without a database.

## 9. Source reuse and attribution plan

- **Gym Bro (MIT):** possible starting references for MediaPipe landmark adaptation and rep-state logic, after M3 failures are understood. Rewrite M4 scoring rather than carry over its fixed live feature values. Audit the included CSV and serialized model before any use.
- **exercise-form-correction (MIT):** possible references for WebSocket orchestration, landmark validation/smoothing, and exercise form checks. Adapt only modules that pass focused tests and fit the new contracts.
- **FormCheck:** do not copy or adapt code until the repository owner clarifies the missing license. If cleared, review its per-rep buffering and factor implementation; do not describe proxy-joint paths as barbell detection.
- For every adapted file, retain required copyright/license notices and add a row in `third_party/notices/README.md` with source URL, license, files adapted, and changes. Keep FitVision’s own project license decision separate from dependency licenses.
- MediaPipe task models, model weights, sample videos, and data have their own provenance/license requirements; check each asset separately before redistribution.

## 10. Build and validation gates

Current gate results:

1. **Contract gate — passed:** versioned schemas, explicit missing landmarks, index map, malformed frame handling, and unit coverage.
2. **Geometry gate — passed:** known angle fixtures, visibility handling, aspect correction, world coordinates, and observed trajectory positions.
3. **Rep gate — synthetic pass:** calibration, phases, timeouts, tracking loss, and cycle traces are covered across the six configured profiles.
4. **Scoring gate — synthetic pass:** measured ROM, bilateral symmetry, spatial paths of visible body joints, tempo, score bounds, and missing-path behavior are covered. Criteria ranges remain experimental.
5. **Stream gate — partial pass:** API/WebSocket rep replay, ordering, stale frames, unsupported views, and session persistence are tested; long-running browser reconnect behavior is not verified.
6. **Camera gate — pending:** the desktop browser service declined access to the local app origin, so no webcam permission prompt, MediaPipe initialization, overlay alignment, or sustained capture was verified.
7. **Exercise gate — pending:** no recorded correct/flawed human movement set has been reviewed. Scores must not be presented as experimentally accurate coaching yet.
8. **End-to-end gate — partial:** API session/rep/history and frontend build/HTTP delivery passed. A real browser camera session and a live PostgreSQL integration remain unverified.

Do not mark an exercise or capability complete until its gates have passed. Synthetic tests establish logic behavior only; they do not establish real-world exercise accuracy.

## 11. Remaining release decisions

- FitVision AI project license and whether the new repository will be public.
- Whether users need accounts and cross-device workout history in the first release.
- Whether camera frames stay entirely in-browser (recommended) and which browser/device support is required.
- Which camera view is required for the first exercise; score criteria must match the chosen view.
- Whether bench press/deadlift bar detection is a release requirement or a later capability.
- Provenance and license status of Gym Bro’s CSV/model files and FormCheck’s code/model asset.

The MVP currently scores body-joint movement paths; it does not track barbells or other equipment. FormCheck remains excluded until its license is clarified. The project license, authentication scope, supported camera/browser matrix, and recorded human movement evaluation still need decisions before a public, production release.
