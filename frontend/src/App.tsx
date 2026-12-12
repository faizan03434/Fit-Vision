import { useCallback, useEffect, useRef, useState } from "react";
import { usePoseSession } from "./hooks";

const EXERCISES = {
  squat: { label: "Squat", angles: ["left_knee", "right_knee"], views: ["side", "three_quarter"], formLabel: null },
  bicep_curl: { label: "Bicep Curl", angles: ["left_elbow", "right_elbow"], views: ["side", "front", "three_quarter"], formLabel: "ELBOW POSITION" },
  pushup: { label: "Push-up", angles: ["left_elbow", "right_elbow"], views: ["side", "three_quarter"], formLabel: "BODY LINE" },
  bench_press: { label: "Bench Press", angles: ["left_elbow", "right_elbow"], views: ["side", "three_quarter"], formLabel: null },
  shoulder_press: { label: "Shoulder Press", angles: ["left_elbow", "right_elbow"], views: ["front", "three_quarter"], formLabel: "BODY LINE" },
  deadlift: { label: "Deadlift", angles: ["left_hip", "right_hip"], views: ["side", "three_quarter"], formLabel: null },
} as const;

type ExerciseId = keyof typeof EXERCISES;
type WorkoutSummary = {
  session_id: string;
  exercise_id: string;
  status: string;
  started_at: string | null;
  rep_count: number;
  partial_rep_count: number;
  average_score: number | null;
};

function prettyName(value: string) {
  return value.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function Waveform({ values, label }: { values: number[]; label: string }) {
  const width = 640;
  const height = 180;
  const min = 55;
  const max = 180;
  const points = values.map((value, index) => {
    const x = values.length < 2 ? width : (index / (values.length - 1)) * width;
    const y = height - ((Math.max(min, Math.min(max, value)) - min) / (max - min)) * height;
    return `${x},${y}`;
  }).join(" ");

  return (
    <svg className="waveform" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" role="img" aria-label={`Live ${label} waveform`}>
      <defs>
        <linearGradient id="signalFill" x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stopColor="#6ee7b7" stopOpacity="0.26" />
          <stop offset="100%" stopColor="#6ee7b7" stopOpacity="0" />
        </linearGradient>
      </defs>
      {[0.25, 0.5, 0.75].map((ratio) => <line key={ratio} x1="0" x2={width} y1={height * ratio} y2={height * ratio} className="chart-grid" />)}
      {values.length > 1 && <>
        <polygon points={`0,${height} ${points} ${width},${height}`} fill="url(#signalFill)" />
        <polyline points={points} className="chart-line" />
      </>}
    </svg>
  );
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [exerciseId, setExerciseId] = useState<ExerciseId>("squat");
  const [cameraView, setCameraView] = useState("side");
  const [workouts, setWorkouts] = useState<WorkoutSummary[]>([]);
  const [historyError, setHistoryError] = useState(false);
  const { status, error, latest, latestRep, signalHistory, scoreHistory, start, stop } = usePoseSession();
  const hasSession = status === "live" || status === "starting";
  const isRunning = status === "live";
  const isStarting = status === "starting";
  const profile = EXERCISES[exerciseId];
  const signalName = latest?.measurements.primary_signal.name ?? profile.angles[0];
  const primaryAngle = latest?.measurements.primary_signal.value ?? null;
  const formCheck = latest?.measurements.form_check;
  const jointsToShow = exerciseId === "bicep_curl"
    ? "one shoulder, elbow, wrist, and hip on the working arm"
    : exerciseId === "pushup" || exerciseId === "shoulder_press"
      ? "shoulders, elbows, wrists, hips, and ankles"
    : profile.angles[0].includes("knee")
      ? "hips, knees, and ankles"
      : profile.angles[0].includes("hip")
        ? "shoulders, hips, and knees"
        : "shoulders, elbows, and wrists";
  const calibrationHint = exerciseId === "bicep_curl"
    ? "Fully extend the working arm and hold still to calibrate."
    : "Hold a steady standing position to calibrate.";

  const loadHistory = useCallback(async () => {
    try {
      const response = await fetch(`${import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000"}/api/sessions?limit=8`);
      if (!response.ok) throw new Error("History unavailable");
      const payload = await response.json();
      setWorkouts(payload.sessions as WorkoutSummary[]);
      setHistoryError(false);
    } catch {
      setHistoryError(true);
    }
  }, []);

  useEffect(() => { void loadHistory(); }, [loadHistory]);

  const begin = () => {
    if (videoRef.current && canvasRef.current) void start(videoRef.current, canvasRef.current, cameraView, exerciseId);
  };

  return (
    <main className="shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="FitVision home">
          <span className="brand-mark">FV</span>
          <span>FITVISION <b>AI</b><small>MOVEMENT INTELLIGENCE</small></span>
        </a>
        <div className="topbar-right"><span className={`status-dot ${isRunning ? "on" : ""}`} />{status === "live" ? "LIVE ANALYSIS" : status === "starting" ? "CONNECTING" : "SESSION IDLE"}<span className="version-pill">PREVIEW</span></div>
      </header>

      <section className="intro" id="top">
        <div>
          <p className="eyebrow">REAL-TIME FORM COACH</p>
          <h1>Move with <span>purpose.</span></h1>
          <p className="intro-copy">Your movement, measured frame by frame. Choose an exercise and camera angle; feedback follows the joint motion your camera can see.</p>
        </div>
        <div className="privacy-chip"><span className="privacy-icon">◉</span><span><b>Camera stays on this device</b><small>Only pose landmarks are sent for analysis</small></span></div>
      </section>

      <section className="dashboard-grid">
        <article className="panel camera-panel">
          <div className="panel-heading">
            <div><p className="eyebrow">CAMERA FEED</p><h2>{profile.label} session</h2></div>
            <div className="camera-selectors">
              <label className="view-picker">EXERCISE
                <select value={exerciseId} onChange={(event) => { const next = event.target.value as ExerciseId; setExerciseId(next); setCameraView(EXERCISES[next].views[0]); }} disabled={hasSession}>
                  {Object.entries(EXERCISES).map(([id, item]) => <option key={id} value={id}>{item.label}</option>)}
                </select>
              </label>
              <label className="view-picker">CAMERA VIEW
                <select value={cameraView} onChange={(event) => setCameraView(event.target.value)} disabled={hasSession}>
                  {profile.views.map((view) => <option key={view} value={view}>{prettyName(view)}</option>)}
                </select>
              </label>
            </div>
          </div>
          <div className="camera-stage">
            <video ref={videoRef} autoPlay muted playsInline />
            <canvas ref={canvasRef} />
            {!hasSession && <div className="camera-placeholder"><div className="camera-icon">⌖</div><b>Camera preview is off</b><span>Start a session to activate your camera and pose tracking.</span></div>}
            {hasSession && <div className="camera-label"><span className={`status-dot ${isRunning ? "on" : ""}`} />{isStarting ? "Preparing camera" : latest?.phase ? prettyName(latest.phase) : "Finding pose"}</div>}
          <div className="camera-corner">{primaryAngle != null ? `${Math.round(primaryAngle)}°` : "—°"}<small>{prettyName(signalName)}</small></div>
          </div>
          <div className="camera-actions">
            <div className="camera-hint"><span>ⓘ</span> Keep your {jointsToShow} visible in a {prettyName(cameraView).toLowerCase()} view.</div>
            {isStarting ? <button className="primary-button" disabled><span className="spinner" />Preparing camera</button> : isRunning ? <button className="stop-button" onClick={() => { void stop().then(loadHistory); }}>End session <span>■</span></button> : <button className="primary-button" onClick={begin}>Start session <span>↗</span></button>}
          </div>
          {error && <div className="error-banner" role="alert">{error}</div>}
        </article>

        <div className="right-column">
          <article className="panel stats-panel">
            <div className="panel-heading compact"><div><p className="eyebrow">SESSION SNAPSHOT</p><h2>Live metrics</h2></div><span className="live-badge">● {status === "live" ? "STREAMING" : "READY"}</span></div>
            <div className="metric-grid">
              <div className="metric-card"><span className="metric-label">COMPLETED REPS</span><strong>{latest?.rep_count ?? 0}<small> reps</small></strong><span className="metric-foot">Full range cycles</span></div>
              <div className="metric-card"><span className="metric-label">PARTIAL REPS</span><strong>{latest?.partial_rep_count ?? 0}</strong><span className="metric-foot">Not included in total</span></div>
              <div className="metric-card wide"><span className="metric-label">{prettyName(signalName)} ANGLE</span><strong>{primaryAngle == null ? "—" : `${Math.round(primaryAngle)}°`}</strong><span className="metric-foot">Measured from visible side</span></div>
              {profile.formLabel && <div className="metric-card wide"><span className="metric-label">{profile.formLabel}</span><strong>{formCheck?.status === "correct" ? "CORRECT" : formCheck?.status === "adjust" ? "ADJUST" : "SHOW BODY"}{formCheck?.value_deg != null && <small> {formCheck.mode === "stable_angle" ? "Δ" : ""}{Math.round(formCheck.value_deg)}°</small>}</strong><span className="metric-foot">{exerciseId === "bicep_curl" ? "Keep the upper arm steady" : "Keep shoulder, hip and ankle visible in one line"}</span></div>}
            </div>
          </article>

          <article className="panel chart-panel">
            <div className="panel-heading compact"><div><p className="eyebrow">MOVEMENT TRACE</p><h2>{prettyName(signalName)} waveform</h2></div><span className="chart-unit">DEGREES</span></div>
            <div className="chart-wrap"><div className="axis-labels"><span>180°</span><span>115°</span><span>55°</span></div><Waveform values={signalHistory} label={prettyName(signalName).toLowerCase()} /></div>
            <div className="chart-footer"><span><i className="legend-line" />Measured {prettyName(signalName).toLowerCase()}</span><span>{signalHistory.length} samples</span></div>
          </article>

          <article className="panel trend-panel">
            <div className="panel-heading compact"><div><p className="eyebrow">QUALITY TREND</p><h2>Rep scores</h2></div><span className="chart-unit">/100</span></div>
            {scoreHistory.length === 0 ? <p className="quiet-message">Scorable reps will add a result here.</p> : <div className="score-bars" aria-label="Recent rep scores">
              {scoreHistory.map((score, index) => <div className="score-bar-cell" key={`${index}-${score}`}><span>{score}</span><i style={{ height: `${Math.max(score, 4)}%` }} /><small>{index + 1}</small></div>)}
            </div>}
          </article>

          <article className="panel feedback-panel">
            <div className="panel-heading compact"><div><p className="eyebrow">COACHING CUE</p><h2>Form feedback</h2></div><span className="cue-icon">✳</span></div>
            {latest?.feedback.length ? <ul className="feedback-list">{latest.feedback.map((message) => <li key={message}>{message}</li>)}</ul> : <p className="quiet-message">{status === "live" ? calibrationHint : "Your live coaching cues will appear here."}</p>}
          </article>
        </div>

        <article className="panel rep-panel">
          <div className="panel-heading compact"><div><p className="eyebrow">REP-BY-REP QUALITY</p><h2>Latest repetition</h2></div><span className="experimental-tag">EXPERIMENTAL</span></div>
            {!latestRep ? <div className="empty-rep"><span className="empty-score">—</span><span>Complete a visible {profile.label.toLowerCase()} rep to see its measured score.</span></div> : <>
            <div className="rep-summary"><div className={`score-ring ${latestRep.score != null && latestRep.score < 60 ? "low" : ""}`}><strong>{latestRep.score ?? "—"}</strong><small>/100</small></div><div><span className="rep-index">REP {String(latestRep.ordinal).padStart(2, "0")}</span><h3>{latestRep.scorable ? (latestRep.score != null && latestRep.score >= 80 ? "Strong movement" : "Movement recorded") : "Needs clearer view"}</h3><p>{latestRep.reason ?? `Evidence confidence ${Math.round(latestRep.evidence_confidence * 100)}%`}</p></div></div>
            <div className="criteria-list">{latestRep.criteria.map((criterion) => <div className="criterion" key={criterion.name}><span>{prettyName(criterion.name)}</span><div className="criterion-meter"><i style={{ width: `${criterion.score}%` }} /></div><b>{Math.round(criterion.score)}</b></div>)}</div>
          </>}
          <p className="score-note">Scores use the measured rep trace and visible criteria. Current thresholds are experimental and need review against real movement examples.</p>
        </article>
      </section>

      <section className="history-section panel">
        <div className="history-heading"><div><p className="eyebrow">WORKOUT HISTORY</p><h2>Recent sessions</h2></div><button onClick={() => void loadHistory()}>Refresh <span>↻</span></button></div>
        {historyError ? <p className="history-empty">History service unavailable. Check that the backend is running.</p> : workouts.length === 0 ? <p className="history-empty">Completed sessions will appear here.</p> : <div className="history-list">{workouts.map((workout) => <article className="history-row" key={workout.session_id}>
          <div className="history-exercise"><span className="history-glyph">↗</span><div><b>{EXERCISES[workout.exercise_id as ExerciseId]?.label ?? prettyName(workout.exercise_id)}</b><small>{workout.started_at ? new Date(workout.started_at).toLocaleString() : "Time unavailable"}</small></div></div>
          <span><b>{workout.rep_count}</b><small>REPS</small></span><span><b>{workout.partial_rep_count}</b><small>PARTIAL</small></span><span><b>{workout.average_score == null ? "—" : workout.average_score}</b><small>AVG SCORE</small></span><span className="history-state">{prettyName(workout.status)}</span>
        </article>)}</div>}
      </section>

      <footer className="footer"><span>FITVISION AI <i>·</i> MOVEMENT, MADE MEASURABLE</span><span>{status === "live" ? "SESSION ACTIVE" : "READY WHEN YOU ARE"}</span></footer>
    </main>
  );
}

