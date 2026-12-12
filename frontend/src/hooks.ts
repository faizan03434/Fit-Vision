import { useCallback, useEffect, useRef, useState } from "react";
import { DrawingUtils, FilesetResolver, PoseLandmarker } from "@mediapipe/tasks-vision";
import type { PoseResult } from "./types";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000";
const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm";
const DEFAULT_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task";
const MODEL_URL = import.meta.env.VITE_POSE_MODEL_URL ?? DEFAULT_MODEL_URL;

type StreamStatus = "idle" | "starting" | "live" | "error";

export function usePoseSession() {
  const [status, setStatus] = useState<StreamStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [latest, setLatest] = useState<PoseResult | null>(null);
  const [signalHistory, setSignalHistory] = useState<number[]>([]);
  const [scoreHistory, setScoreHistory] = useState<number[]>([]);
  const [latestRep, setLatestRep] = useState<PoseResult["rep_event"]>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const cleanupRef = useRef<(() => Promise<void>) | null>(null);
  const startedRef = useRef(false);

  const stop = useCallback(async () => {
    await cleanupRef.current?.();
    cleanupRef.current = null;
    setSessionId(null);
    setStatus("idle");
    setError(null);
  }, []);

  const start = useCallback(async (video: HTMLVideoElement, canvas: HTMLCanvasElement, cameraView: string, exerciseId: string) => {
    if (startedRef.current) return;
    startedRef.current = true;
    setStatus("starting");
    setError(null);
    setLatest(null);
    setSignalHistory([]);
    setScoreHistory([]);
    setLatestRep(null);

    let stream: MediaStream | null = null;
    let landmarker: PoseLandmarker | null = null;
    let socket: WebSocket | null = null;
    let animationId = 0;
    let createdSession: string | null = null;
    let stopped = false;

    const cleanup = async () => {
      stopped = true;
      cancelAnimationFrame(animationId);
      socket?.close();
      landmarker?.close();
      stream?.getTracks().forEach((track) => track.stop());
      if (video.srcObject) video.srcObject = null;
      if (createdSession) {
        const id = createdSession;
        createdSession = null;
        await fetch(`${API_BASE}/api/sessions/${id}/finish`, { method: "POST", keepalive: true }).catch(() => undefined);
      }
      startedRef.current = false;
    };
    cleanupRef.current = cleanup;

    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      });
      video.srcObject = stream;
      await video.play();

      const vision = await FilesetResolver.forVisionTasks(WASM_URL);
      const options = {
        runningMode: "VIDEO",
        numPoses: 1,
        minPoseDetectionConfidence: 0.55,
        minPosePresenceConfidence: 0.55,
        minTrackingConfidence: 0.55,
        outputSegmentationMasks: false,
      } as const;
      try {
        landmarker = await PoseLandmarker.createFromOptions(vision, {
          ...options,
          baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
        });
      } catch {
        landmarker = await PoseLandmarker.createFromOptions(vision, {
          ...options,
          baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
        });
      }

      const created = await fetch(`${API_BASE}/api/sessions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ exercise_id: exerciseId }),
      });
      if (!created.ok) throw new Error(`Could not create a session (HTTP ${created.status}).`);
      createdSession = (await created.json()).session_id as string;
      setSessionId(createdSession);

      const wsBase = API_BASE.replace(/^http/, "ws");
      socket = new WebSocket(`${wsBase}/api/ws/pose/${createdSession}`);
      await new Promise<void>((resolve, reject) => {
        const timeout = window.setTimeout(() => reject(new Error("Analysis connection timed out.")), 10000);
        socket!.addEventListener("open", () => { window.clearTimeout(timeout); resolve(); }, { once: true });
        socket!.addEventListener("error", () => { window.clearTimeout(timeout); reject(new Error("Could not connect to the analysis service.")); }, { once: true });
      });

      socket.addEventListener("message", (message) => {
        const payload = JSON.parse(String(message.data)) as PoseResult | { type: "error"; message?: string };
        if (payload.type === "error") {
          setError(payload.message ?? "The analysis service rejected a frame.");
          return;
        }
        setLatest(payload);
        const sample = payload.measurements.primary_signal.value;
        if (sample !== null) setSignalHistory((items) => [...items.slice(-119), sample]);
        if (payload.rep_event) setLatestRep(payload.rep_event);
        if (payload.rep_event?.scorable && payload.rep_event.score !== null) {
          setScoreHistory((items) => [...items.slice(-11), payload.rep_event!.score!]);
        }
        if (payload.state === "active" || payload.state === "scanning") setStatus("live");
      });
      socket.addEventListener("close", () => {
        if (!stopped) {
          setStatus("error");
          setError("The analysis connection closed. Stop the session and reconnect.");
        }
      });

      const context = canvas.getContext("2d");
      if (!context) throw new Error("This browser could not initialize the camera overlay.");
      const drawing = new DrawingUtils(context);
      let lastVideoTime = -1;
      let nextTransmitAt = 0;
      let frameId = 0;

      const loop = (now: number) => {
        if (stopped) return;
        animationId = requestAnimationFrame(loop);
        if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || video.currentTime === lastVideoTime) return;
        lastVideoTime = video.currentTime;
        const result = landmarker!.detectForVideo(video, now);
        const width = video.videoWidth || 1280;
        const height = video.videoHeight || 720;
        if (canvas.width !== width || canvas.height !== height) {
          canvas.width = width;
          canvas.height = height;
        }
        context.clearRect(0, 0, width, height);

        const pose = result.landmarks[0];
        if (pose) {
          drawing.drawConnectors(pose, PoseLandmarker.POSE_CONNECTIONS, { color: "#7ef0c1", lineWidth: 3 });
          drawing.drawLandmarks(pose, { color: "#f3f6ee", fillColor: "#f0a35a", lineWidth: 1, radius: 3 });
        }

        if (now >= nextTransmitAt && socket?.readyState === WebSocket.OPEN) {
          nextTransmitAt = now + 66;
          const world = result.worldLandmarks[0];
          const imageLandmarks = pose
            ? pose.map((point) => {
                const visibility = point.visibility ?? 0;
                if (point.x < 0 || point.x > 1 || point.y < 0 || point.y > 1) return null;
                return { x: point.x, y: point.y, z: point.z, visibility };
              })
            : Array.from({ length: 33 }, () => null);
          const worldLandmarks = world
            ? world.map((point) => ({ x: point.x, y: point.y, z: point.z, visibility: point.visibility ?? 0 }))
            : null;
          socket.send(JSON.stringify({
            type: "pose_frame",
            version: 1,
            session_id: createdSession,
            frame_id: frameId++,
            captured_at_ms: Date.now(),
            camera_view: cameraView,
            image: { width, height, mirrored: true },
            landmarks: imageLandmarks,
            world_landmarks: worldLandmarks,
          }));
        }
      };
      animationId = requestAnimationFrame(loop);
      setStatus("live");
    } catch (cause) {
      await cleanup();
      setSessionId(null);
      setStatus("error");
      setError(cause instanceof Error ? cause.message : "Unable to start camera analysis.");
    }
  }, []);

  useEffect(() => () => {
    void cleanupRef.current?.();
  }, []);

  return { status, error, latest, latestRep, signalHistory, scoreHistory, sessionId, start, stop };
}

