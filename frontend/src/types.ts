export type RepCriterion = {
  name: string;
  measured: number;
  unit: string;
  score: number;
  weight: number;
  note: string;
};

export type RepEvent = {
  ordinal: number;
  completed: boolean;
  valid: boolean;
  scorable: boolean;
  score: number | null;
  reason: string | null;
  evidence_confidence: number;
  criteria: RepCriterion[];
};

export type PoseResult = {
  type: "pose_result";
  session_id: string;
  frame_id: number;
  state: "scanning" | "active" | "tracking_lost";
  phase: string;
  rep_count: number;
  partial_rep_count: number;
  exercise: { id: string; confidence: number | null; source: string };
  measurements: {
    angles_deg: Record<string, { value: number | null; unit: string; source: string | null; visibility: number }>;
    primary_signal: { name: string; value: number | null };
    velocity_per_second: number | null;
    trajectory: unknown;
    form_check: {
      name: string;
      mode: "straight_line" | "stable_angle";
      status: "correct" | "adjust" | "unavailable";
      value_deg: number | null;
      target_deg: number;
    } | null;
  };
  feedback: string[];
  rep_event: RepEvent | null;
};

