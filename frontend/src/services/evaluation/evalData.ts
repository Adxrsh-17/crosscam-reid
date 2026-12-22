import valCalRaw from "../../data/val_calibration.json";
import finalTestRaw from "../../data/final_test_results.json";
import modelConfigRaw from "../../data/model_config.json";

export interface ErrorCase {
  index: number;
  type: "accepted_stranger" | "rejected_known" | "wrong_name";
  query: string;
  queryCam: string;
  pred: string;
  predCam: string;
  predDist: number;
  trueFile: string | null;
  trueCam: string | null;
  trueDist: number | null;
  threshold: number;
  gallerySize: number;
  note: string;
}

function parseCam(filename: string): string {
  const m = filename.match(/_c(\d)s/);
  return m ? `c${m[1]}` : "unknown";
}

export const MODEL_CONFIG = modelConfigRaw;
export const VAL_CALIBRATION = valCalRaw;
export const FINAL_TEST = finalTestRaw;

export const RANK_MAP_COMPARISON = [
  {
    split: "Validation",
    model: "Baseline",
    rank1: Number((valCalRaw.baseline.closed_set_val.rank1 * 100).toFixed(2)),
    mAP: Number((valCalRaw.baseline.closed_set_val.mAP * 100).toFixed(2)),
  },
  {
    split: "Validation",
    model: "Trained OSNet",
    rank1: Number((valCalRaw.trained.closed_set_val.rank1 * 100).toFixed(2)),
    mAP: Number((valCalRaw.trained.closed_set_val.mAP * 100).toFixed(2)),
  },
  {
    split: "Official Test",
    model: "Baseline",
    rank1: Number((finalTestRaw.models.baseline.closed_set_test.rank1 * 100).toFixed(2)),
    mAP: Number((finalTestRaw.models.baseline.closed_set_test.mAP * 100).toFixed(2)),
  },
  {
    split: "Official Test",
    model: "Trained OSNet",
    rank1: Number((finalTestRaw.models.trained_onnx.closed_set_test.rank1 * 100).toFixed(2)),
    mAP: Number((finalTestRaw.models.trained_onnx.closed_set_test.mAP * 100).toFixed(2)),
  },
];

export const TPIR_FPIR_VAL = (["1%", "5%", "10%"] as const).map((k) => {
  const b = valCalRaw.baseline.open_set_val_20_partitions[k];
  const t = valCalRaw.trained.open_set_val_20_partitions[k];
  return {
    operatingPoint: k,
    fpirTrained: Number((t.strangers_accepted * 100).toFixed(2)),
    setTpirTrained: Number(((1 - t.known_rejected) * 100).toFixed(2)),
    indTpirTrained: Number(((1 - t.known_rejected - t.wrong_name) * 100).toFixed(2)),
    setTpirBase: Number(((1 - b.known_rejected) * 100).toFixed(2)),
    thresholdTrained: t.threshold,
    knownRejectedTrained: Number((t.known_rejected * 100).toFixed(2)),
    wrongNameTrained: Number((t.wrong_name * 100).toFixed(2)),
  };
});

export const GALLERY_SCALING_TEST = (["25", "100", "600"] as const).map((n) => {
  const b = finalTestRaw.models.baseline.open_set_by_targets[n].summary;
  const t = finalTestRaw.models.trained_onnx.open_set_by_targets[n].summary;
  return {
    targets: `${n} IDs`,
    count: Number(n),
    trainedFAR: Number((t.strangers_accepted.mean * 100).toFixed(2)),
    trainedFARStd: Number((t.strangers_accepted.std * 100).toFixed(2)),
    trainedFRR: Number((t.known_rejected.mean * 100).toFixed(2)),
    trainedWrongName: Number((t.wrong_name.mean * 100).toFixed(2)),
    baselineFAR: Number((b.strangers_accepted.mean * 100).toFixed(2)),
    baselineFRR: Number((b.known_rejected.mean * 100).toFixed(2)),
  };
});

// Measured Stage 1 validation experiment results (training/logs/exp_stage1_results.json)
export const MULTISHOT_VALIDATION = [
  { shots: "1 image", k: 1, knownRejected: 43.42, wrongName: 2.44, threshold: 0.4792 },
  { shots: "2 images", k: 2, knownRejected: 42.71, wrongName: 2.14, threshold: 0.4503 },
  { shots: "3 images (current)", k: 3, knownRejected: 40.55, wrongName: 2.06, threshold: 0.4341 },
  { shots: "5 images", k: 5, knownRejected: 33.76, wrongName: 1.83, threshold: 0.4238 },
];

export const STAGE1_COMPARISON = [
  { name: "E0 min (k=3)", knownRejected: 40.55, wrongName: 2.06, mAP: 85.49, note: "Current serving rule" },
  { name: "E1 flip avg", knownRejected: 38.97, wrongName: 2.02, mAP: 85.92, note: "2x CPU cost; <3pp gain" },
  { name: "E2 mean top-2", knownRejected: 37.79, wrongName: 2.15, mAP: 85.49, note: "-2.76pp (<3pp bar)" },
  { name: "E2 prototype", knownRejected: 32.34, wrongName: 2.30, mAP: 85.49, note: "-8.21pp (candidate)" },
  { name: "E4 margin 0.05", knownRejected: 33.49, wrongName: 1.10, mAP: 85.49, note: "-7.06pp & -0.96pp WN" },
  { name: "E4 margin 0.08", knownRejected: 31.68, wrongName: 0.77, mAP: 85.49, note: "-8.87pp & -1.29pp WN" },
];

const ERROR_NOTES: Record<number, string> = {
  1: "Stranger accepted well below 0.4340 threshold; likely similar clothing color/silhouette across cam 1 & cam 2.",
  2: "Cross-camera stranger match (cam 5 -> cam 4) at distance 0.2521; images stored locally in _private/failures/ only.",
  3: "Severe cross-camera shift (cam 5 -> cam 1): true match distance 1.1259 exceeded threshold by a wide margin.",
  4: "Known query rejected (cam 5 -> cam 4): true distance 1.0416 (likely viewpoint/occlusion/lighting mismatch).",
  5: "Wrong enrolled identity accepted (0.2541) while true target was barely under threshold (0.4321).",
};

export const OFFICIAL_ERROR_CASES: ErrorCase[] =
  finalTestRaw.models.trained_onnx.five_failures.map((f) => ({
    index: f.index,
    type: f.type as ErrorCase["type"],
    query: f.query,
    queryCam: parseCam(f.query),
    pred: f.pred,
    predCam: parseCam(f.pred),
    predDist: f.pred_dist,
    trueFile: f.true,
    trueCam: f.true ? parseCam(f.true) : null,
    trueDist: f.true_dist,
    threshold: finalTestRaw.models.trained_onnx.frozen_threshold,
    gallerySize: 600,
    note: ERROR_NOTES[f.index] ?? "Inspect local image in _private/failures/.",
  }));
