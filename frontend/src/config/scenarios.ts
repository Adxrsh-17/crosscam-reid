export interface ScenarioDef {
  id: string;
  code: string;
  title: string;
  category: "identity" | "robustness" | "scale" | "decision";
  description: string;
  expectedBehaviour: string;
  manualHint: string;
}

export const SCENARIOS: ScenarioDef[] = [
  {
    id: "known-identity",
    code: "A",
    title: "Known Identity",
    category: "identity",
    description: "Query a person who is already enrolled in the live gallery.",
    expectedBehaviour: "Classify as KNOWN with distance <= threshold and return the correct enrolled name as #1.",
    manualHint: "Enrol a subject with 1-5 images in Gallery Management, then test a different photo of the same person.",
  },
  {
    id: "unknown-identity",
    code: "B",
    title: "Unknown Identity",
    category: "identity",
    description: "Query a complete stranger who is NOT enrolled in the gallery.",
    expectedBehaviour: "Reject the query as NEW (distance > threshold). Do not force-match the closest person.",
    manualHint: "Upload a person not in your enrolled gallery and verify decision is NEW.",
  },
  {
    id: "visually-similar",
    code: "C",
    title: "Visually Similar Identities",
    category: "identity",
    description: "Two enrolled people wearing similar clothing colors or styles.",
    expectedBehaviour: "Distinguish correctly or avoid confidently assigning the wrong name.",
    manualHint: "Check top-1 vs top-2 distance margin closely; low separation signals lookalike risk.",
  },
  {
    id: "low-quality",
    code: "D",
    title: "Low-Quality Image",
    category: "robustness",
    description: "Blurred, low-resolution, or compressed pedestrian crop.",
    expectedBehaviour: "Test sensitivity to resolution drop; note distance shift vs clean crops.",
    manualHint: "Corrupted or non-image files must be rejected with a clear HTTP 400 JSON error.",
  },
  {
    id: "partial-occlusion",
    code: "E",
    title: "Partial Occlusion",
    category: "robustness",
    description: "Person partially blocked by a bag, pole, railing, or another pedestrian.",
    expectedBehaviour: "Check whether remaining visible features still retrieve the true identity.",
    manualHint: "Severe occlusion often pushes cosine distance above 0.4340 (false rejection).",
  },
  {
    id: "different-cameras",
    code: "F",
    title: "Different Camera Views",
    category: "robustness",
    description: "Same person captured from front vs rear or across different camera angles.",
    expectedBehaviour: "Maintain consistent identity embedding across viewpoint changes.",
    manualHint: "Standard Market-1501 evaluation always excludes same-camera matches to test this.",
  },
  {
    id: "lighting-variations",
    code: "G",
    title: "Lighting Variations",
    category: "robustness",
    description: "Bright sunlight, deep shadow, dim indoor, or night-time frames.",
    expectedBehaviour: "Measure how illumination shifts affect cosine distance and rejection rate.",
    manualHint: "Model was trained on daytime Market-1501 crops; night imagery is untested out-of-distribution.",
  },
  {
    id: "multiple-frames",
    code: "H",
    title: "Multiple Frames (Multi-Shot)",
    category: "decision",
    description: "Enrol multiple distinct views of the same target (1 to 5 images).",
    expectedBehaviour: "More views reduce known rejections (validated: 43.42% at k=1 -> 33.76% at k=5).",
    manualHint: "See Gallery Management for the measured k=1/2/3/5 validation experiment.",
  },
  {
    id: "increasing-gallery",
    code: "I",
    title: "Increasing Gallery Size",
    category: "scale",
    description: "Compare open-set false accepts as the gallery grows (25 -> 100 -> 600 targets).",
    expectedBehaviour: "At a fixed threshold, stranger acceptance rises with gallery size (measured: 0.39% -> 1.93% -> 8.46%).",
    manualHint: "Review the Scaling curve on Overview or Evaluation Metrics for exact 5-partition test data.",
  },
  {
    id: "ambiguous-match",
    code: "J",
    title: "Ambiguous Match (Low Margin)",
    category: "decision",
    description: "Query where the top-1 and top-2 enrolled candidates have very similar distances.",
    expectedBehaviour: "Flag small (d2 - d1) gaps as ambiguous for operator review.",
    manualHint: "Stage 1 margin experiment (E4) reduced wrong names from 2.06% to 0.77% at margin=0.08.",
  },
];
