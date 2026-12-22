export const SYSTEM_BENCHMARKS = {
  computer: "Windows 11 | AMD Ryzen 7 7435HS (8C/16T) | 23.7 GB RAM | RTX 4060 Laptop GPU (8 GB VRAM, training only)",
  dockerCpuEmbedMs: 30.36,
  dockerCpuIps: 1000 / 30.36,
  gpuEmbedMs: 3.94,
  gpuIps: 1000 / 3.94,
  search1kMs: 0.4981,
  search10kMs: 1.377,
  modelImageMB: 557,
  gatewayImageMB: 73.6,
  modelRamMiB: 92.1,
  gatewayRamMiB: 15.29,
  onnxSizeMB: 8.34,
  onnxMinCosineParity: 1.0,
  trainingTimeMin: 46.55,
  trainingPeakVramMiB: 2639,
} as const;

export const METRIC_TOOLTIPS: Record<string, string> = {
  rank1: "Percentage of queries where the closest cross-camera gallery image belongs to the true identity.",
  map: "Mean Average Precision across all true cross-camera gallery matches (Market-1501 averages ~14.8 true matches per query).",
  tpir: "True Positive Identification Rate (Set TTR = 100% - known rejected). Individual TTR also requires the right identity.",
  fpir: "False Positive Identification Rate (strangers accepted as 'known' despite not being in the gallery).",
  knownRejected: "Fraction of enrolled (known) person queries answered 'new' because distance exceeded threshold.",
  strangersAccepted: "Fraction of unseen (stranger) queries wrongly accepted as an enrolled identity.",
  wrongName: "Fraction of enrolled queries accepted as 'known' but assigned the WRONG enrolled identity.",
  latency: "Measured CPU ONNX Runtime embedding latency inside the Docker container (excludes network upload).",
};
