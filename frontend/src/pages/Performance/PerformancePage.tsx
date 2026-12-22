import { Badge, Card, MetricCard, UnavailableBanner } from "../../components/common/ui";
import { SYSTEM_BENCHMARKS } from "../../config/metrics";

export function PerformancePage() {
  const raw10MGB = ((10_000_000 * 512 * 4) / 1e9).toFixed(2);
  const pq10MGB = ((10_000_000 * (64 + 8)) / 1e9).toFixed(2);
  const reembedCpuHrs = (10_000_000 / SYSTEM_BENCHMARKS.dockerCpuIps / 3600).toFixed(1);
  const reembedGpuHrs = (10_000_000 / SYSTEM_BENCHMARKS.gpuIps / 3600).toFixed(1);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold tracking-tight text-zinc-50">System Performance</h1>
        <p className="mt-0.5 text-xs text-zinc-400">
          Measured on: {SYSTEM_BENCHMARKS.computer}
        </p>
      </div>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <MetricCard
          label="Docker CPU Embed"
          value={`${SYSTEM_BENCHMARKS.dockerCpuEmbedMs} ms`}
          sub={`${SYSTEM_BENCHMARKS.dockerCpuIps.toFixed(1)} images / sec`}
          badge={<Badge variant="success">MEASURED</Badge>}
        />
        <MetricCard
          label="Exact Search (1k × 512)"
          value={`${SYSTEM_BENCHMARKS.search1kMs.toFixed(2)} ms`}
          sub="NumPy cosine dot product"
          badge={<Badge variant="success">MEASURED</Badge>}
        />
        <MetricCard
          label="Exact Search (10k × 512)"
          value={`${SYSTEM_BENCHMARKS.search10kMs.toFixed(2)} ms`}
          sub="NumPy cosine dot product"
          badge={<Badge variant="success">MEASURED</Badge>}
        />
        <MetricCard
          label="Container Runtime RAM"
          value={`${(SYSTEM_BENCHMARKS.modelRamMiB + SYSTEM_BENCHMARKS.gatewayRamMiB).toFixed(1)} MiB`}
          sub={`model ${SYSTEM_BENCHMARKS.modelRamMiB} + gateway ${SYSTEM_BENCHMARKS.gatewayRamMiB}`}
          badge={<Badge variant="success">MEASURED</Badge>}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card className="space-y-3 text-xs">
          <h2 className="text-sm font-semibold text-zinc-100">Container & Training Footprint</h2>
          <div className="divide-y divide-zinc-800 rounded-lg border border-zinc-800 bg-zinc-950/60">
            <div className="flex justify-between px-3 py-2">
              <span className="text-zinc-400">Model Docker Image (CPU-only ONNX)</span>
              <span className="font-mono text-zinc-100">{SYSTEM_BENCHMARKS.modelImageMB} MB</span>
            </div>
            <div className="flex justify-between px-3 py-2">
              <span className="text-zinc-400">Gateway Docker Image (nginx alpine)</span>
              <span className="font-mono text-zinc-100">{SYSTEM_BENCHMARKS.gatewayImageMB} MB</span>
            </div>
            <div className="flex justify-between px-3 py-2">
              <span className="text-zinc-400">ONNX Model File Size</span>
              <span className="font-mono text-zinc-100">{SYSTEM_BENCHMARKS.onnxSizeMB} MB</span>
            </div>
            <div className="flex justify-between px-3 py-2">
              <span className="text-zinc-400">RTX 4060 GPU Embed (eval batch)</span>
              <span className="font-mono text-zinc-100">{SYSTEM_BENCHMARKS.gpuEmbedMs} ms/img</span>
            </div>
            <div className="flex justify-between px-3 py-2">
              <span className="text-zinc-400">Training (60 epochs, AMP)</span>
              <span className="font-mono text-zinc-100">{SYSTEM_BENCHMARKS.trainingTimeMin.toFixed(1)} min · {SYSTEM_BENCHMARKS.trainingPeakVramMiB} MiB VRAM</span>
            </div>
          </div>
        </Card>

        <Card className="space-y-3 text-xs">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-zinc-100">10M-Image Scaling Projections</h2>
            <Badge variant="info">ANALYTICAL</Badge>
          </div>
          <div className="divide-y divide-zinc-800 rounded-lg border border-zinc-800 bg-zinc-950/60">
            <div className="flex justify-between px-3 py-2">
              <span className="text-zinc-400">Raw float32 vectors (10M × 512 × 4B)</span>
              <span className="font-mono text-zinc-100">{raw10MGB} GB</span>
            </div>
            <div className="flex justify-between px-3 py-2">
              <span className="text-zinc-400">IVF-PQ (64B code + 8B ID)</span>
              <span className="font-mono text-zinc-100">{pq10MGB} GB</span>
            </div>
            <div className="flex justify-between px-3 py-2">
              <span className="text-zinc-400">Re-embed 10M (1 Docker CPU)</span>
              <span className="font-mono text-zinc-100">{reembedCpuHrs} hrs</span>
            </div>
            <div className="flex justify-between px-3 py-2">
              <span className="text-zinc-400">Re-embed 10M (1 RTX 4060 GPU)</span>
              <span className="font-mono text-zinc-100">{reembedGpuHrs} hrs</span>
            </div>
          </div>
        </Card>
      </div>

      <UnavailableBanner
        title="Not Yet Implemented"
        detail="IVF-PQ approximate search benchmark, Recall@K vs exact search, and P50/P95 request-latency histograms are intentionally not fabricated here."
      />
    </div>
  );
}
