/**
 * In-browser monocular depth estimation using Transformers.js (ONNX Runtime).
 *
 * Automatically runs Depth Anything V2 Small/Base on WebGPU when supported
 * and falls back cleanly to WASM on any device — zero backend server needed.
 * Used automatically on static deployments like Vercel when /api/depth is absent.
 */

export type BrowserModelSize = "small" | "base";

const MODEL_IDS: Record<BrowserModelSize, string> = {
  small: "onnx-community/depth-anything-v2-small",
  base: "onnx-community/depth-anything-v2-base",
};

const MODEL_LABELS: Record<BrowserModelSize, string> = {
  small: "Depth Anything V2 Small (Browser AI)",
  base: "Depth Anything V2 Base (Browser AI)",
};

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type DepthPipeline = any;

let cachedPipeline: DepthPipeline | null = null;
let cachedModelSize: BrowserModelSize | null = null;
let loadingPromise: Promise<DepthPipeline> | null = null;

async function getDepthPipeline(
  modelSize: BrowserModelSize,
  onStatus?: (msg: string) => void,
): Promise<DepthPipeline> {
  if (cachedPipeline && cachedModelSize === modelSize) {
    return cachedPipeline;
  }
  if (loadingPromise && cachedModelSize === modelSize) {
    return loadingPromise;
  }

  cachedModelSize = modelSize;
  const modelId = MODEL_IDS[modelSize];

  loadingPromise = (async () => {
    const { pipeline, env } = await import("@huggingface/transformers");
    env.allowLocalModels = false;
    env.useBrowserCache = true;

    const hasWebGpu = typeof navigator !== "undefined" && "gpu" in navigator;
    onStatus?.(
      hasWebGpu
        ? `Loading AI depth (${modelSize}, WebGPU)...`
        : `Loading AI depth (${modelSize}, WASM)...`,
    );

    const progress_callback = (info: { status?: string; progress?: number; file?: string }) => {
      if (info?.status === "progress" && typeof info.progress === "number") {
        onStatus?.(`Downloading AI model (${Math.round(info.progress)}%)...`);
      } else if (info?.status === "ready") {
        onStatus?.(`Running AI depth (${modelSize})...`);
      }
    };

    if (hasWebGpu) {
      try {
        const pipe = await pipeline("depth-estimation", modelId, {
          device: "webgpu",
          dtype: "fp16",
          progress_callback,
        });
        cachedPipeline = pipe;
        return pipe;
      } catch {
        onStatus?.(`Switching to WASM backend...`);
      }
    }

    const pipe = await pipeline("depth-estimation", modelId, {
      device: "wasm",
      dtype: "q8",
      progress_callback,
    });
    cachedPipeline = pipe;
    return pipe;
  })();

  try {
    return await loadingPromise;
  } finally {
    loadingPromise = null;
  }
}

export interface BrowserDepthResult {
  depth: Float32Array;
  width: number;
  height: number;
  durationMs: number;
  model: string;
}

export async function runBrowserDepthEstimation(
  imageDataUrl: string,
  targetWidth: number,
  targetHeight: number,
  modelSize: BrowserModelSize = "small",
  onStatus?: (msg: string) => void,
): Promise<BrowserDepthResult> {
  const t0 = performance.now();
  const pipe = await getDepthPipeline(modelSize, onStatus);

  onStatus?.(`Estimating depth with AI (${modelSize})...`);
  const output = await pipe(imageDataUrl);
  const rawDepth = output?.depth;
  if (!rawDepth || !rawDepth.data || !rawDepth.width || !rawDepth.height) {
    throw new Error("Invalid depth output from Transformers.js pipeline.");
  }

  const srcW = Number(rawDepth.width);
  const srcH = Number(rawDepth.height);
  const srcData = rawDepth.data as Float32Array | Uint8Array | Uint8ClampedArray;

  // Bilinear resize to exact (targetWidth, targetHeight) and collect values for normalization.
  const out = new Float32Array(targetWidth * targetHeight);
  const sx = srcW > 1 ? (srcW - 1) / Math.max(1, targetWidth - 1) : 0;
  const sy = srcH > 1 ? (srcH - 1) / Math.max(1, targetHeight - 1) : 0;

  let minV = Infinity;
  let maxV = -Infinity;
  for (let y = 0; y < targetHeight; y++) {
    const fy = y * sy;
    const y0 = Math.floor(fy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const wy = fy - y0;
    for (let x = 0; x < targetWidth; x++) {
      const fx = x * sx;
      const x0 = Math.floor(fx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const wx = fx - x0;

      const v00 = Number(srcData[y0 * srcW + x0]);
      const v10 = Number(srcData[y0 * srcW + x1]);
      const v01 = Number(srcData[y1 * srcW + x0]);
      const v11 = Number(srcData[y1 * srcW + x1]);

      const top = v00 + (v10 - v00) * wx;
      const bot = v01 + (v11 - v01) * wx;
      const val = top + (bot - top) * wy;
      out[y * targetWidth + x] = val;
      if (val < minV) minV = val;
      if (val > maxV) maxV = val;
    }
  }

  // Robust percentile normalization (0.5% .. 99.5%) so outliers don't flatten scene depth.
  const sampleStep = Math.max(1, Math.floor(out.length / 8000));
  const samples: number[] = [];
  for (let i = 0; i < out.length; i += sampleStep) samples.push(out[i]);
  samples.sort((a, b) => a - b);
  const pLo = samples[Math.floor(samples.length * 0.005)] ?? minV;
  const pHi = samples[Math.floor(samples.length * 0.995)] ?? maxV;
  const span = Math.max(1e-6, pHi - pLo);

  for (let i = 0; i < out.length; i++) {
    const n = (out[i] - pLo) / span;
    out[i] = n < 0 ? 0 : n > 1 ? 1 : n;
  }

  return {
    depth: out,
    width: targetWidth,
    height: targetHeight,
    durationMs: Math.max(1, Math.round(performance.now() - t0)),
    model: MODEL_LABELS[modelSize],
  };
}
