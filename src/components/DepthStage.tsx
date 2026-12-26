import { useState } from "react";
import { ArrowRight, Download, SlidersHorizontal } from "lucide-react";
import type {
  DepthAnalysisSummary,
  DepthQuality,
  DepthSettings,
  LoadedPhoto,
} from "../types/scene";
import { formatBytes } from "../utils/pipeline";

interface DepthStageProps {
  photo: LoadedPhoto;
  depthDataUrl: string | null;
  normalDataUrl: string | null;
  analysis: DepthAnalysisSummary | null;
  quality: DepthQuality;
  modelSize: "small" | "base";
  onChangeModelSize: (size: "small" | "base") => void;
  settings: DepthSettings;
  onChangeQuality: (quality: DepthQuality) => void;
  onChangeSettings: (next: DepthSettings) => void;
  onDownloadDepth: () => void;
  onContinueTo3D: () => void;
}

type PreviewMode = "split" | "original" | "depth" | "normals";

export function DepthStage({
  photo,
  depthDataUrl,
  normalDataUrl,
  analysis,
  quality,
  modelSize,
  onChangeModelSize,
  settings,
  onChangeQuality,
  onChangeSettings,
  onDownloadDepth,
  onContinueTo3D,
}: DepthStageProps) {
  const [previewMode, setPreviewMode] = useState<PreviewMode>("split");
  const [splitPos, setSplitPos] = useState(50);

  const overlayUrl = previewMode === "normals" ? normalDataUrl : depthDataUrl;

  return (
    <main className="relative flex h-full w-full flex-col overflow-hidden bg-[#090a0e] pt-16">
      {/* Subtle photo-tinted ambient room glow */}
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 overflow-hidden"
      >
        <img
          src={photo.dataUrl}
          alt=""
          className="h-full w-full scale-125 object-cover opacity-[0.18] blur-[90px]"
        />
        <div className="absolute inset-0 bg-[#090a0e]/60" />
      </div>

      {/* Central rounded visionOS spatial window preview */}
      <div className="relative z-10 flex min-h-0 flex-1 flex-col items-center justify-center px-4 pb-2 pt-2 sm:px-8">
        <div className="mb-3 flex w-full max-w-[1100px] flex-wrap items-center justify-between gap-3 px-1">
          <div className="flex min-w-0 flex-wrap items-center gap-2.5 text-[13px]">
            <h1 className="truncate font-display text-[17px] font-semibold tracking-tight text-white">
              {analysis?.title || photo.name}
            </h1>
            {analysis && (
              <>
                <span aria-hidden="true" className="text-white/25">·</span>
                <span className="font-mono text-[12px] text-white/60 tabular-nums">
                  {analysis.width}×{analysis.height}
                </span>
                <span aria-hidden="true" className="text-white/25">·</span>
                <span className="font-mono text-[12px] text-white/85 tabular-nums">
                  {analysis.durationMs} ms
                </span>
              </>
            )}
            {photo.fileSizeBytes ? (
              <>
                <span aria-hidden="true" className="text-white/25">·</span>
                <span className="font-mono text-[12px] text-white/48 tabular-nums">
                  {formatBytes(photo.fileSizeBytes)}
                </span>
              </>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Local AI depth model pill */}
            <div
              role="group"
              aria-label="AI depth model"
              className="vision-glass-subtle flex items-center gap-0.5 rounded-full p-1"
            >
              {(["small", "base"] as const).map((sz) => (
                <button
                  key={sz}
                  type="button"
                  onClick={() => onChangeModelSize(sz)}
                  className={`rounded-full px-3 py-1 text-[12px] font-medium capitalize whitespace-nowrap transition-colors ${
                    modelSize === sz
                      ? "bg-white text-[#0b0c10]"
                      : "text-white/55 hover:text-white"
                  }`}
                >
                  {sz === "small" ? "AI Small" : "AI Base"}
                </button>
              ))}
            </div>

            {/* Quality pill */}
            <div
              role="group"
              aria-label="Depth resolution"
              className="vision-glass-subtle flex items-center gap-0.5 rounded-full p-1"
            >
              {(["fast", "high", "ultra"] as DepthQuality[]).map((tier) => (
                <button
                  key={tier}
                  type="button"
                  onClick={() => onChangeQuality(tier)}
                  className={`rounded-full px-3 py-1 text-[12px] font-medium capitalize whitespace-nowrap transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/60 ${
                    quality === tier
                      ? "bg-white/[0.2] text-white"
                      : "text-white/55 hover:text-white"
                  }`}
                >
                  {tier}
                </button>
              ))}
            </div>

            {/* Preview mode pill */}
            <div
              role="group"
              aria-label="Depth preview mode"
              className="vision-glass-subtle flex items-center gap-0.5 rounded-full p-1"
            >
              {(
                [
                  ["split", "Split"],
                  ["original", "Original"],
                  ["depth", "Depth"],
                  ["normals", "Normals"],
                ] as Array<[PreviewMode, string]>
              ).map(([mode, label]) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setPreviewMode(mode)}
                  className={`rounded-full px-3 py-1 text-[12px] font-medium whitespace-nowrap transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/60 ${
                    previewMode === mode
                      ? "bg-white text-[#0b0c10]"
                      : "text-white/60 hover:text-white"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Rounded visionOS comparison portal snug to photo aspect ratio */}
        <div
          className="relative w-full overflow-hidden rounded-[28px] border border-white/[0.16] bg-[#12141a] shadow-[0_28px_80px_rgba(0,0,0,0.58)]"
          style={{
            aspectRatio: `${photo.aspect || 16 / 9}`,
            maxHeight: "min(62vh, 560px)",
            maxWidth: `min(1100px, calc(min(62vh, 560px) * ${photo.aspect || 16 / 9}))`,
          }}
        >
          <img
            src={photo.dataUrl}
            alt="Uploaded photograph"
            referrerPolicy="no-referrer"
            className={`h-full w-full object-cover transition-opacity duration-150 ${
              previewMode === "depth" || previewMode === "normals"
                ? "opacity-0"
                : "opacity-100"
            }`}
          />

          {overlayUrl && previewMode !== "original" && (
            <div
              className="pointer-events-none absolute inset-0 overflow-hidden"
              style={
                previewMode === "split"
                  ? { clipPath: `inset(0 0 0 ${splitPos}%)` }
                  : undefined
              }
            >
              <img
                src={overlayUrl}
                alt={
                  previewMode === "normals"
                    ? "Computed surface normal map"
                    : "Generated grayscale depth map"
                }
                className="h-full w-full object-cover"
              />
            </div>
          )}

          {depthDataUrl && previewMode === "split" && (
            <>
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-y-0 w-[1.5px] bg-white/85"
                style={{ left: `${splitPos}%` }}
              >
                <div className="absolute top-1/2 left-1/2 flex h-8 w-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full bg-white text-[11px] font-bold text-[#0b0c10] shadow-[0_6px_18px_rgba(0,0,0,0.45)]">
                  ↔
                </div>
              </div>
              <input
                type="range"
                aria-label="Split comparison position"
                min={0}
                max={100}
                value={splitPos}
                onChange={(e) => setSplitPos(Number(e.target.value))}
                className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
              />
              <span className="pointer-events-none absolute bottom-4 left-5 rounded-full bg-black/55 px-3 py-1 text-[11px] font-medium text-white/90">
                Original
              </span>
              <span className="pointer-events-none absolute right-5 bottom-4 rounded-full bg-black/55 px-3 py-1 text-[11px] font-medium text-white/90">
                Depth · Near is bright
              </span>
            </>
          )}

          {analysis && (previewMode === "depth" || previewMode === "normals") && (
            <div
              aria-hidden="true"
              className="pointer-events-none absolute h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border border-white/80"
              style={{
                left: `${analysis.vpX * 100}%`,
                top: `${analysis.vpY * 100}%`,
              }}
            >
              <div className="absolute top-1/2 left-1/2 h-1 w-1 -translate-x-1/2 -translate-y-1/2 rounded-full bg-white" />
            </div>
          )}
        </div>
      </div>

      {/* Floating visionOS bottom ornament capsule dock */}
      <div className="relative z-10 flex shrink-0 flex-col items-center gap-2 px-4 pb-4 pt-2 sm:px-6">
        <div className="vision-glass flex w-full max-w-[1160px] flex-wrap items-center justify-between gap-x-4 gap-y-2 rounded-full px-5 py-2.5 lg:flex-nowrap">
          <div className="flex flex-wrap items-center gap-x-3.5 gap-y-2 lg:flex-nowrap">
            <label className="flex items-center gap-1.5 text-[12px] text-white/75">
              <SlidersHorizontal className="h-3.5 w-3.5 shrink-0 text-white/50" aria-hidden="true" />
              <span className="whitespace-nowrap">Detail</span>
              <input
                type="range"
                min={0}
                max={1.2}
                step={0.05}
                value={settings.detail}
                onChange={(e) =>
                  onChangeSettings({ ...settings, detail: Number(e.target.value) })
                }
                className="studio-range w-16"
              />
              <span className="w-7 font-mono text-[11px] text-white/85 tabular-nums">
                {Math.round(settings.detail * 100)}%
              </span>
            </label>

            <label className="flex items-center gap-1.5 text-[12px] text-white/75">
              <span className="whitespace-nowrap">Perspective</span>
              <input
                type="range"
                min={0}
                max={1.4}
                step={0.05}
                value={settings.perspective}
                onChange={(e) =>
                  onChangeSettings({ ...settings, perspective: Number(e.target.value) })
                }
                className="studio-range w-16"
              />
            </label>

            <label className="flex items-center gap-1.5 text-[12px] text-white/75">
              <span className="whitespace-nowrap">Haze</span>
              <input
                type="range"
                min={0}
                max={1.4}
                step={0.05}
                value={settings.haze}
                onChange={(e) =>
                  onChangeSettings({ ...settings, haze: Number(e.target.value) })
                }
                className="studio-range w-16"
              />
            </label>

            <label className="flex items-center gap-1.5 text-[12px] text-white/75">
              <span className="whitespace-nowrap">Contrast</span>
              <input
                type="range"
                min={0.6}
                max={2.2}
                step={0.05}
                value={settings.contrast}
                onChange={(e) =>
                  onChangeSettings({ ...settings, contrast: Number(e.target.value) })
                }
                className="studio-range w-16"
              />
            </label>

            <label className="flex items-center gap-1.5 text-[12px] text-white/75">
              <span className="whitespace-nowrap">Relief</span>
              <input
                type="range"
                min={0.5}
                max={2.0}
                step={0.05}
                value={settings.strength}
                onChange={(e) =>
                  onChangeSettings({ ...settings, strength: Number(e.target.value) })
                }
                className="studio-range w-16"
              />
            </label>

            <button
              type="button"
              aria-pressed={settings.invert}
              onClick={() =>
                onChangeSettings({ ...settings, invert: !settings.invert })
              }
              className={`rounded-full px-3 py-1 text-[12px] font-medium whitespace-nowrap transition-colors ${
                settings.invert
                  ? "bg-white text-[#0b0c10]"
                  : "bg-white/[0.08] text-white/75 hover:bg-white/[0.15] hover:text-white"
              }`}
            >
              Invert
            </button>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            <button
              type="button"
              onClick={onDownloadDepth}
              disabled={!depthDataUrl}
              aria-label="Download depth map PNG"
              className="flex items-center gap-1.5 rounded-full bg-white/[0.1] px-3.5 py-1.5 text-[12px] font-medium text-white whitespace-nowrap transition-colors hover:bg-white/[0.18] disabled:opacity-50"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">Save Map</span>
            </button>
            <button
              type="button"
              onClick={onContinueTo3D}
              disabled={!depthDataUrl}
              className="flex items-center gap-2 rounded-full bg-white px-4 py-1.5 text-[13px] font-semibold text-[#0b0c10] whitespace-nowrap transition-transform hover:scale-[1.02] active:scale-[0.98] disabled:opacity-50"
            >
              <span>Position Pixels</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>
      </div>
    </main>
  );
}
