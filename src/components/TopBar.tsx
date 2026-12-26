import { Upload } from "lucide-react";
import type { PipelineStage } from "../types/scene";
import { canNavigateToStage, PIPELINE_STAGES } from "../utils/pipeline";

interface TopBarProps {
  currentStage: PipelineStage;
  maxUnlockedStage: PipelineStage;
  hasPhoto: boolean;
  onSelectStage: (stage: PipelineStage) => void;
  onUploadClick: () => void;
}

export function TopBar({
  currentStage,
  maxUnlockedStage,
  hasPhoto,
  onSelectStage,
  onUploadClick,
}: TopBarProps) {
  return (
    <header className="pointer-events-none fixed inset-x-0 top-3.5 z-30 flex items-center justify-between gap-4 px-4 sm:px-6">
      {/* Zone 1: Minimal floating spatial wordmark */}
      <button
        type="button"
        onClick={() => onSelectStage("upload")}
        className="vision-glass-subtle pointer-events-auto flex h-10 shrink-0 items-center gap-2 rounded-full px-4 font-display text-[14px] font-semibold tracking-tight text-[#f5f6f8] transition-all hover:bg-white/[0.14] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/60"
      >
        <span className="h-2 w-2 rounded-full bg-white/90 shadow-[0_0_10px_rgba(255,255,255,0.75)]" aria-hidden="true" />
        <span>Depthfield</span>
      </button>

      {/* Zone 2: Floating visionOS segmented capsule navigation */}
      <nav
        aria-label="Conversion steps"
        className="vision-glass pointer-events-auto hidden items-center gap-0.5 rounded-full p-1 md:flex"
      >
        {PIPELINE_STAGES.map((step) => {
          const isCurrent = currentStage === step.id;
          const unlocked = canNavigateToStage(step.id, maxUnlockedStage);
          const label = step.id === "explore" ? "Spatial" : step.shortLabel;
          return (
            <button
              key={step.id}
              type="button"
              disabled={!unlocked}
              onClick={() => onSelectStage(step.id)}
              aria-current={isCurrent ? "step" : undefined}
              className={`flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full px-3.5 py-1.5 text-[12px] font-medium transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/60 ${
                isCurrent
                  ? "bg-white text-[#0b0c10] shadow-[0_2px_10px_rgba(255,255,255,0.22)]"
                  : unlocked
                    ? "text-white/70 hover:bg-white/[0.1] hover:text-white"
                    : "cursor-not-allowed text-white/28"
              }`}
            >
              <span
                className={`font-mono text-[10px] tabular-nums ${
                  isCurrent ? "text-[#0b0c10]/60" : unlocked ? "text-white/40" : "text-white/20"
                }`}
              >
                {step.order + 1}
              </span>
              <span>{label}</span>
            </button>
          );
        })}
      </nav>

      {/* Zone 3: Single crisp glass action pill */}
      <button
        type="button"
        onClick={onUploadClick}
        className="pointer-events-auto flex h-10 shrink-0 items-center gap-2 whitespace-nowrap rounded-full bg-white px-4 text-[13px] font-semibold text-[#0b0c10] shadow-[0_8px_24px_rgba(0,0,0,0.35)] transition-transform hover:scale-[1.02] hover:bg-white/95 active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white"
      >
        <Upload className="h-3.5 w-3.5" aria-hidden="true" />
        <span>{hasPhoto ? "New Photo" : "Open JPEG"}</span>
      </button>
    </header>
  );
}
