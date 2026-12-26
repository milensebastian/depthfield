import { useRef, useState } from "react";
import { ImagePlus, ArrowUpRight } from "lucide-react";
import { SAMPLE_PHOTOS, type SamplePhotoItem } from "../types/scene";
import { isSupportedImageFile } from "../utils/pipeline";

interface UploadStageProps {
  onSelectFile: (file: File) => void;
  onSelectSample: (sample: SamplePhotoItem) => void;
  error: string | null;
  loadingSampleId: string | null;
}

export function UploadStage({
  onSelectFile,
  onSelectSample,
  error,
  loadingSampleId,
}: UploadStageProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const handleFile = (file?: File | null) => {
    if (!file) return;
    if (!isSupportedImageFile(file)) {
      setLocalError("Please choose a JPEG, PNG, or WebP photograph.");
      return;
    }
    if (file.size > 12 * 1024 * 1024) {
      setLocalError("Please choose an image smaller than 12 MB.");
      return;
    }
    setLocalError(null);
    onSelectFile(file);
  };

  const displayError = localError || error;

  return (
    <main className="relative flex h-full w-full flex-col overflow-y-auto bg-[#090a0e] px-5 pb-10 pt-24 sm:px-8 lg:px-12">
      {/* Subtle ethereal ambient room glow */}
      <div
        aria-hidden="true"
        className="animate-ambient-breath pointer-events-none fixed inset-0 overflow-hidden"
      >
        <div className="absolute top-[6%] left-[18%] h-[420px] w-[520px] rounded-full bg-[#3a5073]/24 blur-[120px]" />
        <div className="absolute right-[14%] bottom-[8%] h-[380px] w-[460px] rounded-full bg-[#5b4d6e]/20 blur-[120px]" />
      </div>

      <div className="relative z-10 mx-auto flex w-full max-w-[1120px] flex-1 flex-col justify-center gap-10">
        {/* Hero headline + spatial glass drop portal */}
        <section className="grid grid-cols-1 items-center gap-8 lg:grid-cols-12 lg:gap-12">
          <div className="flex flex-col justify-center lg:col-span-5">
            <p className="mb-3 text-[12px] font-medium tracking-[0.14em] text-white/50 uppercase">
              Spatial Photo Studio
            </p>
            <h1
              className="font-display text-[clamp(2.2rem,3.9vw,3.35rem)] font-semibold leading-[1.05] tracking-[-0.03em] text-white"
              style={{ textWrap: "balance" }}
            >
              Every photo, alive in space.
            </h1>
            <p className="mt-4 max-w-[40ch] text-[15px] leading-[1.6] text-white/62">
              Open any JPEG to compute a sharp local depth map, lift its pixels
              into a feathered volumetric window, and step inside with smooth
              head-tracking parallax.
            </p>
          </div>

          <div className="flex flex-col lg:col-span-7">
            <input
              ref={inputRef}
              type="file"
              accept="image/jpeg,image/jpg,image/png,image/webp"
              aria-label="Choose a JPEG photograph"
              className="sr-only"
              onChange={(e) => handleFile(e.target.files?.[0])}
            />
            <button
              type="button"
              data-testid="upload-dropzone"
              onClick={() => inputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                handleFile(e.dataTransfer.files?.[0]);
              }}
              className={`vision-glass group flex min-h-[260px] w-full flex-col items-center justify-center rounded-[32px] px-8 py-12 text-center transition-all duration-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/80 lg:min-h-[310px] ${
                isDragging
                  ? "scale-[1.01] border-white/50 bg-white/[0.14]"
                  : "hover:border-white/30 hover:bg-white/[0.1]"
              }`}
            >
              <div className="mb-5 flex h-14 w-14 items-center justify-center rounded-full border border-white/20 bg-white/[0.1] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.28)] transition-transform duration-200 group-hover:scale-105">
                <ImagePlus className="h-6 w-6" aria-hidden="true" />
              </div>
              <span className="font-display text-[20px] font-semibold tracking-tight text-white">
                Drop a photograph to make it Spatial
              </span>
              <span className="mt-1.5 text-[13px] text-white/55">
                JPEG, PNG, or WebP · 100% local in your browser
              </span>
              <span className="mt-6 inline-flex items-center gap-2 rounded-full bg-white px-5 py-2.5 text-[13px] font-semibold text-[#0b0c10] shadow-[0_8px_24px_rgba(0,0,0,0.3)] transition-transform group-hover:scale-[1.03]">
                Choose JPEG
              </span>
            </button>
            {displayError && (
              <p
                role="alert"
                className="mt-3 text-center text-[13px] font-medium text-rose-300"
              >
                {displayError}
              </p>
            )}
          </div>
        </section>

        {/* Floating spatial showcase cards */}
        <section aria-labelledby="sample-photos-heading" className="pt-2">
          <div className="mb-4 flex items-baseline justify-between gap-2 px-1">
            <h2
              id="sample-photos-heading"
              className="font-display text-[15px] font-medium text-white/88"
            >
              Featured Spatial Memories
            </h2>
            <span className="text-[12px] text-white/48">
              Select a photo to preview instantly
            </span>
          </div>

          <div className="grid grid-cols-1 gap-5 sm:grid-cols-3">
            {SAMPLE_PHOTOS.map((sample) => {
              const isLoading = loadingSampleId === sample.id;
              return (
                <button
                  key={sample.id}
                  type="button"
                  disabled={loadingSampleId !== null}
                  onClick={() => onSelectSample(sample)}
                  className="vision-glass-subtle group flex flex-col overflow-hidden rounded-[24px] p-2 text-left transition-all duration-200 hover:-translate-y-0.5 hover:border-white/25 hover:bg-white/[0.09] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/70 disabled:opacity-60"
                >
                  <div className="relative aspect-[16/10] w-full overflow-hidden rounded-[18px] bg-[#16181f]">
                    <img
                      src={sample.url}
                      alt={sample.title}
                      referrerPolicy="no-referrer"
                      className="h-full w-full object-cover transition-transform duration-500 group-hover:scale-[1.04]"
                    />
                    {isLoading && (
                      <div className="absolute inset-0 flex items-center justify-center bg-black/50 text-[13px] font-medium text-white">
                        Opening…
                      </div>
                    )}
                  </div>
                  <div className="flex items-center justify-between gap-2 px-2.5 pb-1.5 pt-3">
                    <div className="min-w-0">
                      <p className="truncate font-display text-[14px] font-medium text-white">
                        {sample.title}
                      </p>
                      <p className="truncate text-[11px] text-white/50">
                        {sample.subtitle}
                      </p>
                    </div>
                    <ArrowUpRight
                      className="h-4 w-4 shrink-0 text-white/40 transition-all group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-white"
                      aria-hidden="true"
                    />
                  </div>
                </button>
              );
            })}
          </div>
        </section>
      </div>
    </main>
  );
}
