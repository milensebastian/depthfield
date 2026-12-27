import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { TopBar } from "./components/TopBar";
import { UploadStage } from "./components/UploadStage";
import { DepthStage } from "./components/DepthStage";
import {
  SpatialViewport,
  type SpatialViewportHandle,
} from "./components/SpatialViewport";
import { ViewportDock } from "./components/ViewportDock";
import {
  DEPTH_QUALITY_WIDTH,
  SAMPLE_PHOTOS,
  type CameraMode,
  type DepthAnalysisSummary,
  type DepthQuality,
  type DepthSettings,
  type ImmersionMode,
  type LoadedPhoto,
  type PipelineStage,
  type PositioningAngle,
  type RenderMode,
  type SamplePhotoItem,
} from "./types/scene";
import { applyDepthAdjustments, estimateDetailedDepth } from "./utils/depthMap";
import { runBrowserDepthEstimation } from "./utils/browserDepth";
import {
  extractSampledPixels,
  readPhotoFromFile,
  readPhotoFromUrl,
  renderDepthToDataUrl,
  renderNormalsToDataUrl,
  triggerDataUrlDownload,
} from "./utils/imageProcessor";
import { advanceMaxStage, canNavigateToStage } from "./utils/pipeline";

const DEFAULT_DEPTH_SETTINGS: DepthSettings = {
  strength: 1.0,
  contrast: 1.08,
  perspective: 0.72,
  haze: 0.55,
  detail: 0.45,
  invert: false,
};

export default function App() {
  const globalFileInputRef = useRef<HTMLInputElement>(null);
  const viewportRef = useRef<SpatialViewportHandle>(null);

  const [stage, setStage] = useState<PipelineStage>("upload");
  const [maxUnlocked, setMaxUnlocked] = useState<PipelineStage>("upload");

  const [photo, setPhoto] = useState<LoadedPhoto | null>(null);
  const [quality, setQuality] = useState<DepthQuality>("high");
  const [pixels, setPixels] = useState<{
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
  } | null>(null);

  const [depthSettings, setDepthSettings] = useState<DepthSettings>(DEFAULT_DEPTH_SETTINGS);
  const [loadingSampleId, setLoadingSampleId] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [modelSize, setModelSize] = useState<"small" | "base">("small");
  const [sbsStereo, setSbsStereo] = useState(false);
  const [freeWalk, setFreeWalk] = useState(false);
  const [flatGround, setFlatGround] = useState(false);
  const [vrNotice, setVrNotice] = useState<string | null>(null);
  const [aiStatus, setAiStatus] = useState<string | null>(null);
  const [aiDepthState, setAiDepthState] = useState<{
    photoKey: string;
    depth: Float32Array;
    inpaintedBackdropDataUrl: string | null;
    width: number;
    height: number;
    durationMs: number;
    model: string;
  } | null>(null);

  // 3D Stage controls
  const [positionProgress, setPositionProgress] = useState(0);
  const [isPlayingPosition, setIsPlayingPosition] = useState(true);
  const [positioningAngle, setPositioningAngle] = useState<PositioningAngle>("threeQuarter");

  const [buildProgress, setBuildProgress] = useState(0);
  const [isPlayingBuild, setIsPlayingBuild] = useState(true);

  const [renderMode, setRenderMode] = useState<RenderMode>("mesh");
  const [cameraMode, setCameraMode] = useState<CameraMode>("explore");
  const [spatialEnabled, setSpatialEnabled] = useState(true);
  const [immersionMode, setImmersionMode] = useState<ImmersionMode>("window");
  const [depthScale, setDepthScale] = useState(2.4);
  const [pointSize, setPointSize] = useState(1.4);
  const [autoParallax, setAutoParallax] = useState(false);
  const [dockCollapsed, setDockCollapsed] = useState(false);

  // Instant non-AI multi-cue classical CV depth computation
  const depthResult = useMemo(() => {
    if (!pixels || !photo) return null;
    const t0 = performance.now();
    const res = estimateDetailedDepth(pixels.rgba, pixels.width, pixels.height, {
      perspectiveWeight: depthSettings.perspective,
      hazeWeight: depthSettings.haze,
      detailWeight: 0, // applied dynamically in adjustment step below so detail slider is instant
    });
    const durationMs = Math.max(1, Math.round(performance.now() - t0));
    const summary: DepthAnalysisSummary = {
      title: photo.name,
      vpX: res.vpX,
      vpY: res.vpY,
      horizonY: res.horizonY,
      durationMs,
      width: pixels.width,
      height: pixels.height,
      quality,
      hasSky: res.hasSky,
    };
    return { res, summary };
  }, [pixels, photo, quality, depthSettings.perspective, depthSettings.haze]);

  // Automatic AI depth upgrade:
  // 1. Local GPU Python server (/api/depth) when running locally (~0.5s CUDA FP16)
  // 2. In-browser Depth Anything V2 (Transformers.js WebGPU/WASM) automatically on Vercel!
  useEffect(() => {
    if (!photo || !pixels) return;
    const photoKey = `${photo.name}:${pixels.width}x${pixels.height}:${modelSize}:${photo.dataUrl.length}`;
    if (aiDepthState && aiDepthState.photoKey === photoKey) return;

    let cancelled = false;
    void (async () => {
      // First try local GPU Python server (/api/depth).
      try {
        const res = await fetch("/api/depth", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            imageDataUrl: photo.dataUrl,
            width: pixels.width,
            height: pixels.height,
            modelSize,
            inpaint: true,
          }),
        });
        if (res.ok && !cancelled) {
          const json = await res.json();
          if (json.ok && json.depthFloat32Base64 && !cancelled) {
            const bin = atob(json.depthFloat32Base64 as string);
            const bytes = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) {
              bytes[i] = bin.charCodeAt(i);
            }
            const floatDepth = new Float32Array(bytes.buffer);
            if (floatDepth.length === pixels.width * pixels.height && !cancelled) {
              setAiStatus(null);
              setAiDepthState({
                photoKey,
                depth: floatDepth,
                inpaintedBackdropDataUrl: json.inpaintedBackdropDataUrl ?? null,
                width: pixels.width,
                height: pixels.height,
                durationMs: Number(json.durationMs) || 0,
                model: String(json.model || "Depth Anything V2 Small"),
              });
              return;
            }
          }
        }
      } catch {
        // Proceed cleanly to in-browser AI fallback.
      }

      // No local Python GPU server (e.g., deployed on Vercel): run real Depth Anything V2 in browser!
      if (cancelled) return;
      try {
        const result = await runBrowserDepthEstimation(
          photo.dataUrl,
          pixels.width,
          pixels.height,
          modelSize,
          (msg) => {
            if (!cancelled) setAiStatus(msg);
          },
        );
        if (!cancelled) {
          setAiStatus(null);
          setAiDepthState({
            photoKey,
            depth: result.depth,
            inpaintedBackdropDataUrl: null,
            width: result.width,
            height: result.height,
            durationMs: result.durationMs,
            model: result.model,
          });
        }
      } catch (err) {
        if (!cancelled) {
          const msg = err instanceof Error ? err.message : "Browser AI failed";
          setAiStatus(`AI fallback (${msg.slice(0, 48)})`);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [photo, pixels, modelSize, aiDepthState]);

  // Apply fast real-time tuning (relief, contrast, fine micro-detail, invert)
  const currentPhotoKey =
    photo && pixels ? `${photo.name}:${pixels.width}x${pixels.height}:${modelSize}:${photo.dataUrl.length}` : "";
  const activeAi = aiDepthState && aiDepthState.photoKey === currentPhotoKey ? aiDepthState : null;

  const adjustedDepthField = useMemo(() => {
    if (!depthResult) return null;
    const baseDepth = activeAi ? activeAi.depth : depthResult.res.depth;
    return applyDepthAdjustments(
      baseDepth,
      depthSettings.strength,
      depthSettings.contrast,
      depthSettings.invert,
      depthResult.res.microDetail,
      activeAi ? depthSettings.detail * 0.25 : depthSettings.detail,
    );
  }, [
    depthResult,
    activeAi,
    depthSettings.strength,
    depthSettings.contrast,
    depthSettings.invert,
    depthSettings.detail,
  ]);

  const depthDataUrl = useMemo(() => {
    if (!adjustedDepthField || !pixels) return null;
    return renderDepthToDataUrl(adjustedDepthField, pixels.width, pixels.height);
  }, [adjustedDepthField, pixels]);

  const normalDataUrl = useMemo(() => {
    if (!adjustedDepthField || !pixels) return null;
    return renderNormalsToDataUrl(adjustedDepthField, pixels.width, pixels.height, 22.0);
  }, [adjustedDepthField, pixels]);

  const loadPhotoAndCompute = useCallback(
    async (loaded: LoadedPhoto, targetQuality: DepthQuality = quality) => {
      const targetWidth = DEPTH_QUALITY_WIDTH[targetQuality];
      const sampled = await extractSampledPixels(loaded.dataUrl, targetWidth);
      setPhoto(loaded);
      setPixels(sampled);
      setUploadError(null);
      setDepthSettings(DEFAULT_DEPTH_SETTINGS);
      setPositionProgress(0);
      setBuildProgress(0);
      setIsPlayingPosition(true);
      setIsPlayingBuild(true);
      setRenderMode("mesh");
      setCameraMode("explore");
      setSpatialEnabled(true);
      setImmersionMode("window");
      setDockCollapsed(false);
      setStage("depth");
      setMaxUnlocked("positioning");
    },
    [quality],
  );

  const handleChangeQuality = useCallback(
    async (nextQuality: DepthQuality) => {
      setQuality(nextQuality);
      if (!photo) return;
      const targetWidth = DEPTH_QUALITY_WIDTH[nextQuality];
      const sampled = await extractSampledPixels(photo.dataUrl, targetWidth);
      setPixels(sampled);
    },
    [photo],
  );

  const handleSelectFile = useCallback(
    async (file: File) => {
      setUploadError(null);
      try {
        const loaded = await readPhotoFromFile(file);
        await loadPhotoAndCompute(loaded);
      } catch (err) {
        setUploadError(err instanceof Error ? err.message : "Could not read image file.");
      }
    },
    [loadPhotoAndCompute],
  );

  const handleSelectSample = useCallback(
    async (sample: SamplePhotoItem) => {
      setUploadError(null);
      setLoadingSampleId(sample.id);
      try {
        const loaded = await readPhotoFromUrl(sample.url, sample.title);
        await loadPhotoAndCompute(loaded);
      } catch (err) {
        setUploadError(err instanceof Error ? err.message : "Could not load sample photo.");
      } finally {
        setLoadingSampleId(null);
      }
    },
    [loadPhotoAndCompute],
  );

  // ?autostart=1 support for instant preview/verification
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get("autostart") === "1") {
      const sample = SAMPLE_PHOTOS[0];
      void (async () => {
        try {
          const loaded = await readPhotoFromUrl(sample.url, sample.title);
          const sampled = await extractSampledPixels(
            loaded.dataUrl,
            DEPTH_QUALITY_WIDTH.high,
          );
          setPhoto(loaded);
          setPixels(sampled);
          setPositionProgress(1);
          setBuildProgress(1);
          setStage("explore");
          setMaxUnlocked("explore");
        } catch {
          // stay on upload screen if sample fails
        }
      })();
    }
  }, []);

  // Keyboard shortcut H to toggle bottom dock in 3D stages
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      if (
        e.key.toLowerCase() === "h" &&
        (stage === "positioning" || stage === "building" || stage === "explore")
      ) {
        setDockCollapsed((prev) => !prev);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [stage]);

  const handleSelectStage = (target: PipelineStage) => {
    if (!canNavigateToStage(target, maxUnlocked)) return;
    if (target === "positioning") {
      setPositionProgress(0);
      setIsPlayingPosition(true);
    } else if (target === "building") {
      setBuildProgress(0);
      setIsPlayingBuild(true);
    } else if (target === "explore") {
      setSpatialEnabled(true);
      setImmersionMode("window");
    }
    setStage(target);
  };

  const handleContinueTo3D = () => {
    setPositionProgress(0);
    setIsPlayingPosition(true);
    setPositioningAngle("threeQuarter");
    setMaxUnlocked((prev) => advanceMaxStage(prev, "positioning"));
    setStage("positioning");
  };

  const handleAdvanceToBuild = () => {
    setBuildProgress(0);
    setIsPlayingBuild(true);
    setMaxUnlocked((prev) => advanceMaxStage(prev, "building"));
    setStage("building");
  };

  const handleEnterExplore = () => {
    setBuildProgress(1);
    setIsPlayingBuild(false);
    setMaxUnlocked((prev) => advanceMaxStage(prev, "explore"));
    setStage("explore");
  };

  const handleExportSnapshot = () => {
    const url = viewportRef.current?.captureSnapshot();
    if (url) {
      triggerDataUrlDownload(
        url,
        `${(photo?.name || "depthfield").toLowerCase().replace(/\s+/g, "-")}-3d.png`,
      );
    }
  };

  const handleDownloadDepth = () => {
    if (!depthDataUrl) return;
    triggerDataUrlDownload(
      depthDataUrl,
      `${(photo?.name || "depthfield").toLowerCase().replace(/\s+/g, "-")}-depth.png`,
    );
  };

  const is3DStage =
    stage === "positioning" || stage === "building" || stage === "explore";

  return (
    <div
      data-stage={stage}
      className="flex h-screen w-screen flex-col overflow-hidden bg-[#090a0e] text-[#f5f6f8]"
    >
      <input
        ref={globalFileInputRef}
        type="file"
        accept="image/jpeg,image/jpg,image/png,image/webp"
        aria-label="Upload new JPEG photograph"
        className="sr-only"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleSelectFile(f);
          e.target.value = "";
        }}
      />

      <TopBar
        currentStage={stage}
        maxUnlockedStage={maxUnlocked}
        hasPhoto={Boolean(photo)}
        onSelectStage={handleSelectStage}
        onUploadClick={() => globalFileInputRef.current?.click()}
      />

      <div className="relative min-h-0 flex-1 overflow-hidden">
        {stage === "upload" && (
          <UploadStage
            onSelectFile={(f) => void handleSelectFile(f)}
            onSelectSample={(s) => void handleSelectSample(s)}
            error={uploadError}
            loadingSampleId={loadingSampleId}
          />
        )}

        {stage === "depth" && photo && (
          <DepthStage
            photo={photo}
            depthDataUrl={depthDataUrl}
            normalDataUrl={normalDataUrl}
            analysis={
              depthResult
                ? {
                  ...depthResult.summary,
                  durationMs: activeAi ? activeAi.durationMs : depthResult.summary.durationMs,
                  title: aiStatus
                    ? `${photo.name} · ${aiStatus}`
                    : activeAi
                      ? `${photo.name} · ${activeAi.model}`
                      : depthResult.summary.title,
                }
                : null
            }
            quality={quality}
            modelSize={modelSize}
            onChangeModelSize={setModelSize}
            settings={depthSettings}
            onChangeQuality={(q) => void handleChangeQuality(q)}
            onChangeSettings={setDepthSettings}
            onDownloadDepth={handleDownloadDepth}
            onContinueTo3D={handleContinueTo3D}
          />
        )}

        {is3DStage && photo && pixels && adjustedDepthField && (
          <main className="relative h-full w-full overflow-hidden">
            <SpatialViewport
              ref={viewportRef}
              stage={stage}
              photo={photo}
              rgba={pixels.rgba}
              sampleWidth={pixels.width}
              sampleHeight={pixels.height}
              depthField={adjustedDepthField}
              inpaintedBackdropDataUrl={activeAi?.inpaintedBackdropDataUrl ?? null}
              depthScale={depthScale}
              pointSize={pointSize}
              renderMode={renderMode}
              cameraMode={cameraMode}
              spatialEnabled={spatialEnabled}
              immersionMode={immersionMode}
              sbsStereo={sbsStereo}
              freeWalk={freeWalk}
              flatGround={flatGround}
              positioningAngle={positioningAngle}
              positionProgress={positionProgress}
              buildProgress={buildProgress}
              isPlayingPosition={isPlayingPosition}
              isPlayingBuild={isPlayingBuild}
              autoParallax={autoParallax}
              onPositionProgressChange={(val) => {
                setPositionProgress(val);
                if (val >= 1) setIsPlayingPosition(false);
              }}
              onBuildProgressChange={setBuildProgress}
              onBuildComplete={() => setIsPlayingBuild(false)}
            />

            <div className="pointer-events-none fixed top-[64px] left-5 z-10 hidden sm:block">
              <div className="vision-glass-subtle flex items-center gap-2.5 rounded-full px-3.5 py-1.5">
                <span className="h-1.5 w-1.5 rounded-full bg-white/85" aria-hidden="true" />
                <span className="font-display text-[12px] font-medium text-white">
                  {photo.name}
                </span>
                <span className="text-[11px] text-white/55">
                  {stage === "positioning"
                    ? "Placing pixels in 3D"
                    : stage === "building"
                      ? "Refining spatial optics"
                      : cameraMode === "orbit"
                        ? "Orbit view"
                        : spatialEnabled
                          ? immersionMode === "immersive"
                            ? "Immersive Spatial"
                            : "Spatial Window"
                          : "2D Photo"}
                </span>
              </div>
            </div>

            <ViewportDock
              stage={stage}
              collapsed={dockCollapsed}
              onToggleCollapsed={() => setDockCollapsed((prev) => !prev)}
              positionProgress={positionProgress}
              isPlayingPosition={isPlayingPosition}
              onChangePositionProgress={(val) => {
                setIsPlayingPosition(false);
                setPositionProgress(val);
              }}
              onTogglePlayPosition={() => {
                if (positionProgress >= 0.99) {
                  setPositionProgress(0);
                  setIsPlayingPosition(true);
                } else {
                  setIsPlayingPosition((prev) => !prev);
                }
              }}
              positioningAngle={positioningAngle}
              onChangePositioningAngle={setPositioningAngle}
              onAdvanceToBuild={handleAdvanceToBuild}
              buildProgress={buildProgress}
              isPlayingBuild={isPlayingBuild}
              onChangeBuildProgress={(val) => {
                setIsPlayingBuild(false);
                setBuildProgress(val);
              }}
              onEnterExplore={handleEnterExplore}
              renderMode={renderMode}
              onChangeRenderMode={setRenderMode}
              cameraMode={cameraMode}
              onChangeCameraMode={setCameraMode}
              spatialEnabled={spatialEnabled}
              onToggleSpatial={() => setSpatialEnabled((prev) => !prev)}
              immersionMode={immersionMode}
              onChangeImmersionMode={setImmersionMode}
              sbsStereo={sbsStereo}
              onToggleSbsStereo={() => setSbsStereo((prev) => !prev)}
              freeWalk={freeWalk}
              onToggleFreeWalk={() => setFreeWalk((prev) => !prev)}
              flatGround={flatGround}
              onToggleFlatGround={() => setFlatGround((prev) => !prev)}
              onEnterVR={() => {
                void (async () => {
                  const res = await viewportRef.current?.enterVR();
                  if (res && !res.ok) {
                    setVrNotice(res.message);
                    window.setTimeout(() => setVrNotice(null), 5000);
                  }
                })();
              }}
              autoParallax={autoParallax}
              onToggleAutoParallax={() => setAutoParallax((prev) => !prev)}
              depthScale={depthScale}
              onChangeDepthScale={setDepthScale}
              pointSize={pointSize}
              onChangePointSize={setPointSize}
              onResetCamera={() => viewportRef.current?.resetCamera()}
              onExportSnapshot={handleExportSnapshot}
            />

            {sbsStereo && (
              <div
                aria-hidden="true"
                className="pointer-events-none fixed inset-y-0 left-1/2 z-10 w-[1.5px] -translate-x-1/2 bg-white/30"
              />
            )}

            {vrNotice && (
              <div className="pointer-events-none fixed top-[64px] left-1/2 z-30 -translate-x-1/2 rounded-full border border-white/20 bg-black/75 px-4 py-2 text-[12px] text-white backdrop-blur-md">
                {vrNotice}
              </div>
            )}
          </main>
        )}
      </div>
    </div>
  );
}
