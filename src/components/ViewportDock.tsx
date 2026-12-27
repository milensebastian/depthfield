import {
  ArrowRight,
  Box,
  Camera,
  ChevronDown,
  ChevronUp,
  Expand,
  Glasses,
  Minimize2,
  Move3d,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
} from "lucide-react";
import type {
  CameraMode,
  ImmersionMode,
  PipelineStage,
  PositioningAngle,
  RenderMode,
} from "../types/scene";

interface ViewportDockProps {
  stage: PipelineStage;
  collapsed: boolean;
  onToggleCollapsed: () => void;
  // Stage 3 controls
  positionProgress: number;
  isPlayingPosition: boolean;
  onChangePositionProgress: (val: number) => void;
  onTogglePlayPosition: () => void;
  positioningAngle: PositioningAngle;
  onChangePositioningAngle: (angle: PositioningAngle) => void;
  onAdvanceToBuild: () => void;
  // Stage 4 controls
  buildProgress: number;
  isPlayingBuild: boolean;
  onChangeBuildProgress: (val: number) => void;
  onEnterExplore: () => void;
  // Stage 5 controls
  renderMode: RenderMode;
  onChangeRenderMode: (mode: RenderMode) => void;
  cameraMode: CameraMode;
  onChangeCameraMode: (mode: CameraMode) => void;
  spatialEnabled: boolean;
  onToggleSpatial: () => void;
  immersionMode: ImmersionMode;
  onChangeImmersionMode: (mode: ImmersionMode) => void;
  sbsStereo: boolean;
  onToggleSbsStereo: () => void;
  freeWalk: boolean;
  onToggleFreeWalk: () => void;
  flatGround: boolean;
  onToggleFlatGround: () => void;
  onEnterVR: () => void;
  autoParallax: boolean;
  onToggleAutoParallax: () => void;
  depthScale: number;
  onChangeDepthScale: (val: number) => void;
  pointSize: number;
  onChangePointSize: (val: number) => void;
  onResetCamera: () => void;
  onExportSnapshot: () => void;
}

export function ViewportDock(props: ViewportDockProps) {
  const { stage, collapsed, onToggleCollapsed } = props;

  return (
    <div className="pointer-events-none fixed inset-x-0 bottom-4 z-20 flex flex-col items-center gap-2.5 px-3 sm:px-6">
      {!collapsed && (
        <div
          role="region"
          aria-label="Spatial photo controls"
          className="vision-glass pointer-events-auto rounded-full px-4 py-2"
        >
          {/* Stage 3: Luminous 3D pixel placement */}
          {stage === "positioning" && (
            <div className="flex flex-wrap items-center justify-center gap-3">
              <button
                type="button"
                onClick={props.onTogglePlayPosition}
                aria-label={props.isPlayingPosition ? "Pause pixel animation" : "Play pixel animation"}
                className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-white/[0.12] text-white transition-colors hover:bg-white/[0.22]"
              >
                {props.isPlayingPosition ? (
                  <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                ) : (
                  <Play className="h-3.5 w-3.5" aria-hidden="true" />
                )}
              </button>

              <label className="flex items-center gap-2 text-[12px] text-white/78">
                <span className="whitespace-nowrap">Pixels</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.01}
                  value={props.positionProgress}
                  onChange={(e) => props.onChangePositionProgress(Number(e.target.value))}
                  className="studio-range w-28 sm:w-36"
                />
                <span className="w-9 text-right font-mono text-[11px] text-white tabular-nums">
                  {Math.round(props.positionProgress * 100)}%
                </span>
              </label>

              <div className="flex items-center gap-0.5 rounded-full bg-black/30 p-0.5">
                {(
                  [
                    ["front", "Front"],
                    ["threeQuarter", "3/4"],
                    ["side", "Side"],
                  ] as Array<[PositioningAngle, string]>
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => props.onChangePositioningAngle(id)}
                    className={`rounded-full px-2.5 py-1 text-[12px] font-medium whitespace-nowrap transition-colors ${
                      props.positioningAngle === id
                        ? "bg-white/[0.22] text-white"
                        : "text-white/55 hover:text-white"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <label className="hidden items-center gap-2 text-[12px] text-white/75 lg:flex">
                <span>Depth</span>
                <input
                  type="range"
                  min={0.8}
                  max={4.6}
                  step={0.1}
                  value={props.depthScale}
                  onChange={(e) => props.onChangeDepthScale(Number(e.target.value))}
                  className="studio-range w-16"
                />
              </label>

              <button
                type="button"
                onClick={props.onAdvanceToBuild}
                className="flex shrink-0 items-center gap-1.5 rounded-full bg-white px-4 py-1.5 text-[13px] font-semibold text-[#0b0c10] whitespace-nowrap transition-transform hover:scale-[1.02] active:scale-[0.98]"
              >
                <span>Build Spatial</span>
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          )}

          {/* Stage 4: Optical spatial reconstruction sweep */}
          {stage === "building" && (
            <div className="flex flex-wrap items-center gap-4 px-1">
              <span className="shrink-0 text-[13px] font-medium text-white">
                {props.buildProgress >= 0.99
                  ? "Spatial photo ready"
                  : "Refining optical depth…"}
              </span>
              <div className="h-1.5 w-36 overflow-hidden rounded-full bg-white/[0.14] sm:w-52">
                <div
                  className="h-full rounded-full bg-white transition-all duration-100"
                  style={{ width: `${Math.round(props.buildProgress * 100)}%` }}
                />
              </div>
              <span className="w-9 text-right font-mono text-[11px] text-white/80 tabular-nums">
                {Math.round(props.buildProgress * 100)}%
              </span>
              <button
                type="button"
                onClick={props.onEnterExplore}
                className="flex shrink-0 items-center gap-1.5 rounded-full bg-white px-4 py-1.5 text-[13px] font-semibold text-[#0b0c10] whitespace-nowrap transition-transform hover:scale-[1.02] active:scale-[0.98]"
              >
                <span>Open Spatial</span>
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          )}

          {/* Stage 5: Iconic Apple Vision Pro Spatial Photo Ornament Bar */}
          {stage === "explore" && (
            <div className="flex flex-wrap items-center justify-center gap-2 sm:gap-2.5">
              {/* Iconic 2D / Spatial toggle */}
              <button
                type="button"
                aria-pressed={props.spatialEnabled}
                onClick={props.onToggleSpatial}
                className={`flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-[12px] font-semibold whitespace-nowrap transition-all ${
                  props.spatialEnabled
                    ? "bg-white text-[#0b0c10] shadow-[0_2px_12px_rgba(255,255,255,0.28)]"
                    : "bg-white/[0.1] text-white/80 hover:bg-white/[0.18] hover:text-white"
                }`}
              >
                <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{props.spatialEnabled ? "Spatial" : "2D"}</span>
              </button>

              {/* Window / Immersive curved wrap toggle */}
              <div
                role="group"
                aria-label="Viewing frame"
                className="flex items-center gap-0.5 rounded-full bg-black/30 p-0.5"
              >
                <button
                  type="button"
                  onClick={() => {
                    props.onChangeCameraMode("explore");
                    props.onChangeImmersionMode("window");
                  }}
                  className={`flex items-center gap-1 rounded-full px-2.5 py-1 text-[12px] font-medium whitespace-nowrap transition-colors ${
                    props.cameraMode === "explore" && props.immersionMode === "window"
                      ? "bg-white/[0.22] text-white"
                      : "text-white/55 hover:text-white"
                  }`}
                >
                  <Minimize2 className="h-3 w-3" aria-hidden="true" />
                  <span>Window</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    props.onChangeCameraMode("explore");
                    props.onChangeImmersionMode("immersive");
                  }}
                  className={`flex items-center gap-1 rounded-full px-2.5 py-1 text-[12px] font-medium whitespace-nowrap transition-colors ${
                    props.cameraMode === "explore" && props.immersionMode === "immersive"
                      ? "bg-white/[0.22] text-white"
                      : "text-white/55 hover:text-white"
                  }`}
                >
                  <Expand className="h-3 w-3" aria-hidden="true" />
                  <span>Immersive</span>
                </button>
                <button
                  type="button"
                  onClick={() => props.onChangeCameraMode("orbit")}
                  className={`flex items-center gap-1 rounded-full px-2.5 py-1 text-[12px] font-medium whitespace-nowrap transition-colors ${
                    props.cameraMode === "orbit"
                      ? "bg-white/[0.22] text-white"
                      : "text-white/55 hover:text-white"
                  }`}
                >
                  <Move3d className="h-3 w-3" aria-hidden="true" />
                  <span>Orbit</span>
                </button>
              </div>

              {/* Layer mode pills */}
              <div
                role="group"
                aria-label="Surface mode"
                className="hidden items-center gap-0.5 rounded-full bg-black/30 p-0.5 sm:flex"
              >
                {(
                  [
                    ["mesh", "Photo"],
                    ["hybrid", "Hybrid"],
                    ["points", "Pixels"],
                    ["wireframe", "Mesh"],
                  ] as Array<[RenderMode, string]>
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => props.onChangeRenderMode(id)}
                    className={`rounded-full px-2.5 py-1 text-[12px] font-medium whitespace-nowrap transition-colors ${
                      props.renderMode === id
                        ? "bg-white/[0.2] text-white"
                        : "text-white/55 hover:text-white"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {/* Parallax strength */}
              <label className="hidden items-center gap-1.5 text-[12px] text-white/75 md:flex">
                <Box className="h-3.5 w-3.5 text-white/45" aria-hidden="true" />
                <input
                  type="range"
                  aria-label="Spatial depth"
                  min={0.6}
                  max={4.6}
                  step={0.1}
                  value={props.depthScale}
                  onChange={(e) => props.onChangeDepthScale(Number(e.target.value))}
                  className="studio-range w-16"
                />
              </label>

              {/* Walk, VR & SBS 3D Stereo */}
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={props.onToggleFlatGround}
                  aria-pressed={props.flatGround}
                  title="Perspective pinhole unprojection — flattens ground/water into horizontal land"
                  className={`rounded-full px-2.5 py-1 text-[11px] font-medium whitespace-nowrap transition-colors ${
                    props.flatGround
                      ? "bg-white text-[#0b0c10]"
                      : "bg-white/[0.08] text-white/75 hover:bg-white/[0.18] hover:text-white"
                  }`}
                >
                  Flat Land
                </button>
                <button
                  type="button"
                  onClick={props.onToggleFreeWalk}
                  aria-pressed={props.freeWalk}
                  title="Walk inside the scene with full downward look (WASD + Drag)"
                  className={`rounded-full px-2.5 py-1 text-[11px] font-medium whitespace-nowrap transition-colors ${
                    props.freeWalk
                      ? "bg-white text-[#0b0c10]"
                      : "bg-white/[0.08] text-white/75 hover:bg-white/[0.18] hover:text-white"
                  }`}
                >
                  Walk
                </button>
                <button
                  type="button"
                  onClick={props.onToggleSbsStereo}
                  aria-pressed={props.sbsStereo}
                  title="Side-by-Side 3D stereo for AR/VR glasses & Cardboard"
                  className={`rounded-full px-2.5 py-1 text-[11px] font-medium whitespace-nowrap transition-colors ${
                    props.sbsStereo
                      ? "bg-white text-[#0b0c10]"
                      : "bg-white/[0.08] text-white/75 hover:bg-white/[0.18] hover:text-white"
                  }`}
                >
                  SBS 3D
                </button>
                <button
                  type="button"
                  onClick={props.onEnterVR}
                  title="Enter immersive WebXR VR headset mode"
                  className="flex items-center gap-1 rounded-full bg-white/[0.12] px-2.5 py-1 text-[11px] font-medium text-white whitespace-nowrap transition-colors hover:bg-white/[0.22]"
                >
                  <Glasses className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>VR</span>
                </button>
              </div>

              {/* Reset & Snapshot */}
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={props.onResetCamera}
                  aria-label="Recenter spatial view"
                  className="flex h-8 w-8 items-center justify-center rounded-full bg-white/[0.08] text-white/80 transition-colors hover:bg-white/[0.18] hover:text-white"
                >
                  <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  onClick={props.onExportSnapshot}
                  aria-label="Save spatial snapshot PNG"
                  className="flex h-8 w-8 items-center justify-center rounded-full bg-white/[0.08] text-white/80 transition-colors hover:bg-white/[0.18] hover:text-white"
                >
                  <Camera className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Signature Apple Vision Pro window grabber bar / collapse toggle */}
      <button
        type="button"
        onClick={onToggleCollapsed}
        aria-expanded={!collapsed}
        aria-label={collapsed ? "Show controls" : "Hide controls"}
        className="pointer-events-auto group flex items-center gap-1.5 rounded-full px-3 py-1 transition-opacity hover:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/60"
      >
        {collapsed ? (
          <span className="vision-glass-subtle flex items-center gap-1.5 rounded-full px-3 py-1 text-[11px] font-medium text-white/85">
            <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Show Spatial Controls</span>
          </span>
        ) : (
          <span className="flex items-center gap-2">
            <span className="h-1 w-24 rounded-full bg-white/38 transition-all group-hover:w-28 group-hover:bg-white/75" />
            <ChevronDown className="h-3 w-3 text-white/40 group-hover:text-white/80" aria-hidden="true" />
          </span>
        )}
      </button>
    </div>
  );
}
