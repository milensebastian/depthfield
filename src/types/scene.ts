export type PipelineStage =
  | "upload"
  | "depth"
  | "positioning"
  | "building"
  | "explore";

export type DepthQuality = "fast" | "high" | "ultra";

export type RenderMode = "mesh" | "points" | "hybrid" | "wireframe";

export type CameraMode = "explore" | "orbit";

export type ImmersionMode = "window" | "immersive";

export type PositioningAngle = "front" | "threeQuarter" | "side";

export interface DepthAnalysisSummary {
  title: string;
  vpX: number;
  vpY: number;
  horizonY: number;
  durationMs: number;
  width: number;
  height: number;
  quality: DepthQuality;
  hasSky: boolean;
}

export interface LoadedPhoto {
  name: string;
  dataUrl: string;
  mimeType: string;
  width: number;
  height: number;
  aspect: number;
  fileSizeBytes?: number;
}

export interface SamplePhotoItem {
  id: string;
  title: string;
  subtitle: string;
  url: string;
}

export interface DepthSettings {
  strength: number;
  contrast: number;
  perspective: number;
  haze: number;
  detail: number;
  invert: boolean;
}

export const DEPTH_QUALITY_WIDTH: Record<DepthQuality, number> = {
  fast: 640,
  high: 1280,
  ultra: 1920,
};

export const SAMPLE_PHOTOS: SamplePhotoItem[] = [
  {
    id: "kyoto-alley",
    title: "Kyoto Lantern Alley",
    subtitle: "Foreground lantern · receding eaves · distant pagoda",
    url: "/src/assets/images/sample_kyoto_alley_1798002661660.jpg",
  },
  {
    id: "alpine-pier",
    title: "Alpine Lake Pier",
    subtitle: "Cedar mooring posts · emerald basin · snow peaks",
    url: "/src/assets/images/sample_alpine_pier_1798002661619.jpg",
  },
  {
    id: "conservatory-hall",
    title: "Victorian Conservatory",
    subtitle: "Terracotta planters · arched glasshouse · domed fountain",
    url: "/src/assets/images/sample_conservatory_hall_1798002662666.jpg",
  },
];
