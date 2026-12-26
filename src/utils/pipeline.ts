import type { PipelineStage } from "../types/scene";

export interface StageDefinition {
  id: PipelineStage;
  order: number;
  label: string;
  shortLabel: string;
}

export const PIPELINE_STAGES: StageDefinition[] = [
  { id: "upload", order: 0, label: "Upload JPEG", shortLabel: "Upload" },
  { id: "depth", order: 1, label: "Generate Depth Map", shortLabel: "Depth Map" },
  { id: "positioning", order: 2, label: "Position in 3D", shortLabel: "3D Pixels" },
  { id: "building", order: 3, label: "Build Scene", shortLabel: "Build Scene" },
  { id: "explore", order: 4, label: "Explore", shortLabel: "Explore" },
];

export interface ExplorationBounds {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
}

export function getStageOrder(stage: PipelineStage): number {
  const found = PIPELINE_STAGES.find((s) => s.id === stage);
  return found ? found.order : 0;
}

export function canNavigateToStage(
  target: PipelineStage,
  maxUnlocked: PipelineStage,
): boolean {
  return getStageOrder(target) <= getStageOrder(maxUnlocked);
}

export function advanceMaxStage(
  currentMax: PipelineStage,
  candidate: PipelineStage,
): PipelineStage {
  return getStageOrder(candidate) > getStageOrder(currentMax)
    ? candidate
    : currentMax;
}

export function clampExplorationCamera(
  position: { x: number; y: number; z: number },
  bounds: ExplorationBounds,
): { x: number; y: number; z: number } {
  return {
    x: Math.max(bounds.minX, Math.min(bounds.maxX, position.x)),
    y: Math.max(bounds.minY, Math.min(bounds.maxY, position.y)),
    z: Math.max(bounds.minZ, Math.min(bounds.maxZ, position.z)),
  };
}

export function formatBytes(bytes?: number): string {
  if (!bytes || !Number.isFinite(bytes)) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function isSupportedImageFile(file: { type: string; name: string }): boolean {
  const type = file.type.toLowerCase();
  if (type === "image/jpeg" || type === "image/jpg" || type === "image/png" || type === "image/webp") {
    return true;
  }
  return /\.(jpe?g|png|webp)$/i.test(file.name);
}
