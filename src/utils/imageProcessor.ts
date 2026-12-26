import type { LoadedPhoto } from "../types/scene";
import { computeDepthNormalRgba } from "./depthMap";

export interface SampledImagePixels {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
}

function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not load image file."));
    img.src = src;
  });
}

function resizeToDataUrl(
  img: HTMLImageElement,
  maxDim: number,
  quality = 0.9,
): string {
  const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
  const w = Math.max(1, Math.round(img.naturalWidth * scale));
  const h = Math.max(1, Math.round(img.naturalHeight * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas 2D context unavailable.");
  ctx.drawImage(img, 0, 0, w, h);
  return canvas.toDataURL("image/jpeg", quality);
}

export async function readPhotoFromFile(file: File): Promise<LoadedPhoto> {
  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await loadHtmlImage(objectUrl);
    const dataUrl = resizeToDataUrl(img, 1400, 0.92);
    const width = img.naturalWidth;
    const height = img.naturalHeight;
    return {
      name: file.name,
      dataUrl,
      mimeType: "image/jpeg",
      width,
      height,
      aspect: width / Math.max(1, height),
      fileSizeBytes: file.size,
    };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export async function readPhotoFromUrl(url: string, name: string): Promise<LoadedPhoto> {
  const img = await loadHtmlImage(url);
  const dataUrl = resizeToDataUrl(img, 1400, 0.92);
  const width = img.naturalWidth;
  const height = img.naturalHeight;
  return {
    name,
    dataUrl,
    mimeType: "image/jpeg",
    width,
    height,
    aspect: width / Math.max(1, height),
  };
}

/**
 * Extracts raw RGBA pixels at a target grid width preserving aspect ratio.
 */
export async function extractSampledPixels(
  dataUrl: string,
  targetWidth = 360,
): Promise<SampledImagePixels> {
  const img = await loadHtmlImage(dataUrl);
  const aspect = img.naturalWidth / Math.max(1, img.naturalHeight);
  const width = Math.max(64, Math.round(targetWidth));
  const height = Math.max(48, Math.round(width / Math.max(0.35, aspect)));

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("Canvas 2D context unavailable.");
  ctx.drawImage(img, 0, 0, width, height);
  const imageData = ctx.getImageData(0, 0, width, height);
  return {
    rgba: imageData.data,
    width,
    height,
  };
}

/**
 * Renders a normalized Float32Array depth map (0..1) to a crisp grayscale PNG data URL.
 */
export function renderDepthToDataUrl(
  depthField: Float32Array,
  width: number,
  height: number,
): string {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";
  const imageData = ctx.createImageData(width, height);
  const out = imageData.data;
  for (let i = 0; i < width * height; i++) {
    const v = Math.max(0, Math.min(255, Math.round((depthField[i] ?? 0) * 255)));
    const p = i * 4;
    out[p] = v;
    out[p + 1] = v;
    out[p + 2] = v;
    out[p + 3] = 255;
  }
  ctx.putImageData(imageData, 0, 0);
  return canvas.toDataURL("image/png");
}

/**
 * Renders a tangent-space normal map PNG data URL so users can inspect fine relief detail.
 */
export function renderNormalsToDataUrl(
  depthField: Float32Array,
  width: number,
  height: number,
  strength = 18.0,
): string {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";
  const rgba = computeDepthNormalRgba(depthField, width, height, strength);
  const imageData = ctx.createImageData(width, height);
  imageData.data.set(rgba);
  ctx.putImageData(imageData, 0, 0);
  return canvas.toDataURL("image/png");
}

export function triggerDataUrlDownload(dataUrl: string, filename: string): void {
  const a = document.createElement("a");
  a.href = dataUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}
