export interface DetailedDepthOptions {
  perspectiveWeight?: number;
  hazeWeight?: number;
  detailWeight?: number;
}

export interface DetailedDepthResult {
  depth: Float32Array;
  microDetail: Float32Array;
  vpX: number;
  vpY: number;
  horizonY: number;
  hasSky: boolean;
  skyRatio: number;
}

export interface MeshBuildOptions {
  planeWidth: number;
  depthScale: number;
  edgeStretchLimit?: number;
  flatGround?: boolean;
}

/**
 * Shared perspective pinhole unprojection helper.
 *
 * Converts normalized inverse depth (disparity) d in [0, 1] (1 = near, 0 = far)
 * into positive camera-space distance Z = 1 / (a + b * d) and back-projects
 * (u, v) through a pinhole camera. Because a flat horizontal ground/water plane
 * has disparity proportional to (v - v_horizon), multiplying (0.5 - v) * Z
 * cancels out to a nearly constant Y — snapping the sloped 2.5D ramp into flat
 * horizontal land while keeping vertical mountains & fences upright.
 */
function projectPixelToFlatGround(
  u: number,
  v: number,
  d: number,
  aspect: number,
  planeWidth: number,
  depthScale: number,
): [number, number, number] {
  const clampedD = clamp01(d);
  // Keep perspective expansion bounded (zFar/zNear <= ~2.0x) even at max depth
  // slider so the sky never flares into a trapezoid funnel and mountain ridges
  // stay crisp and spike-free while the shore/water remains naturally horizontal.
  const dMin = 0.62;
  const dRange = Math.max(0.24, Math.min(0.68, depthScale * 0.22));
  const zCam = 1.0 / (dMin + clampedD * dRange);
  const zFar = 1.0 / dMin;
  const zNear = 1.0 / (dMin + dRange);
  const zMid = (zFar + zNear) * 0.5;

  const focal = 0.92;
  const scale = planeWidth / Math.max(0.5, (aspect * zMid) / focal);

  const worldX = ((u - 0.5) * aspect * zCam) / focal * scale;
  const worldY = ((0.5 - v) * zCam) / focal * scale;
  const worldZ = (zMid - zCam) * scale * 1.35;
  return [worldX, worldY, worldZ];
}

export interface MeshGeometryData {
  positions: Float32Array;
  uvs: Float32Array;
  indices: Uint32Array;
  edgeFade: Float32Array;
  depths: Float32Array;
  width: number;
  height: number;
}

export interface PointCloudData {
  flatPositions: Float32Array;
  targetPositions: Float32Array;
  colors: Float32Array;
  delays: Float32Array;
  depths: Float32Array;
  pointScales: Float32Array;
  count: number;
}

export interface RGBColor {
  r: number;
  g: number;
  b: number;
}

function clamp01(value: number): number {
  if (value <= 0) return 0;
  if (value >= 1) return 1;
  return value;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(1e-6, edge1 - edge0));
  return t * t * (3 - 2 * t);
}

/**
 * Computes normalized perceptual luminance (0..1) from an RGBA pixel buffer.
 */
export function computeLuminanceMap(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
): Float32Array {
  const total = width * height;
  const luma = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const p = i * 4;
    luma[i] =
      (0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2]) / 255;
  }
  return luma;
}

/**
 * O(N) Box Filter using summed-area tables (integral image) in Float64 precision.
 * Independent of window radius — enables razor-sharp high-res guided filtering in milliseconds.
 */
export function boxFilter(
  src: Float32Array,
  width: number,
  height: number,
  radius: number,
  out?: Float32Array,
): Float32Array {
  const total = width * height;
  const dst = out ?? new Float32Array(total);
  const r = Math.max(1, Math.floor(radius));
  const iw = width + 1;
  const integral = new Float64Array(iw * (height + 1));

  for (let y = 0; y < height; y++) {
    let rowSum = 0;
    const srcOff = y * width;
    const prevOff = y * iw;
    const currOff = (y + 1) * iw;
    for (let x = 0; x < width; x++) {
      rowSum += src[srcOff + x];
      integral[currOff + x + 1] = integral[prevOff + x + 1] + rowSum;
    }
  }

  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - r);
    const y1 = Math.min(height - 1, y + r);
    const topOff = y0 * iw;
    const botOff = (y1 + 1) * iw;
    const hCount = y1 - y0 + 1;
    const dstOff = y * width;

    for (let x = 0; x < width; x++) {
      const x0 = Math.max(0, x - r);
      const x1 = Math.min(width - 1, x + r);
      const area = hCount * (x1 - x0 + 1);
      const sum =
        integral[botOff + x1 + 1] -
        integral[topOff + x1 + 1] -
        integral[botOff + x0] +
        integral[topOff + x0];
      dst[dstOff + x] = sum / area;
    }
  }

  return dst;
}

/**
 * O(N) Edge-Preserving Guided Image Filter (He, Sun & Tang, ECCV 2010).
 * Snaps coarse/multi-cue depth edges cleanly onto true photographic silhouettes
 * without haloing or Gaussian blur.
 */
export function guidedFilter(
  guide: Float32Array,
  input: Float32Array,
  width: number,
  height: number,
  radius: number,
  eps: number,
): Float32Array {
  const total = width * height;
  const meanI = boxFilter(guide, width, height, radius);
  const meanP = boxFilter(input, width, height, radius);

  const ii = new Float32Array(total);
  const ip = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const g = guide[i];
    ii[i] = g * g;
    ip[i] = g * input[i];
  }

  const corrII = boxFilter(ii, width, height, radius);
  const corrIP = boxFilter(ip, width, height, radius);

  const a = new Float32Array(total);
  const b = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const mI = meanI[i];
    const mP = meanP[i];
    const varI = Math.max(0, corrII[i] - mI * mI);
    const covIP = corrIP[i] - mI * mP;
    const ai = covIP / (varI + eps);
    a[i] = ai;
    b[i] = mP - ai * mI;
  }

  const meanA = boxFilter(a, width, height, radius);
  const meanB = boxFilter(b, width, height, radius);

  const out = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    out[i] = meanA[i] * guide[i] + meanB[i];
  }
  return out;
}

/**
 * Computes the Dark Channel Prior (He et al. 2010) minimum RGB map using a fast
 * separable sliding-window minimum (Van Herk style direct window on small radius).
 * Low dark-channel values indicate crisp foreground surfaces; elevated values reveal
 * atmospheric haze / distant scenery / sky.
 */
export function computeDarkChannel(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  radius: number,
): Float32Array {
  const total = width * height;
  const minRgb = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const p = i * 4;
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];
    const m = r < g ? (r < b ? r : b) : g < b ? g : b;
    minRgb[i] = m / 255;
  }

  const r = Math.max(1, Math.min(6, Math.floor(radius)));
  const horiz = new Float32Array(total);
  for (let y = 0; y < height; y++) {
    const off = y * width;
    for (let x = 0; x < width; x++) {
      let minV = 1.0;
      const x0 = Math.max(0, x - r);
      const x1 = Math.min(width - 1, x + r);
      for (let nx = x0; nx <= x1; nx++) {
        const v = minRgb[off + nx];
        if (v < minV) minV = v;
      }
      horiz[off + x] = minV;
    }
  }

  const out = new Float32Array(total);
  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - r);
    const y1 = Math.min(height - 1, y + r);
    for (let x = 0; x < width; x++) {
      let minV = 1.0;
      for (let ny = y0; ny <= y1; ny++) {
        const v = horiz[ny * width + x];
        if (v < minV) minV = v;
      }
      out[y * width + x] = minV;
    }
  }
  return out;
}

/**
 * Estimates the dominant perspective vanishing point (vpX, vpY in [0..1])
 * by voting along strong diagonal edge lines computed with Sobel gradients.
 */
export function detectVanishingPoint(
  luma: Float32Array,
  width: number,
  height: number,
): { vpX: number; vpY: number; horizonY: number } {
  const binsX = 24;
  const binsY = 18;
  const votes = new Float32Array(binsX * binsY);

  const step = Math.max(2, Math.floor(Math.min(width, height) / 72));
  let totalWeight = 0;

  for (let y = step; y < height - step; y += step) {
    const v = y / Math.max(1, height - 1);
    for (let x = step; x < width - step; x += step) {
      const idx = y * width + x;
      const gx = luma[idx + 1] - luma[idx - 1];
      const gy = luma[idx + width] - luma[idx - width];
      const mag = Math.hypot(gx, gy);
      if (mag < 0.055) continue;

      // Focus on perspective diagonals (skip near-pure horizontal/vertical edges)
      const ax = Math.abs(gx);
      const ay = Math.abs(gy);
      const ratio = Math.min(ax, ay) / Math.max(ax, ay, 1e-5);
      if (ratio < 0.16) continue;

      const u = x / Math.max(1, width - 1);
      // Edge tangent vector is perpendicular to gradient: (-gy, gx)
      const tx = -gy / mag;
      const ty = gx / mag;

      // Cast sparse line samples toward image interior
      for (let t = -0.85; t <= 0.85; t += 0.14) {
        if (Math.abs(t) < 0.08) continue;
        const px = u + tx * t;
        const py = v + ty * t;
        if (px < 0.12 || px > 0.88 || py < 0.15 || py > 0.78) continue;

        const bx = Math.min(binsX - 1, Math.floor(px * binsX));
        const by = Math.min(binsY - 1, Math.floor(py * binsY));
        votes[by * binsX + bx] += mag * ratio;
        totalWeight += mag * ratio;
      }
    }
  }

  if (totalWeight < 1.0) {
    return { vpX: 0.5, vpY: 0.46, horizonY: 0.46 };
  }

  let bestScore = -1;
  let bestBx = binsX / 2;
  let bestBy = binsY * 0.46;
  // Center-weighted mild prior keeps arbitrary textures from snapping to corners
  for (let by = 2; by < binsY - 2; by++) {
    const py = (by + 0.5) / binsY;
    for (let bx = 2; bx < binsX - 2; bx++) {
      const px = (bx + 0.5) / binsX;
      const distCenter = Math.hypot((px - 0.5) * 1.1, (py - 0.46) * 1.3);
      const prior = 1.0 / (1.0 + distCenter * distCenter * 0.9);
      // 3x3 smoothed vote neighborhood
      let sum = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          sum += votes[(by + dy) * binsX + (bx + dx)];
        }
      }
      const score = sum * prior;
      if (score > bestScore) {
        bestScore = score;
        bestBx = bx + 0.5;
        bestBy = by + 0.5;
      }
    }
  }

  const vpX = Math.max(0.22, Math.min(0.78, bestBx / binsX));
  const vpY = Math.max(0.24, Math.min(0.68, bestBy / binsY));
  return { vpX, vpY, horizonY: vpY };
}

/**
 * Computes a connected sky / bright ceiling probability mask seeded strictly
 * from the upper boundary so foreground water reflections or bright pavement
 * are never misclassified as sky.
 */
export function computeSkyMask(
  rgba: Uint8Array | Uint8ClampedArray,
  luma: Float32Array,
  gradMag: Float32Array,
  width: number,
  height: number,
  horizonY: number,
): { mask: Float32Array; skyRatio: number } {
  const total = width * height;
  const visited = new Uint8Array(total);
  const candidate = new Uint8Array(total);
  const mask = new Float32Array(total);
  const maxRow = Math.min(height - 2, Math.floor(height * Math.min(0.72, horizonY + 0.14)));

  // Mark pixels eligible to belong to open sky/glass ceiling
  for (let y = 0; y <= maxRow; y++) {
    const v = y / Math.max(1, height - 1);
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const p = idx * 4;
      const r = rgba[p] / 255;
      const g = rgba[p + 1] / 255;
      const b = rgba[p + 2] / 255;
      const l = luma[idx];
      const sat = Math.max(r, g, b) - Math.min(r, g, b);
      const gm = gradMag[idx];

      // Sky is bright & low-gradient (or cool blue/cyan tint even with soft clouds)
      const isBrightCalm = l > 0.54 && gm < 0.095 && (sat < 0.45 || b > r + 0.04);
      const isBlueSky = b > 0.46 && b >= r * 1.06 && l > 0.34 && gm < 0.12;
      if ((isBrightCalm || isBlueSky) && v < horizonY + 0.14) {
        candidate[idx] = 1;
      }
    }
  }

  // BFS flood fill from top edge so only truly connected sky regions are selected
  const queue = new Int32Array(total);
  let head = 0;
  let tail = 0;
  for (let x = 0; x < width; x++) {
    if (candidate[x]) {
      visited[x] = 1;
      queue[tail++] = x;
    }
  }

  let skyCount = 0;
  while (head < tail) {
    const idx = queue[head++];
    skyCount++;
    const x = idx % width;
    const y = (idx - x) / width;
    const v = y / Math.max(1, height - 1);
    mask[idx] = 1.0 - smoothstep(horizonY - 0.05, horizonY + 0.12, v) * 0.4;

    if (x > 0 && candidate[idx - 1] && !visited[idx - 1]) {
      visited[idx - 1] = 1;
      queue[tail++] = idx - 1;
    }
    if (x < width - 1 && candidate[idx + 1] && !visited[idx + 1]) {
      visited[idx + 1] = 1;
      queue[tail++] = idx + 1;
    }
    if (y > 0 && candidate[idx - width] && !visited[idx - width]) {
      visited[idx - width] = 1;
      queue[tail++] = idx - width;
    }
    if (y < maxRow && candidate[idx + width] && !visited[idx + width]) {
      visited[idx + width] = 1;
      queue[tail++] = idx + width;
    }
  }

  return {
    mask,
    skyRatio: skyCount / Math.max(1, total),
  };
}

/**
 * Computes multi-scale Laplacian focus/texture sharpness energy (Depth-from-Defocus).
 */
function computeFocusMap(
  luma: Float32Array,
  width: number,
  height: number,
): Float32Array {
  const total = width * height;
  const fine = new Float32Array(total);
  const mid = new Float32Array(total);

  for (let y = 1; y < height - 1; y++) {
    const off = y * width;
    for (let x = 1; x < width - 1; x++) {
      const idx = off + x;
      const lap =
        Math.abs(
          4 * luma[idx] -
            luma[idx - 1] -
            luma[idx + 1] -
            luma[idx - width] -
            luma[idx + width],
        );
      fine[idx] = lap;
    }
  }

  for (let y = 2; y < height - 2; y++) {
    const off = y * width;
    for (let x = 2; x < width - 2; x++) {
      const idx = off + x;
      const lap2 =
        Math.abs(
          4 * luma[idx] -
            luma[idx - 2] -
            luma[idx + 2] -
            luma[idx - width * 2] -
            luma[idx + width * 2],
        );
      mid[idx] = lap2;
    }
  }

  const combined = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    combined[i] = Math.min(1, fine[i] * 1.45 + mid[i] * 0.95);
  }
  return boxFilter(combined, width, height, Math.max(2, Math.round(width / 80)));
}

/**
 * Robust percentile normalization (pLow..pHigh -> 0..1) so the full dynamic
 * depth range is always utilized without outlier clipping.
 */
function normalizeFieldPercentile(
  field: Float32Array,
  lowPct = 0.015,
  highPct = 0.985,
): Float32Array {
  const step = Math.max(1, Math.floor(field.length / 4096));
  const samples: number[] = [];
  for (let i = 0; i < field.length; i += step) {
    samples.push(field[i]);
  }
  samples.sort((a, b) => a - b);
  const pLow = samples[Math.floor(samples.length * lowPct)] ?? 0;
  const pHigh = samples[Math.floor(samples.length * highPct)] ?? 1;
  const span = Math.max(0.02, pHigh - pLow);

  const out = new Float32Array(field.length);
  for (let i = 0; i < field.length; i++) {
    out[i] = clamp01((field[i] - pLow) / span);
  }
  return out;
}

/**
 * Fast O(N) edge-stopped vertical & horizontal geodesic propagation in RGB space.
 * Models the real-world Photo Pop-up prior: a vertical object standing on the ground
 * (stone lantern, mooring post, wooden facade, tree trunk) inherits its base contact
 * depth upward until stopped by a real RGB/gradient silhouette boundary (roof eave,
 * bright water shoreline, open sky).
 */
export function propagateVerticalDepth(
  rgba: Uint8Array | Uint8ClampedArray,
  skyMask: Float32Array,
  gradMag: Float32Array,
  seedDepth: Float32Array,
  width: number,
  height: number,
  horizonY: number,
  corridorFactor: number,
): Float32Array {
  const total = width * height;
  const out = new Float32Array(seedDepth);

  // Stronger vertical carry in enclosed corridors/alleys, gentler in wide-open vistas
  const baseCarry = 0.76 + corridorFactor * 0.14;
  // Color affinity scale (smaller = stops harder at subtle edges like pine vs water/sky)
  const invColorVar = 1.0 / (0.011 + 0.004 * corridorFactor);

  // Pass 1: Bottom-to-top propagation (carries floor/base depth UP tall vertical objects)
  for (let y = height - 2; y >= 0; y--) {
    const v = y / Math.max(1, height - 1);
    const rowOff = y * width;
    const belowOff = (y + 1) * width;
    for (let x = 0; x < width; x++) {
      const idx = rowOff + x;
      if (skyMask[idx] > 0.35) continue;

      const idxB = belowOff + x;
      // Never propagate UP across a sky gap or extreme horizon gradient cliff
      if (skyMask[idxB] > 0.35) continue;

      const p = idx * 4;
      const pB = idxB * 4;
      const dr = (rgba[p] - rgba[pB]) / 255;
      const dg = (rgba[p + 1] - rgba[pB + 1]) / 255;
      const db = (rgba[p + 2] - rgba[pB + 2]) / 255;
      const colorDistSq = dr * dr + dg * dg + db * db;
      const edge = Math.max(gradMag[idx], gradMag[idxB]);

      // Strong barrier across sharp horizontal silhouettes (waterline, eaves, peak ridges)
      const edgeStop = Math.exp(-colorDistSq * invColorVar - edge * edge * 58.0);
      // Allow upward carry slightly stronger on lower/foreground structures
      const carry = baseCarry * edgeStop * (v > horizonY - 0.12 ? 1.0 : 0.94);

      const propagated = out[idxB] * carry + out[idx] * (1 - carry);
      // Only raise depth upward (objects stand ON the floor/deck closer than the sky behind)
      if (propagated > out[idx]) {
        out[idx] = out[idx] * 0.22 + propagated * 0.78;
      }
    }
  }

  // Pass 2: Multi-directional edge-aware lateral consolidation (unifies roofs, lantern caps, posts)
  const lateralSigma = 1.0 / 0.012;
  for (let pass = 0; pass < 2; pass++) {
    // Left -> Right
    for (let y = 0; y < height; y++) {
      const rowOff = y * width;
      for (let x = 1; x < width; x++) {
        const idx = rowOff + x;
        if (skyMask[idx] > 0.4) continue;
        const idxL = idx - 1;
        if (skyMask[idxL] > 0.4) continue;
        const p = idx * 4;
        const pL = idxL * 4;
        const dr = (rgba[p] - rgba[pL]) / 255;
        const dg = (rgba[p + 1] - rgba[pL + 1]) / 255;
        const db = (rgba[p + 2] - rgba[pL + 2]) / 255;
        const w = 0.42 * Math.exp(-(dr * dr + dg * dg + db * db) * lateralSigma - gradMag[idx] * gradMag[idx] * 40.0);
        out[idx] = out[idx] * (1 - w) + out[idxL] * w;
      }
    }
    // Right -> Left
    for (let y = 0; y < height; y++) {
      const rowOff = y * width;
      for (let x = width - 2; x >= 0; x--) {
        const idx = rowOff + x;
        if (skyMask[idx] > 0.4) continue;
        const idxR = idx + 1;
        if (skyMask[idxR] > 0.4) continue;
        const p = idx * 4;
        const pR = idxR * 4;
        const dr = (rgba[p] - rgba[pR]) / 255;
        const dg = (rgba[p + 1] - rgba[pR + 1]) / 255;
        const db = (rgba[p + 2] - rgba[pR + 2]) / 255;
        const w = 0.42 * Math.exp(-(dr * dr + dg * dg + db * db) * lateralSigma - gradMag[idx] * gradMag[idx] * 40.0);
        out[idx] = out[idx] * (1 - w) + out[idxR] * w;
      }
    }
  }

  return out;
}

/**
 * O(N) RGB Domain Transform Edge-Preserving Filter (Gastal & Oliveira, SIGGRAPH 2011).
 * Up to 5× faster than 2D bilateral filtering while locking depth edges razor-sharp
 * onto true RGB silhouettes (even iso-luminant color boundaries like leaves vs wood).
 */
function domainTransformRefine(
  rgba: Uint8Array | Uint8ClampedArray,
  depth: Float32Array,
  width: number,
  height: number,
  sigmaS: number,
  sigmaR: number,
): Float32Array {
  const out = new Float32Array(depth);
  const ratio = sigmaS / Math.max(0.01, sigmaR);
  const invSigmaH = 1.0 / Math.max(0.5, sigmaS);
  const aBase = Math.exp(-Math.SQRT2 * invSigmaH);

  // Horizontal L->R & R->L recursive pass
  for (let y = 0; y < height; y++) {
    const off = y * width;
    for (let x = 1; x < width; x++) {
      const idx = off + x;
      const p = idx * 4;
      const pL = p - 4;
      const dC =
        (Math.abs(rgba[p] - rgba[pL]) +
          Math.abs(rgba[p + 1] - rgba[pL + 1]) +
          Math.abs(rgba[p + 2] - rgba[pL + 2])) /
        765;
      const dist = 1 + ratio * dC;
      const w = Math.pow(aBase, dist);
      out[idx] = out[idx] + w * (out[idx - 1] - out[idx]);
    }
    for (let x = width - 2; x >= 0; x--) {
      const idx = off + x;
      const p = idx * 4;
      const pR = p + 4;
      const dC =
        (Math.abs(rgba[p] - rgba[pR]) +
          Math.abs(rgba[p + 1] - rgba[pR + 1]) +
          Math.abs(rgba[p + 2] - rgba[pR + 2])) /
        765;
      const dist = 1 + ratio * dC;
      const w = Math.pow(aBase, dist);
      out[idx] = out[idx] + w * (out[idx + 1] - out[idx]);
    }
  }

  // Vertical T->B & B->T recursive pass
  const strideBytes = width * 4;
  for (let x = 0; x < width; x++) {
    for (let y = 1; y < height; y++) {
      const idx = y * width + x;
      const p = idx * 4;
      const pU = p - strideBytes;
      const dC =
        (Math.abs(rgba[p] - rgba[pU]) +
          Math.abs(rgba[p + 1] - rgba[pU + 1]) +
          Math.abs(rgba[p + 2] - rgba[pU + 2])) /
        765;
      const dist = 1 + ratio * dC;
      const w = Math.pow(aBase, dist);
      out[idx] = out[idx] + w * (out[idx - width] - out[idx]);
    }
    for (let y = height - 2; y >= 0; y--) {
      const idx = y * width + x;
      const p = idx * 4;
      const pD = p + strideBytes;
      const dC =
        (Math.abs(rgba[p] - rgba[pD]) +
          Math.abs(rgba[p + 1] - rgba[pD + 1]) +
          Math.abs(rgba[p + 2] - rgba[pD + 2])) /
        765;
      const dist = 1 + ratio * dC;
      const w = Math.pow(aBase, dist);
      out[idx] = out[idx] + w * (out[idx + width] - out[idx]);
    }
  }

  return out;
}

/**
 * High-detail, blazing-fast, 100% deterministic classical CV depth engine (NO AI).
 * Pipeline:
 *  1. Structure-tensor vanishing point & horizon detection
 *  2. Connected top-seeded sky segmentation + automatic Open-Landscape vs Corridor detection
 *  3. Physically faithful Box-Corridor (upright side walls + linear-1/z floor) geometric prior
 *  4. O(N) Edge-Stopped Bottom-Up Vertical RGB Propagation (Photo Pop-up)
 *     so tall foreground lanterns, mooring posts, and facades rise vertically instead of bending back
 *  5. Atmospheric haze (DCP far-plane pull) + multi-scale focus sharpness energy
 *  6. Two-stage O(N) Guided Image Filter + RGB Joint Bilateral edge snap
 *  7. Fine surface micro-relief detail layer for crisp cobblestone, wood, and carving sculpting
 */
export function estimateDetailedDepth(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  options: DetailedDepthOptions = {},
): DetailedDepthResult {
  const total = width * height;
  const luma = computeLuminanceMap(rgba, width, height);

  // Multi-scale gradient magnitude (combines crisp 1px edges and soft 2px silhouettes)
  const gradMag = new Float32Array(total);
  for (let y = 1; y < height - 1; y++) {
    const off = y * width;
    for (let x = 1; x < width - 1; x++) {
      const idx = off + x;
      const p = idx * 4;
      const gxL = luma[idx + 1] - luma[idx - 1];
      const gyL = luma[idx + width] - luma[idx - width];
      // Include RGB chroma gradient so iso-luminant color boundaries still stop propagation
      const gxR = (rgba[p + 4] - rgba[p - 4]) / 255;
      const gxG = (rgba[p + 5] - rgba[p - 3]) / 255;
      const gxB = (rgba[p + 6] - rgba[p - 2]) / 255;
      const gyR = (rgba[p + width * 4] - rgba[p - width * 4]) / 255;
      const gyG = (rgba[p + width * 4 + 1] - rgba[p - width * 4 + 1]) / 255;
      const gyB = (rgba[p + width * 4 + 2] - rgba[p - width * 4 + 2]) / 255;
      const lumaMag = Math.hypot(gxL, gyL);
      const chromaMag = Math.hypot(gxR, gxG, gxB, gyR, gyG, gyB) * 0.58;
      gradMag[idx] = Math.max(lumaMag, chromaMag);
    }
  }

  // Cue 1: Perspective vanishing point & horizon detection
  const { vpX, vpY, horizonY } = detectVanishingPoint(luma, width, height);

  // Cue 2: Connected sky segmentation
  const { mask: skyMask, skyRatio } = computeSkyMask(
    rgba,
    luma,
    gradMag,
    width,
    height,
    horizonY,
  );
  const hasSky = skyRatio > 0.03;

  // Classify scene geometry: Open Landscape (sky spans wide across upper corners)
  // vs Enclosed Corridor / Architecture (tall solid facades/arches flank upper corners)
  let topCornerSky = 0;
  let topCornerTotal = 0;
  const cornerH = Math.max(4, Math.floor(height * 0.22));
  const cornerW = Math.max(4, Math.floor(width * 0.24));
  for (let y = 0; y < cornerH; y++) {
    const off = y * width;
    for (let x = 0; x < cornerW; x++) {
      topCornerSky += skyMask[off + x] + skyMask[off + (width - 1 - x)];
      topCornerTotal += 2;
    }
  }
  const skyCornerFraction = topCornerSky / Math.max(1, topCornerTotal);
  // corridorFactor -> 1.0 for Kyoto alley / conservatory; -> 0.0 for wide open Alpine Lake
  const corridorFactor = clamp01(1.0 - smoothstep(0.18, 0.72, skyCornerFraction));

  // Cue 3: Dark Channel Prior (atmospheric haze far-plane cue)
  const dcpRadius = Math.max(2, Math.min(5, Math.round(width / 100)));
  const darkChannel = computeDarkChannel(rgba, width, height, dcpRadius);
  const refinedDcp = guidedFilter(
    luma,
    darkChannel,
    width,
    height,
    Math.max(4, Math.round(width / 44)),
    0.0028,
  );
  const normDcp = normalizeFieldPercentile(refinedDcp, 0.04, 0.96);

  // Cue 4: Multi-scale focus / texture sharpness energy
  const focusMap = computeFocusMap(luma, width, height);
  const normFocus = normalizeFieldPercentile(focusMap, 0.06, 0.96);

  // Cue 5: High-frequency surface micro-detail layer (carvings, cobblestones, wood grain, foliage)
  const localMeanLuma = boxFilter(luma, width, height, Math.max(2, Math.round(width / 104)));
  const microDetail = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const diff = (luma[i] - localMeanLuma[i]) * 2.4;
    microDetail[i] = Math.max(-0.35, Math.min(0.35, diff));
  }

  // Cue 6: Detect tall vertical solid columns flanking the view (walls, trees, arches)
  const colSolidSpan = new Float32Array(width);
  for (let x = 0; x < width; x++) {
    let solidTop = height;
    let nonSkyCount = 0;
    for (let y = 0; y < height; y += 2) {
      const idx = y * width + x;
      if (skyMask[idx] < 0.35) {
        if (y < solidTop) solidTop = y;
        nonSkyCount++;
      }
    }
    const tallFrac = clamp01(1.0 - solidTop / (height * 0.55));
    const fillFrac = clamp01((nonSkyCount * 2) / Math.max(1, height * 0.85));
    colSolidSpan[x] = tallFrac * fillFrac;
  }
  // Smooth column support slightly across x
  const smoothColSupport = new Float32Array(width);
  const colR = Math.max(2, Math.floor(width * 0.025));
  for (let x = 0; x < width; x++) {
    let s = 0;
    let c = 0;
    for (let k = Math.max(0, x - colR); k <= Math.min(width - 1, x + colR); k++) {
      s += colSolidSpan[k];
      c++;
    }
    smoothColSupport[x] = s / Math.max(1, c);
  }

  const pWeight = options.perspectiveWeight ?? 0.72;
  const hWeight = options.hazeWeight ?? 0.55;
  const dWeight = options.detailWeight ?? 0.22;

  // Stage 2: Build physically grounded seed geometry (Box-Corridor for architecture + Ground-Plane for landscapes)
  const seedDepth = new Float32Array(total);
  for (let y = 0; y < height; y++) {
    const v = height > 1 ? y / (height - 1) : 0.5;
    // Physically linear 1/z perspective ground depth below horizon
    const floorT = v <= horizonY ? 0 : clamp01((v - horizonY) / Math.max(0.18, 1.0 - horizonY));
    const groundD = Math.pow(floorT, 0.92);

    for (let x = 0; x < width; x++) {
      const u = width > 1 ? x / (width - 1) : 0.5;
      const idx = y * width + x;
      const p = idx * 4;
      const sky = skyMask[idx];

      // Box-Corridor side wall plane: depth depends primarily on |u - vpX| (KEEPS WALLS UPRIGHT!)
      const wallU = Math.abs(u - vpX) / Math.max(0.28, u < vpX ? vpX : 1 - vpX);
      const sideWallD = clamp01(Math.pow(wallU, 1.15)) * (0.28 + 0.72 * smoothColSupport[x]);

      // In enclosed alleys/interiors, combine upright side walls with receding floor
      const corridorEnv = Math.max(groundD * 0.96, sideWallD * 0.94);
      // In open landscapes, keep horizon ground ramp dominant so distant treelines stay back
      const landscapeEnv = Math.max(
        groundD * 0.96,
        sideWallD * 0.16 * smoothstep(horizonY - 0.05, 0.92, v),
      );
      const geoD = landscapeEnv * (1 - corridorFactor) + corridorEnv * corridorFactor;

      const r = rgba[p] / 255;
      const g = rgba[p + 1] / 255;
      const b = rgba[p + 2] / 255;
      const sat = Math.max(r, g, b) - Math.min(r, g, b);

      // Aerial haze pushback (desaturated / cool / bright high-DCP regions recede smoothly)
      const coolBias = clamp01((b - r) * 1.15 + 0.25);
      const hazeRecede =
        normDcp[idx] * (0.22 + 0.78 * (1 - groundD * 0.72)) * (0.65 + 0.35 * (1 - corridorFactor));
      const aerialFade = (1 - sat * 0.65) * coolBias * (1 - geoD * 0.7);

      // Mild warmth/focus boost brings textured foreground wood/stone/lanterns forward cleanly
      const warmth = clamp01((r - b) * 0.6 + 0.45);
      const localRelief =
        normFocus[idx] * (0.14 + 0.28 * geoD) +
        (sat * 0.18 + warmth * 0.08) * (0.25 + 0.75 * geoD);

      let d =
        geoD * (0.52 + 0.28 * pWeight) +
        localRelief * 0.36 -
        hazeRecede * (0.10 + 0.18 * hWeight) -
        aerialFade * (0.05 + 0.10 * hWeight);

      // Keep every non-sky physical surface cleanly separated in front of the sky plane
      // (distant snow peaks ~0.18, treeline ~0.28, midground ~0.48, walls/posts ~0.78, near floor ~0.96)
      if (sky < 0.35) {
        const solidLift = 0.20 + (1 - hazeRecede) * 0.09;
        d = solidLift + clamp01(d) * (1 - solidLift);
      } else {
        const skyTarget = 0.01 + (1 - v) * 0.015;
        d = d * (1 - sky * 0.96) + skyTarget * (sky * 0.96);
      }

      seedDepth[idx] = clamp01(d);
    }
  }

  // Stage 3: Edge-Stopped Bottom-Up RGB Vertical Propagation (Photo Pop-up)
  const propagated = propagateVerticalDepth(
    rgba,
    skyMask,
    gradMag,
    seedDepth,
    width,
    height,
    horizonY,
    corridorFactor,
  );

  // Blend geometric anchor with propagated vertical objects (prevents runaway bleed)
  const fused = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const sky = skyMask[i];
    let d = seedDepth[i] * 0.30 + propagated[i] * 0.70;
    if (sky > 0.05) {
      d *= 1 - sky * 0.95;
    }
    fused[i] = d;
  }

  // Stage 4: Two-Stage O(N) Edge-Preserving Guided Image Filter
  const coarseRadius = Math.max(7, Math.round(width / 32));
  const stageA = guidedFilter(luma, fused, width, height, coarseRadius, 0.006);

  const fineRadius = Math.max(3, Math.round(width / 96));
  const stageB = guidedFilter(luma, stageA, width, height, fineRadius, 0.0012);

  // Stage 5: O(N) RGB Domain Transform edge snap (locks iso-luminant color boundaries fast!)
  const snapped = domainTransformRefine(
    rgba,
    stageB,
    width,
    height,
    Math.max(4, width / 48),
    0.085,
  );

  // Re-normalize cleanly to full dynamic range with crisp sky-to-horizon separation
  const normBase = normalizeFieldPercentile(snapped, 0.01, 0.99);
  const finalRaw = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const sky = skyMask[i];
    const skyAtten = 1 - sky * 0.96;
    const base = sky > 0.55 ? normBase[i] * 0.05 : normBase[i] * 0.95;
    finalRaw[i] = base + microDetail[i] * (0.16 * dWeight * 3.0) * skyAtten;
  }

  const depth = normalizeFieldPercentile(finalRaw, 0.004, 0.997);
  return {
    depth,
    microDetail,
    vpX,
    vpY,
    horizonY,
    hasSky,
    skyRatio,
  };
}

/**
 * Legacy-compatible helper for direct callers & tests: runs the full multi-cue engine.
 */
export function estimateLocalDepth(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
): Float32Array {
  return estimateDetailedDepth(rgba, width, height).depth;
}

/**
 * Applies user-facing strength, contrast, micro-detail, and inversion adjustments.
 */
export function applyDepthAdjustments(
  baseDepth: Float32Array,
  strength: number,
  contrast: number,
  invert: boolean,
  microDetail?: Float32Array | null,
  detailWeight = 0,
): Float32Array {
  const out = new Float32Array(baseDepth.length);
  const safeContrast = Math.max(0.4, Math.min(2.4, contrast));
  const safeStrength = Math.max(0.35, Math.min(2.4, strength));
  const useDetail = microDetail && microDetail.length === baseDepth.length && detailWeight > 0;

  for (let i = 0; i < baseDepth.length; i++) {
    let d = baseDepth[i];
    if (useDetail) {
      d += microDetail[i] * detailWeight * 0.24;
    }
    if (invert) d = 1 - d;
    d = clamp01((d - 0.5) * safeContrast + 0.5);
    d = clamp01(Math.pow(d, 1 / Math.max(0.55, Math.min(1.5, safeStrength))));
    out[i] = d;
  }
  return out;
}

/**
 * Generates an RGB tangent-space normal map buffer (RGBA bytes) from a depth field
 * so users can inspect crisp surface detail & geometry edges directly.
 */
export function computeDepthNormalRgba(
  depthField: Float32Array,
  width: number,
  height: number,
  strength = 18.0,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    const yU = Math.max(0, y - 1);
    const yD = Math.min(height - 1, y + 1);
    for (let x = 0; x < width; x++) {
      const xL = Math.max(0, x - 1);
      const xR = Math.min(width - 1, x + 1);
      const dx = (depthField[y * width + xR] - depthField[y * width + xL]) * strength;
      const dy = (depthField[yD * width + x] - depthField[yU * width + x]) * strength;
      const nx = -dx;
      const ny = dy;
      const nz = 1.0;
      const len = Math.hypot(nx, ny, nz) || 1;
      const p = (y * width + x) * 4;
      out[p] = Math.round(((nx / len) * 0.5 + 0.5) * 255);
      out[p + 1] = Math.round(((ny / len) * 0.5 + 0.5) * 255);
      out[p + 2] = Math.round(((nz / len) * 0.5 + 0.5) * 255);
      out[p + 3] = 255;
    }
  }
  return out;
}

/**
 * Samples the photograph upper border to pick a harmonious muted darkroom backdrop color.
 */
export function computeDominantEdgeColor(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
): RGBColor {
  let rSum = 0;
  let gSum = 0;
  let bSum = 0;
  let count = 0;

  const sampleBand = Math.max(1, Math.floor(height * 0.14));
  const stepX = Math.max(1, Math.floor(width / 32));
  for (let y = 0; y < sampleBand; y += Math.max(1, Math.floor(sampleBand / 4))) {
    for (let x = 0; x < width; x += stepX) {
      const p = (y * width + x) * 4;
      rSum += rgba[p];
      gSum += rgba[p + 1];
      bSum += rgba[p + 2];
      count++;
    }
  }

  if (count === 0) {
    return { r: 14, g: 15, b: 18 };
  }

  const scale = 0.16;
  return {
    r: Math.round(9 + (rSum / count) * scale),
    g: Math.round(10 + (gSum / count) * scale),
    b: Math.round(13 + (bSum / count) * scale),
  };
}

/**
 * Downsamples a high-res depth field cleanly for mesh vertex displacement
 * while preserving the full high-res depth/color textures for pixel-level detail.
 */
export function downsampleDepthField(
  depthField: Float32Array,
  srcWidth: number,
  srcHeight: number,
  targetWidth: number,
): { field: Float32Array; width: number; height: number } {
  if (srcWidth <= targetWidth) {
    return { field: depthField, width: srcWidth, height: srcHeight };
  }
  const aspect = srcWidth / Math.max(1, srcHeight);
  const dstWidth = Math.max(32, Math.round(targetWidth));
  const dstHeight = Math.max(24, Math.round(dstWidth / Math.max(0.35, aspect)));
  const field = new Float32Array(dstWidth * dstHeight);

  for (let y = 0; y < dstHeight; y++) {
    const sy = (y / Math.max(1, dstHeight - 1)) * (srcHeight - 1);
    const y0 = Math.floor(sy);
    const y1 = Math.min(srcHeight - 1, y0 + 1);
    const fy = sy - y0;
    for (let x = 0; x < dstWidth; x++) {
      const sx = (x / Math.max(1, dstWidth - 1)) * (srcWidth - 1);
      const x0 = Math.floor(sx);
      const x1 = Math.min(srcWidth - 1, x0 + 1);
      const fx = sx - x0;

      const v00 = depthField[y0 * srcWidth + x0];
      const v10 = depthField[y0 * srcWidth + x1];
      const v01 = depthField[y1 * srcWidth + x0];
      const v11 = depthField[y1 * srcWidth + x1];
      const top = v00 + (v10 - v00) * fx;
      const bot = v01 + (v11 - v01) * fx;
      field[y * dstWidth + x] = top + (bot - top) * fy;
    }
  }
  return { field, width: dstWidth, height: dstHeight };
}

/**
 * Gently smooths high-frequency brightness spikes out of a depth field before 3D mesh
 * vertex displacement so straight wooden beams, stone lanterns, and cobblestone floors
 * stay architecturally solid instead of rippling like melted wax — while keeping real
 * silhouette boundaries crisp.
 */
export function smoothMeshDepthField(
  depthField: Float32Array,
  width: number,
  height: number,
): Float32Array {
  const total = width * height;
  // Pass 1: edge-stopped bilateral-like depth-domain smoothing (removes ±0.08 paint spikes
  // while preserving large architectural jumps between walls, floor, and sky)
  const temp = new Float32Array(total);
  const src = depthField;
  const inv2SigmaD = 1.0 / (2 * 0.11 * 0.11);

  for (let y = 0; y < height; y++) {
    const off = y * width;
    for (let x = 0; x < width; x++) {
      const idx = off + x;
      const d0 = src[idx];
      let sum = d0 * 1.4;
      let wSum = 1.4;

      const x0 = Math.max(0, x - 2);
      const x1 = Math.min(width - 1, x + 2);
      for (let nx = x0; nx <= x1; nx++) {
        if (nx === x) continue;
        const dn = src[off + nx];
        const diff = dn - d0;
        const w = Math.exp(-(diff * diff) * inv2SigmaD);
        sum += dn * w;
        wSum += w;
      }
      temp[idx] = sum / wSum;
    }
  }

  const out = new Float32Array(total);
  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - 2);
    const y1 = Math.min(height - 1, y + 2);
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const d0 = temp[idx];
      let sum = d0 * 1.4;
      let wSum = 1.4;
      for (let ny = y0; ny <= y1; ny++) {
        if (ny === y) continue;
        const dn = temp[ny * width + x];
        const diff = dn - d0;
        const w = Math.exp(-(diff * diff) * inv2SigmaD);
        sum += dn * w;
        wSum += w;
      }
      out[idx] = sum / wSum;
    }
  }

  // Pass 2: fast small box-blend on flat regions only (keeps large jumps razor-sharp)
  const blur = boxFilter(out, width, height, Math.max(2, Math.round(width / 110)));
  for (let i = 0; i < total; i++) {
    const diff = Math.abs(blur[i] - out[i]);
    const blend = diff < 0.08 ? 0.52 * (1 - diff / 0.08) : 0;
    out[i] = out[i] * (1 - blend) + blur[i] * blend;
  }

  return out;
}

/**
 * Builds indexed 3D relief mesh buffers with edge-fade discontinuity attenuation.
 */
export function buildDepthMeshGeometryData(
  width: number,
  height: number,
  depthField: Float32Array,
  options: MeshBuildOptions,
): MeshGeometryData {
  const aspect = width / Math.max(1, height);
  const planeWidth = options.planeWidth;
  const planeHeight = planeWidth / Math.max(0.25, aspect);
  const depthScale = options.depthScale;
  const stretchLimit = options.edgeStretchLimit ?? 0.22;
  const flatGround = Boolean(options.flatGround);

  const count = width * height;
  const positions = new Float32Array(count * 3);
  const uvs = new Float32Array(count * 2);
  const edgeFade = new Float32Array(count);
  const depths = new Float32Array(count);

  for (let y = 0; y < height; y++) {
    const v = height > 1 ? y / (height - 1) : 0.5;
    const orthoY = (0.5 - v) * planeHeight;
    for (let x = 0; x < width; x++) {
      const u = width > 1 ? x / (width - 1) : 0.5;
      const idx = y * width + x;
      const d = depthField[idx] ?? 0;

      if (flatGround) {
        const [px, py, pz] = projectPixelToFlatGround(u, v, d, aspect, planeWidth, depthScale);
        positions[idx * 3] = px;
        positions[idx * 3 + 1] = py;
        positions[idx * 3 + 2] = pz;
      } else {
        positions[idx * 3] = (u - 0.5) * planeWidth;
        positions[idx * 3 + 1] = orthoY;
        positions[idx * 3 + 2] = (d - 0.35) * depthScale;
      }

      uvs[idx * 2] = u;
      uvs[idx * 2 + 1] = 1 - v;
      depths[idx] = d;

      const dL = x > 0 ? depthField[idx - 1] : d;
      const dR = x < width - 1 ? depthField[idx + 1] : d;
      const dU = y > 0 ? depthField[idx - width] : d;
      const dD = y < height - 1 ? depthField[idx + width] : d;
      const maxDiff = Math.max(
        Math.abs(d - dL),
        Math.abs(d - dR),
        Math.abs(d - dU),
        Math.abs(d - dD),
      );
      edgeFade[idx] = clamp01(
        1 - (maxDiff - stretchLimit * 0.7) / Math.max(0.12, stretchLimit * 1.4),
      );
    }
  }

  const quadCount = (width - 1) * (height - 1);
  const indices = new Uint32Array(quadCount * 6);
  let ptr = 0;
  for (let y = 0; y < height - 1; y++) {
    for (let x = 0; x < width - 1; x++) {
      const a = y * width + x;
      const b = a + 1;
      const c = a + width;
      const d = c + 1;

      const dA = depthField[a];
      const dB = depthField[b];
      const dC = depthField[c];
      const dD = depthField[d];
      const diagMax = Math.max(
        Math.abs(dA - dB),
        Math.abs(dA - dC),
        Math.abs(dB - dD),
        Math.abs(dC - dD),
      );
      if (diagMax > Math.max(0.26, stretchLimit * 1.5)) {
        continue;
      }

      // World-space edge-length rejection prevents stretched silhouette needles
      // on distant mountains/trees under perspective unprojection.
      if (flatGround) {
        const ax = positions[a * 3], ay = positions[a * 3 + 1], az = positions[a * 3 + 2];
        const bx = positions[b * 3], by = positions[b * 3 + 1], bz = positions[b * 3 + 2];
        const cx = positions[c * 3], cy = positions[c * 3 + 1], cz = positions[c * 3 + 2];
        const maxLen = Math.max(
          Math.hypot(bx - ax, by - ay, bz - az),
          Math.hypot(cx - ax, cy - ay, cz - az),
          Math.hypot(bx - cx, by - cy, bz - cz),
        );
        if (maxLen > 0.38) {
          continue;
        }
      }

      indices[ptr++] = a;
      indices[ptr++] = c;
      indices[ptr++] = b;
      indices[ptr++] = b;
      indices[ptr++] = c;
      indices[ptr++] = d;
    }
  }

  return {
    positions,
    uvs,
    indices: ptr === indices.length ? indices : indices.subarray(0, ptr),
    edgeFade,
    depths,
    width,
    height,
  };
}

/**
 * Computes flat-to-3D particle attributes for Stage 3's pixel unfolding shader.
 */
export function computePointCloudData(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  depthField: Float32Array,
  sampleStep: number,
  planeWidth: number,
  depthScale: number,
  flatGround = false,
): PointCloudData {
  const step = Math.max(1, Math.floor(sampleStep));
  const aspect = width / Math.max(1, height);
  const planeHeight = planeWidth / Math.max(0.25, aspect);

  const cols = Math.ceil(width / step);
  const rows = Math.ceil(height / step);
  const count = cols * rows;

  const flatPositions = new Float32Array(count * 3);
  const targetPositions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const delays = new Float32Array(count);
  const depths = new Float32Array(count);
  const pointScales = new Float32Array(count);

  const invW = width > 1 ? 1 / (width - 1) : 0;
  const invH = height > 1 ? 1 / (height - 1) : 0;
  // Stronger blue-noise-like jitter breaks up straight grid rows/cols completely
  // so perspective bending never produces wavy moiré interference bands.
  const jitterU = step * invW * 0.62;
  const jitterV = step * invH * 0.62;

  let outIdx = 0;
  for (let y = 0; y < height; y += step) {
    const vBase = height > 1 ? y / (height - 1) : 0.5;
    for (let x = 0; x < width; x += step) {
      // Deterministic sub-pixel blue-noise-like jitter eliminates regular-grid moiré
      const h1 = Math.sin(x * 12.9898 + y * 78.233) * 43758.5453;
      const h2 = Math.sin(x * 39.3468 + y * 11.135) * 24634.6345;
      const jx = (h1 - Math.floor(h1) - 0.5) * 2 * jitterU;
      const jy = (h2 - Math.floor(h2) - 0.5) * 2 * jitterV;
      const u = clamp01((width > 1 ? x / (width - 1) : 0.5) + jx);
      const v = clamp01(vBase + jy);

      const flatX = (u - 0.5) * planeWidth;
      const flatY = (0.5 - v) * planeHeight;

      const srcIdx = y * width + x;
      const p = srcIdx * 4;
      const d = depthField[srcIdx] ?? 0;

      flatPositions[outIdx * 3] = flatX;
      flatPositions[outIdx * 3 + 1] = flatY;
      flatPositions[outIdx * 3 + 2] = 0;

      if (flatGround) {
        const [tx, ty, tz] = projectPixelToFlatGround(u, v, d, aspect, planeWidth, depthScale);
        targetPositions[outIdx * 3] = tx;
        targetPositions[outIdx * 3 + 1] = ty;
        targetPositions[outIdx * 3 + 2] = tz;
      } else {
        targetPositions[outIdx * 3] = flatX;
        targetPositions[outIdx * 3 + 1] = flatY;
        targetPositions[outIdx * 3 + 2] = (d - 0.35) * depthScale;
      }

      colors[outIdx * 3] = rgba[p] / 255;
      colors[outIdx * 3 + 1] = rgba[p + 1] / 255;
      colors[outIdx * 3 + 2] = rgba[p + 2] / 255;

      const radial = Math.hypot(u - 0.5, v - 0.5) * 0.55;
      delays[outIdx] = clamp01(d * 0.58 + radial * 0.25);
      depths[outIdx] = d;
      pointScales[outIdx] = 0.85 + d * 0.45;
      outIdx++;
    }
  }

  return {
    flatPositions: flatPositions.subarray(0, outIdx * 3),
    targetPositions: targetPositions.subarray(0, outIdx * 3),
    colors: colors.subarray(0, outIdx * 3),
    delays: delays.subarray(0, outIdx),
    depths: depths.subarray(0, outIdx),
    pointScales: pointScales.subarray(0, outIdx),
    count: outIdx,
  };
}
