import test from "node:test";
import assert from "node:assert/strict";
import {
  applyDepthAdjustments,
  boxFilter,
  buildDepthMeshGeometryData,
  computeDarkChannel,
  computeDepthNormalRgba,
  computeDominantEdgeColor,
  computeLuminanceMap,
  computePointCloudData,
  computeSkyMask,
  detectVanishingPoint,
  downsampleDepthField,
  estimateDetailedDepth,
  estimateLocalDepth,
  guidedFilter,
  smoothMeshDepthField,
} from "./depthMap";

function makeSyntheticCorridor(width: number, height: number): Uint8ClampedArray {
  const buf = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    const v = y / Math.max(1, height - 1);
    for (let x = 0; x < width; x++) {
      const u = x / Math.max(1, width - 1);
      const idx = (y * width + x) * 4;
      const sideWall = Math.abs(u - 0.5) > 0.28 + (0.5 - v) * 0.1;

      if (v < 0.35 && !sideWall) {
        // Bright open blue sky
        buf[idx] = 198;
        buf[idx + 1] = 216;
        buf[idx + 2] = 242;
      } else if (sideWall) {
        // Textured dark foreground corridor walls
        const grain = ((x * 7 + y * 13) % 19) * 2;
        buf[idx] = 52 + grain;
        buf[idx + 1] = 38 + grain;
        buf[idx + 2] = 28 + grain;
      } else {
        // Receding cobblestone floor with increasing contrast toward bottom
        const tile = (((x >> 2) + (y >> 2)) & 1) ? 28 : -16;
        const distFade = 1 - v;
        buf[idx] = Math.max(0, Math.min(255, Math.round(95 + tile * (1 - distFade) + distFade * 65)));
        buf[idx + 1] = Math.max(0, Math.min(255, Math.round(90 + tile * (1 - distFade) + distFade * 68)));
        buf[idx + 2] = Math.max(0, Math.min(255, Math.round(84 + tile * (1 - distFade) + distFade * 76)));
      }
      buf[idx + 3] = 255;
    }
  }
  return buf;
}

test("boxFilter preserves constant images exactly", () => {
  const w = 20;
  const h = 15;
  const src = new Float32Array(w * h).fill(0.42);
  const out = boxFilter(src, w, h, 3);
  for (const val of out) {
    assert.ok(Math.abs(val - 0.42) < 0.0001);
  }
});

test("guidedFilter preserves sharp step edge from guide image", () => {
  const w = 24;
  const h = 12;
  const guide = new Float32Array(w * h);
  const input = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const side = x < 12 ? 0.1 : 0.9;
      guide[y * w + x] = side;
      input[y * w + x] = side + ((x + y) % 2 === 0 ? 0.04 : -0.04);
    }
  }
  const filtered = guidedFilter(guide, input, w, h, 3, 0.001);
  assert.ok(filtered[5 * w + 10] < 0.25, "Left edge should stay dark");
  assert.ok(filtered[5 * w + 13] > 0.75, "Right edge should stay bright");
});

test("computeDarkChannel distinguishes hazy sky from dark foreground walls", () => {
  const w = 48;
  const h = 32;
  const rgba = makeSyntheticCorridor(w, h);
  const dcp = computeDarkChannel(rgba, w, h, 2);
  const skyVal = dcp[2 * w + Math.floor(w / 2)];
  const wallVal = dcp[16 * w + 3];
  assert.ok(skyVal > wallVal + 0.3, `Expected sky DCP (${skyVal}) > wall DCP (${wallVal})`);
});

test("computeSkyMask isolates top-connected sky cleanly", () => {
  const w = 48;
  const h = 32;
  const rgba = makeSyntheticCorridor(w, h);
  const luma = computeLuminanceMap(rgba, w, h);
  const grad = new Float32Array(w * h);
  const { mask, skyRatio } = computeSkyMask(rgba, luma, grad, w, h, 0.45);
  assert.ok(skyRatio > 0.05);
  assert.ok(mask[2 * w + Math.floor(w / 2)] > 0.8);
  assert.equal(mask[(h - 2) * w + Math.floor(w / 2)], 0);
});

test("detectVanishingPoint returns bounded interior coordinates", () => {
  const w = 64;
  const h = 40;
  const rgba = makeSyntheticCorridor(w, h);
  const luma = computeLuminanceMap(rgba, w, h);
  const vp = detectVanishingPoint(luma, w, h);
  assert.ok(vp.vpX >= 0.22 && vp.vpX <= 0.78);
  assert.ok(vp.vpY >= 0.24 && vp.vpY <= 0.68);
});

test("estimateDetailedDepth ranks foreground floor/walls closer than distant sky", () => {
  const w = 80;
  const h = 48;
  const rgba = makeSyntheticCorridor(w, h);
  const res = estimateDetailedDepth(rgba, w, h);
  assert.equal(res.depth.length, w * h);
  assert.equal(res.microDetail.length, w * h);
  const skyDepth = res.depth[2 * w + Math.floor(w / 2)];
  const floorDepth = res.depth[(h - 3) * w + Math.floor(w / 2)];
  const wallDepth = res.depth[Math.floor(h * 0.5) * w + 4];
  assert.ok(floorDepth > skyDepth + 0.35, `Expected floor (${floorDepth}) > sky (${skyDepth})`);
  assert.ok(wallDepth > skyDepth + 0.25, `Expected wall (${wallDepth}) > sky (${skyDepth})`);
});

test("estimateLocalDepth puts ground closer than sky", () => {
  const w = 48;
  const h = 30;
  const rgba = makeSyntheticCorridor(w, h);
  const depth = estimateLocalDepth(rgba, w, h);
  assert.ok(depth[(h - 1) * w + Math.floor(w / 2)] > depth[Math.floor(w / 2)]);
});

test("estimateDetailedDepth ranks bright sunlit foreground deck closer than distant dark treeline", () => {
  const w = 96;
  const h = 60;
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    const v = y / (h - 1);
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      if (v < 0.34) {
        // Blue sky
        rgba[idx] = 162;
        rgba[idx + 1] = 202;
        rgba[idx + 2] = 240;
      } else if (v < 0.50) {
        // Very dark distant pine treeline right above horizon
        const noise = ((x * 11 + y * 5) % 9);
        rgba[idx] = 18 + noise;
        rgba[idx + 1] = 30 + noise;
        rgba[idx + 2] = 20 + noise;
      } else {
        // Bright sunlit cedar foreground deck
        const plank = (y % 4 === 0) ? -22 : 12;
        rgba[idx] = Math.min(255, Math.max(0, 196 + plank));
        rgba[idx + 1] = Math.min(255, Math.max(0, 168 + plank));
        rgba[idx + 2] = Math.min(255, Math.max(0, 134 + plank));
      }
      rgba[idx + 3] = 255;
    }
  }
  const res = estimateDetailedDepth(rgba, w, h, { perspectiveWeight: 0.65, hazeWeight: 0.55 });
  const skyDepth = res.depth[4 * w + 48];
  const treelineDepth = res.depth[Math.floor(h * 0.43) * w + Math.floor(w * 0.85)];
  const foregroundDeckDepth = res.depth[Math.floor(h * 0.86) * w + Math.floor(w * 0.65)];
  assert.ok(
    foregroundDeckDepth > treelineDepth + 0.18,
    `Expected foreground deck (${foregroundDeckDepth}) significantly closer than distant dark treeline (${treelineDepth})`,
  );
  assert.ok(
    treelineDepth > skyDepth + 0.12,
    `Expected treeline (${treelineDepth}) closer than sky (${skyDepth})`,
  );
});

test("estimateDetailedDepth keeps upper corridor walls close instead of crushing them to sky depth", () => {
  const w = 96;
  const h = 60;
  const rgba = makeSyntheticCorridor(w, h);
  const res = estimateDetailedDepth(rgba, w, h);
  const skyDepth = res.depth[4 * w + Math.floor(w / 2)];
  const upperLeftWall = res.depth[Math.floor(h * 0.22) * w + 6];
  const lowerLeftWall = res.depth[Math.floor(h * 0.80) * w + 6];
  assert.ok(
    upperLeftWall > skyDepth + 0.35,
    `Expected upper wall (${upperLeftWall}) well ahead of sky (${skyDepth})`,
  );
  assert.ok(
    Math.abs(upperLeftWall - lowerLeftWall) < 0.32,
    `Expected upright wall consistency between upper (${upperLeftWall}) and lower (${lowerLeftWall})`,
  );
});

test("applyDepthAdjustments handles microDetail, invert, and clamps to [0, 1]", () => {
  const base = new Float32Array([0, 0.25, 0.5, 0.75, 1]);
  const detail = new Float32Array([0.1, -0.1, 0.2, -0.2, 0.1]);
  const inverted = applyDepthAdjustments(base, 1, 1, true);
  assert.ok(Math.abs(inverted[0] - 1) < 0.001);
  assert.ok(Math.abs(inverted[4] - 0) < 0.001);
  const boosted = applyDepthAdjustments(base, 2.2, 2.0, false, detail, 0.8);
  for (const val of boosted) {
    assert.ok(val >= 0 && val <= 1);
  }
});

test("computeDepthNormalRgba outputs normalized tangent-space RGBA normals", () => {
  const w = 16;
  const h = 16;
  const flat = new Float32Array(w * h).fill(0.5);
  const normals = computeDepthNormalRgba(flat, w, h);
  assert.equal(normals.length, w * h * 4);
  const center = (8 * w + 8) * 4;
  assert.equal(normals[center], 128);
  assert.equal(normals[center + 1], 128);
  assert.equal(normals[center + 2], 255);
  assert.equal(normals[center + 3], 255);
});

test("downsampleDepthField resizes cleanly preserving aspect ratio", () => {
  const src = new Float32Array(120 * 60).fill(0.75);
  const ds = downsampleDepthField(src, 120, 60, 60);
  assert.equal(ds.width, 60);
  assert.equal(ds.height, 30);
  assert.equal(ds.field.length, 1800);
  assert.ok(Math.abs(ds.field[500] - 0.75) < 0.001);
});

test("smoothMeshDepthField reduces high-frequency ripples while keeping major depth steps", () => {
  const w = 24;
  const h = 16;
  const field = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const base = x < 12 ? 0.15 : 0.85;
      const ripple = ((x + y) % 2 === 0 ? 0.04 : -0.04);
      field[y * w + x] = base + ripple;
    }
  }
  const smoothed = smoothMeshDepthField(field, w, h);
  const leftDiff = Math.abs(smoothed[8 * w + 4] - smoothed[8 * w + 5]);
  assert.ok(leftDiff < 0.03, `Expected ripple smoothed down, got ${leftDiff}`);
  assert.ok(smoothed[8 * w + 10] < 0.25, "Left step side stays low");
  assert.ok(smoothed[8 * w + 13] > 0.75, "Right step side stays high");
});

test("buildDepthMeshGeometryData skips extreme cliff triangles and preserves bounds", () => {
  const w = 8;
  const h = 8;
  const depth = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      depth[y * w + x] = x < 4 ? 0.0 : 1.0;
    }
  }
  const mesh = buildDepthMeshGeometryData(w, h, depth, {
    planeWidth: 10,
    depthScale: 4,
    edgeStretchLimit: 0.2,
  });
  const maxIndices = (w - 1) * (h - 1) * 6;
  assert.equal(mesh.positions.length, w * h * 3);
  assert.ok(mesh.indices.length < maxIndices);
});

test("computePointCloudData produces matching flat, target, and color arrays", () => {
  const w = 20;
  const h = 10;
  const rgba = makeSyntheticCorridor(w, h);
  const depth = estimateLocalDepth(rgba, w, h);
  const cloud = computePointCloudData(rgba, w, h, depth, 2, 10, 4);
  assert.equal(cloud.count, 50);
  assert.equal(cloud.flatPositions.length, 150);
  assert.equal(cloud.targetPositions.length, 150);
  assert.equal(cloud.colors.length, 150);
  assert.equal(cloud.delays.length, 50);
});

test("computeDominantEdgeColor returns valid muted darkroom RGB", () => {
  const rgba = makeSyntheticCorridor(16, 16);
  const color = computeDominantEdgeColor(rgba, 16, 16);
  assert.ok(color.r >= 0 && color.r <= 255);
  assert.ok(color.g >= 0 && color.g <= 255);
  assert.ok(color.b >= 0 && color.b <= 255);
});
