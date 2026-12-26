import test from "node:test";
import assert from "node:assert/strict";
import {
  advanceMaxStage,
  canNavigateToStage,
  clampExplorationCamera,
  isSupportedImageFile,
} from "./pipeline";

test("canNavigateToStage respects unlock progression", () => {
  assert.equal(canNavigateToStage("upload", "depth"), true);
  assert.equal(canNavigateToStage("depth", "depth"), true);
  assert.equal(canNavigateToStage("positioning", "depth"), false);
  assert.equal(canNavigateToStage("explore", "explore"), true);
});

test("advanceMaxStage only moves forward", () => {
  assert.equal(advanceMaxStage("positioning", "depth"), "positioning");
  assert.equal(advanceMaxStage("positioning", "building"), "building");
});

test("clampExplorationCamera bounds camera position safely", () => {
  const clamped = clampExplorationCamera(
    { x: 12, y: -5, z: 2 },
    { minX: -4, maxX: 4, minY: -2, maxY: 3, minZ: 4, maxZ: 14 },
  );
  assert.deepEqual(clamped, { x: 4, y: -2, z: 4 });
});

test("isSupportedImageFile accepts JPEG, PNG, and WebP", () => {
  assert.equal(isSupportedImageFile({ type: "image/jpeg", name: "photo.jpg" }), true);
  assert.equal(isSupportedImageFile({ type: "", name: "landscape.JPEG" }), true);
  assert.equal(isSupportedImageFile({ type: "image/png", name: "shot.png" }), true);
  assert.equal(isSupportedImageFile({ type: "application/pdf", name: "doc.pdf" }), false);
});
