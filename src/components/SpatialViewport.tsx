import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import type {
  CameraMode,
  ImmersionMode,
  LoadedPhoto,
  PipelineStage,
  PositioningAngle,
  RenderMode,
} from "../types/scene";
import {
  buildDepthMeshGeometryData,
  computeDominantEdgeColor,
  computePointCloudData,
  downsampleDepthField,
  smoothMeshDepthField,
} from "../utils/depthMap";
import { clampExplorationCamera } from "../utils/pipeline";

export interface SpatialViewportHandle {
  captureSnapshot: () => string | null;
  resetCamera: () => void;
  enterVR: () => Promise<{ ok: boolean; message: string }>;
}

export interface SpatialViewportProps {
  stage: PipelineStage;
  photo: LoadedPhoto;
  rgba: Uint8ClampedArray;
  sampleWidth: number;
  sampleHeight: number;
  depthField: Float32Array;
  inpaintedBackdropDataUrl?: string | null;
  depthScale: number;
  pointSize: number;
  renderMode: RenderMode;
  cameraMode: CameraMode;
  spatialEnabled: boolean;
  immersionMode: ImmersionMode;
  sbsStereo?: boolean;
  freeWalk?: boolean;
  flatGround?: boolean;
  positioningAngle: PositioningAngle;
  positionProgress: number; // 0..1 (Stage 3 pixel flight)
  buildProgress: number; // 0..1 (Stage 4 mesh construction)
  isPlayingPosition: boolean;
  isPlayingBuild: boolean;
  autoParallax: boolean;
  onPositionProgressChange?: (val: number) => void;
  onBuildProgressChange?: (val: number) => void;
  onBuildComplete?: () => void;
}

const PLANE_WIDTH = 10;

// Module-scope reusable scratch math objects (zero GC in animation loop)
const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();
const _v3 = new THREE.Vector3();
const _forward = new THREE.Vector3();
const _right = new THREE.Vector3();
const _up = new THREE.Vector3(0, 1, 0);
const _euler = new THREE.Euler(0, 0, 0, "YXZ");
const _camPresetPos = new THREE.Vector3();
const _camPresetTarget = new THREE.Vector3();
const _lookAtTarget = new THREE.Vector3();

function detectSoftwareWebGL(): boolean {
  const probe = document.createElement("canvas");
  const gl = probe.getContext("webgl2");
  if (!gl) return true;
  const ext = gl.getExtension("WEBGL_debug_renderer_info");
  const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
  const gpu = String(gl.getParameter(param) ?? "");
  gl.getExtension("WEBGL_lose_context")?.loseContext();
  return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
}

// Shared rounded-rectangle SDF helper for authentic visionOS portal framing
const ROUNDED_BOX_GLSL = /* glsl */ `
  float sdRoundedBox(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + r;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
  }
`;

// Shared panoramic cylindrical wrap for Immersive mode (keeps mesh, points, and backing aligned)
const CURVE_WARP_GLSL = /* glsl */ `
  vec3 applyImmersiveCurve(vec3 p, float uCoord, float planeW, float immersive) {
    if (immersive < 0.001) return p;
    float curveAngle = (uCoord - 0.5) * 0.78 * immersive;
    float radius = planeW / max(0.001, 0.78 * immersive);
    float cx = sin(curveAngle) * radius;
    float cz = (1.0 - cos(curveAngle)) * radius * 0.92;
    return vec3(mix(p.x, cx, immersive), p.y, p.z + cz * 0.92);
  }
`;

const POINTS_VERTEX_SHADER = /* glsl */ `
  attribute vec3 aFlatPos;
  attribute vec3 aColor;
  attribute float aDelay;
  attribute float aDepth;
  attribute float aScale;
  attribute vec2 aUv;

  uniform float uProgress;
  uniform float uPointSize;
  uniform float uPixelRatio;
  uniform float uBuildProgress;
  uniform float uBuildActive;
  uniform float uHybridMode;
  uniform float uSpatialAmount;
  uniform float uImmersive;
  uniform float uPlaneWidth;

  varying vec3 vColor;
  varying vec2 vUv;
  varying vec3 vWorldPos;
  varying float vFlight;
  varying float vBuildMask;
  varying float vEdgeGlow;

  ${CURVE_WARP_GLSL}

  void main() {
    float span = 0.44;
    float localT = clamp((uProgress - aDelay * (1.0 - span)) / span, 0.0, 1.0);
    float eased = 1.0 - pow(1.0 - localT, 3.0);

    vec3 targetPos = position;
    targetPos.z = mix(0.0, targetPos.z, uSpatialAmount);
    vec3 pos = mix(aFlatPos, targetPos, eased);

    // Subtle luminous elevation drift during Stage 3 pixel placement
    float flightArc = sin(localT * 3.14159265);
    pos.y += flightArc * (0.03 + aDepth * 0.06);
    if (uHybridMode > 0.5) {
      pos.z += 0.035;
    }

    pos = applyImmersiveCurve(pos, aUv.x, uPlaneWidth, uImmersive);

    // Coordinated left-to-right optical focus sweep during Stage 4
    float scanCoord = aUv.x * 0.88 + (1.0 - aUv.y) * 0.12;
    float frontier = uBuildProgress * 1.18 - 0.09;
    float remaining = smoothstep(frontier - 0.015, frontier + 0.048, scanCoord);
    float glow = exp(-pow((scanCoord - frontier) / 0.038, 2.0));

    vec4 worldPos = modelMatrix * vec4(pos, 1.0);
    vWorldPos = worldPos.xyz;
    vColor = aColor;
    vUv = aUv;
    vFlight = flightArc;
    vBuildMask = mix(1.0, remaining, uBuildActive);
    vEdgeGlow = glow * uBuildActive;

    vec4 mvPosition = viewMatrix * worldPos;
    gl_Position = projectionMatrix * mvPosition;

    // Ultra-dense tiny micro-pixel Gaussian splats for razor-sharp photographic detail
    float distScale = 14.0 / max(3.0, -mvPosition.z);
    float depthFocus = 0.94 + 0.12 * clamp(aDepth, 0.0, 1.0);
    float sizeFactor = uHybridMode > 0.5 ? 0.20 : 0.78 + (1.0 - eased) * 0.06;
    gl_PointSize = clamp(uPointSize * aScale * sizeFactor * depthFocus * distScale * uPixelRatio, 1.0, 12.0);
  }
`;

const POINTS_FRAGMENT_SHADER = /* glsl */ `
  uniform float uOpacity;
  uniform float uHybridMode;
  uniform float uAspect;
  uniform float uImmersive;
  uniform float uUseRoundedMask;
  uniform float uPortalWindow;
  uniform float uPlaneWidth;

  varying vec3 vColor;
  varying vec2 vUv;
  varying vec3 vWorldPos;
  varying float vFlight;
  varying float vBuildMask;
  varying float vEdgeGlow;

  ${ROUNDED_BOX_GLSL}

  void main() {
    if (vBuildMask < 0.03) discard;

    // Matching visionOS straight ray-projected glass portal crop in Window mode
    float frameMask = 1.0;
    if (uUseRoundedMask > 0.5) {
      float planeH = uPlaneWidth / max(0.4, uAspect);
      vec2 portalUv = vUv;
      if (uPortalWindow > 0.5) {
        float t = -cameraPosition.z / min(-0.2, vWorldPos.z - cameraPosition.z);
        vec2 hitXY = cameraPosition.xy + (vWorldPos.xy - cameraPosition.xy) * t;
        portalUv = hitXY / vec2(uPlaneWidth * 0.89, planeH * 0.89) + 0.5;
      }
      vec2 p = (portalUv - 0.5) * vec2(uAspect, 1.0);
      vec2 b = vec2(0.5 * uAspect, 0.5);
      float corner = mix(0.052, 0.072, uImmersive);
      float sd = sdRoundedBox(p, b, corner);
      float feather = mix(0.014, 0.088, uImmersive);
      frameMask = smoothstep(0.002, -feather, sd);
      if (frameMask < 0.02) discard;
    }

    // Sharpened 3D Gaussian splat kernel: dense crisp core with tight exponential decay
    // (eliminates blocky square corners and soft muddy overlap halos).
    vec2 centered = gl_PointCoord - vec2(0.5);
    float r2 = dot(centered, centered) * 4.0;
    if (r2 > 1.0) discard;

    float sigma = uHybridMode > 0.5 ? 5.5 : 2.2;
    float gauss = exp(-sigma * r2);
    float maskShape = uHybridMode > 0.5
      ? smoothstep(0.05, 0.55, gauss)
      : smoothstep(0.04, 0.34, gauss);

    float alpha = maskShape * uOpacity * vBuildMask * frameMask;
    if (alpha < 0.04) discard;

    vec3 pearl = vec3(0.92, 0.96, 1.0);
    // Slight core micro-contrast boost gives each splat razor-sharp 3DGS definition
    float coreBoost = 1.0 + (1.0 - r2) * 0.12;
    vec3 lifted = clamp(pow(max(vColor, vec3(0.0)), vec3(0.92)) * coreBoost, 0.0, 1.0);
    vec3 flightTint = mix(lifted, pearl, vFlight * 0.20);
    vec3 hybridCol = mix(flightTint, pearl, uHybridMode * 0.62);
    vec3 finalCol = mix(hybridCol, pearl, clamp(vEdgeGlow * 0.9, 0.0, 0.9));
    gl_FragColor = vec4(finalCol, alpha);
  }
`;

const MESH_VERTEX_SHADER = /* glsl */ `
  attribute float aEdgeFade;
  attribute float aDepth;

  uniform float uSpatialAmount;
  uniform float uImmersive;
  uniform float uPlaneWidth;

  varying vec2 vUv;
  varying vec3 vWorldPos;
  varying float vEdgeFade;
  varying float vDepth;
  varying float vViewDist;
  varying vec3 vNormal;

  ${CURVE_WARP_GLSL}

  void main() {
    vUv = uv;
    vEdgeFade = aEdgeFade;
    vDepth = aDepth;

    vec3 morphed = vec3(position.x, position.y, mix(0.0, position.z, uSpatialAmount));
    morphed = applyImmersiveCurve(morphed, uv.x, uPlaneWidth, uImmersive);

    vec4 worldPos = modelMatrix * vec4(morphed, 1.0);
    vWorldPos = worldPos.xyz;

    // Blend vertex normal toward front-facing when morphing flat to 2D
    vec3 n = normalize(mix(vec3(0.0, 0.0, 1.0), normal, uSpatialAmount));
    vNormal = normalize(normalMatrix * n);

    vec4 mvPosition = viewMatrix * worldPos;
    vViewDist = -mvPosition.z;
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const MESH_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uMap;
  uniform float uOpacity;
  uniform float uBuildProgress;
  uniform float uAspect;
  uniform float uImmersive;
  uniform float uPortalWindow;
  uniform float uPlaneWidth;
  uniform float uRimEnabled;
  uniform float uSpatialAmount;
  uniform vec3 uFogColor;
  uniform float uFogDensity;
  uniform float uFocusDepth;      // Focal plane depth (0..1) for optical DoF
  uniform float uDofStrength;     // Subtle bokeh strength (0 = off)
  uniform float uLayerMin;        // LDI plane lower depth cutoff
  uniform float uLayerMax;        // LDI plane upper depth cutoff
  uniform float uLayerFeather;    // Smooth alpha feather between LDI planes

  varying vec2 vUv;
  varying vec3 vWorldPos;
  varying float vEdgeFade;
  varying float vDepth;
  varying float vViewDist;
  varying vec3 vNormal;

  ${ROUNDED_BOX_GLSL}

  void main() {
    // 3-layer LDI alpha mask (isolates Background / Midground / Foreground planes cleanly)
    float ldiMask = 1.0;
    if (uLayerFeather > 0.001) {
      float lo = uLayerMin <= 0.001 ? 1.0 : smoothstep(uLayerMin - uLayerFeather, uLayerMin + uLayerFeather, vDepth);
      float hi = uLayerMax >= 0.999 ? 1.0 : 1.0 - smoothstep(uLayerMax - uLayerFeather, uLayerMax + uLayerFeather, vDepth);
      ldiMask = lo * hi;
      if (ldiMask < 0.02) discard;
    }

    // Distance-based optical bokeh Depth-of-Field (keeps focal subject tack-sharp)
    vec3 sharpSample = texture2D(uMap, vUv).rgb;
    float coc = clamp(abs(vDepth - uFocusDepth) - 0.14, 0.0, 1.0);
    float dofMix = clamp(coc * coc * uDofStrength * uSpatialAmount, 0.0, 0.72);
    vec3 sampledRgb = sharpSample;
    if (dofMix > 0.01) {
      float r = coc * 0.0052;
      vec2 stepX = vec2(r / max(0.5, uAspect), 0.0);
      vec2 stepY = vec2(0.0, r);
      vec3 bokeh = sharpSample * 0.28;
      bokeh += texture2D(uMap, clamp(vUv + stepX, 0.002, 0.998)).rgb * 0.18;
      bokeh += texture2D(uMap, clamp(vUv - stepX, 0.002, 0.998)).rgb * 0.18;
      bokeh += texture2D(uMap, clamp(vUv + stepY, 0.002, 0.998)).rgb * 0.18;
      bokeh += texture2D(uMap, clamp(vUv - stepY, 0.002, 0.998)).rgb * 0.18;
      sampledRgb = mix(sharpSample, bokeh, dofMix);
    }
    vec4 tex = vec4(sampledRgb, 1.0);

    // Ray-project onto a straight floating glass plane at z = 0 in Window mode
    // so foreground objects never warp or notch the rounded frame!
    float planeH = uPlaneWidth / max(0.4, uAspect);
    vec2 uvForPortal = vUv;
    if (uPortalWindow > 0.5) {
      float t = -cameraPosition.z / min(-0.2, vWorldPos.z - cameraPosition.z);
      vec2 hitXY = cameraPosition.xy + (vWorldPos.xy - cameraPosition.xy) * t;
      uvForPortal = hitXY / vec2(uPlaneWidth * 0.89, planeH * 0.89) + 0.5;
    }

    vec2 p = (uvForPortal - 0.5) * vec2(uAspect, 1.0);
    vec2 halfSize = vec2(0.5 * uAspect, 0.5);
    float corner = mix(0.052, 0.072, uImmersive);
    float sd = sdRoundedBox(p, halfSize, corner);

    // Disable portal crop completely in Flat Land / Walk mode (uPortalWindow == 0 && uImmersive == 0)
    // so close foreground objects (like fence posts & grass edges) are never sliced off.
    float portalAlpha = 1.0;
    if (uPortalWindow > 0.5 || uImmersive > 0.001) {
      float featherOuter = mix(0.002, 0.018, uImmersive);
      float featherInner = mix(0.012, 0.115, uImmersive);
      portalAlpha = smoothstep(featherOuter, -featherInner, sd);
      if (portalAlpha < 0.01) discard;
    }

    // Coordinated left-to-right pearlescent optical focus sweep during Stage 4
    float scanCoord = vUv.x * 0.88 + vUv.y * 0.12;
    float frontier = uBuildProgress * 1.18 - 0.09;
    float visible = 1.0;
    float scanGlow = 0.0;
    if (uBuildProgress < 0.995) {
      visible = smoothstep(frontier + 0.028, frontier - 0.036, scanCoord);
      scanGlow = exp(-pow((scanCoord - frontier) / 0.036, 2.0)) * 0.78;
    }

    // Ultra-gentle studio micro-shading keeping photographs crisp & true
    vec3 lightDir = normalize(vec3(0.3, 0.45, 0.85));
    float ndl = dot(normalize(vNormal), lightDir);
    float microShade = mix(0.96, 1.04, clamp(ndl * 0.5 + 0.5, 0.0, 1.0));
    microShade = mix(1.0, microShade, uSpatialAmount);

    vec3 pearl = vec3(0.94, 0.97, 1.0);
    vec3 baseCol = mix(tex.rgb * microShade, pearl, scanGlow);

    // Hair-thin luminous visionOS inner glass rim sheen in Window mode
    float rimFade = (1.0 - uImmersive) * uRimEnabled;
    float rimBand = exp(-pow((sd + 0.004) / 0.0028, 2.0));
    float rimTopGrad = mix(0.45, 1.0, uvForPortal.y);
    baseCol += pearl * rimBand * 0.28 * rimTopGrad * rimFade;

    float fogFactor = 1.0 - exp(-pow(uFogDensity * vViewDist, 2.0));
    vec3 finalCol = mix(baseCol, uFogColor, clamp(fogFactor * 0.18, 0.0, 0.28));

    float edgeFade = mix(1.0, smoothstep(0.0, 0.24, vEdgeFade), uSpatialAmount);
    float alpha = uOpacity * visible * portalAlpha * edgeFade * ldiMask;
    if (alpha < 0.015) discard;

    gl_FragColor = vec4(finalCol, alpha);
    #include <colorspace_fragment>
  }
`;

// Optical out-of-focus backing plate behind the spatial mesh (prevents dark cliff gaps)
const BACKDROP_VERTEX_SHADER = /* glsl */ `
  uniform float uImmersive;
  uniform float uPlaneWidth;

  varying vec2 vUv;
  varying vec3 vWorldPos;

  ${CURVE_WARP_GLSL}

  void main() {
    vUv = uv;
    vec3 pos = applyImmersiveCurve(position, uv.x, uPlaneWidth, uImmersive);
    vec4 worldPos = modelMatrix * vec4(pos, 1.0);
    vWorldPos = worldPos.xyz;
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const BACKDROP_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uMap;
  uniform float uOpacity;
  uniform float uAspect;
  uniform float uImmersive;
  uniform float uPortalWindow;
  uniform float uPlaneWidth;

  varying vec2 vUv;
  varying vec3 vWorldPos;

  ${ROUNDED_BOX_GLSL}

  void main() {
    float planeH = uPlaneWidth / max(0.4, uAspect);
    vec2 uvForPortal = vUv;
    if (uPortalWindow > 0.5) {
      float t = -cameraPosition.z / min(-0.2, vWorldPos.z - cameraPosition.z);
      vec2 hitXY = cameraPosition.xy + (vWorldPos.xy - cameraPosition.xy) * t;
      uvForPortal = hitXY / vec2(uPlaneWidth * 0.89, planeH * 0.89) + 0.5;
    }

    vec2 p = (uvForPortal - 0.5) * vec2(uAspect, 1.0);
    vec2 halfSize = vec2(0.5 * uAspect, 0.5);
    float corner = mix(0.052, 0.072, uImmersive);
    float sd = sdRoundedBox(p, halfSize, corner);

    float featherOuter = mix(0.002, 0.018, uImmersive);
    float featherInner = mix(0.014, 0.125, uImmersive);
    float portalAlpha = smoothstep(featherOuter, -featherInner, sd);
    if (portalAlpha < 0.01) discard;

    // Smooth optical bokeh blur so peeking behind foreground edges looks natural
    vec2 s = vec2(0.02 / max(0.5, uAspect), 0.02);
    vec3 col = texture2D(uMap, vUv).rgb * 0.22;
    col += texture2D(uMap, clamp(vUv + vec2(s.x, 0.0), 0.01, 0.99)).rgb * 0.12;
    col += texture2D(uMap, clamp(vUv - vec2(s.x, 0.0), 0.01, 0.99)).rgb * 0.12;
    col += texture2D(uMap, clamp(vUv + vec2(0.0, s.y), 0.01, 0.99)).rgb * 0.12;
    col += texture2D(uMap, clamp(vUv - vec2(0.0, s.y), 0.01, 0.99)).rgb * 0.12;
    col += texture2D(uMap, clamp(vUv + vec2(s.x, s.y), 0.01, 0.99)).rgb * 0.075;
    col += texture2D(uMap, clamp(vUv + vec2(-s.x, s.y), 0.01, 0.99)).rgb * 0.075;
    col += texture2D(uMap, clamp(vUv + vec2(s.x, -s.y), 0.01, 0.99)).rgb * 0.075;
    col += texture2D(uMap, clamp(vUv + vec2(-s.x, -s.y), 0.01, 0.99)).rgb * 0.075;

    col *= 0.68;
    gl_FragColor = vec4(col, uOpacity * portalAlpha);
    #include <colorspace_fragment>
  }
`;

// Silky ultra-soft ambient color aura radiating photo tones behind the floating window (zero ghost images!)
const AMBIENT_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const AMBIENT_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uAuraMap;
  uniform float uOpacity;
  uniform vec3 uBgColor;

  varying vec2 vUv;

  void main() {
    vec2 centered = (vUv - 0.5) * 2.0;
    float radial = 1.0 - smoothstep(0.1, 1.05, length(centered * vec2(0.84, 0.96)));
    vec3 aura = texture2D(uAuraMap, vUv).rgb;
    vec3 tinted = mix(uBgColor, aura * 0.62, radial * 0.72);
    gl_FragColor = vec4(tinted, uOpacity);
    #include <colorspace_fragment>
  }
`;

// Build a silky bilinear 6x4 color aura texture from sampled RGBA pixels (zero sharp shapes!)
function buildAmbientAuraTexture(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
): THREE.DataTexture {
  const aw = 6;
  const ah = 4;
  const out = new Uint8Array(aw * ah * 4);
  const cellW = srcW / aw;
  const cellH = srcH / ah;

  for (let cy = 0; cy < ah; cy++) {
    const y0 = Math.floor(cy * cellH);
    const y1 = Math.min(srcH, Math.ceil((cy + 1) * cellH));
    for (let cx = 0; cx < aw; cx++) {
      const x0 = Math.floor(cx * cellW);
      const x1 = Math.min(srcW, Math.ceil((cx + 1) * cellW));
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let count = 0;
      for (let y = y0; y < y1; y += 2) {
        for (let x = x0; x < x1; x += 2) {
          const i = (y * srcW + x) * 4;
          sr += rgba[i];
          sg += rgba[i + 1];
          sb += rgba[i + 2];
          count++;
        }
      }
      const inv = count > 0 ? 1 / count : 0;
      const o = ((ah - 1 - cy) * aw + cx) * 4;
      out[o] = Math.round(sr * inv);
      out[o + 1] = Math.round(sg * inv);
      out[o + 2] = Math.round(sb * inv);
      out[o + 3] = 255;
    }
  }

  const tex = new THREE.DataTexture(out, aw, ah, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Extracts a seamless mirrored texture strip from the bottom (ground: grass,
 * tiles, water, road, wood) or top (overhead: sky, clouds, ceiling) edge of
 * the uploaded photograph, plus its average RGB tone for natural horizon blending.
 */
function buildSeamlessStripTexture(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  region: "bottom" | "top",
): { texture: THREE.DataTexture; avgColor: THREE.Color; aspect: number } {
  const stripFrac = region === "top" ? 0.06 : 0.14;
  const rows = Math.max(6, Math.min(128, Math.round(srcH * stripFrac)));
  const yStart = region === "bottom" ? Math.max(0, srcH - rows) : 0;
  const targetW = Math.min(512, srcW);
  const out = new Uint8Array(targetW * rows * 4);

  let sr = 0;
  let sg = 0;
  let sb = 0;
  let count = 0;
  const sx = srcW > 1 ? (srcW - 1) / Math.max(1, targetW - 1) : 0;

  for (let ry = 0; ry < rows; ry++) {
    const sy = Math.min(srcH - 1, yStart + ry);
    // Flip vertically so Three.js UV origin (bottom-left) matches photo orientation
    const dstY = rows - 1 - ry;
    for (let dx = 0; dx < targetW; dx++) {
      const ix = Math.min(srcW - 1, Math.round(dx * sx));
      const srcIdx = (sy * srcW + ix) * 4;
      const dstIdx = (dstY * targetW + dx) * 4;
      const r = rgba[srcIdx];
      const g = rgba[srcIdx + 1];
      const b = rgba[srcIdx + 2];
      out[dstIdx] = r;
      out[dstIdx + 1] = g;
      out[dstIdx + 2] = b;
      out[dstIdx + 3] = 255;
      sr += r;
      sg += g;
      sb += b;
      count++;
    }
  }

  const tex = new THREE.DataTexture(out, targetW, rows, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  // MirroredRepeatWrapping ensures grass, tiles, clouds, and ceilings join with zero hard seams.
  tex.wrapS = THREE.MirroredRepeatWrapping;
  tex.wrapT = THREE.MirroredRepeatWrapping;
  tex.needsUpdate = true;

  const inv = count > 0 ? 1 / count : 0;
  // Pass SRGBColorSpace explicitly so Three.js converts accurately into linear
  // shader space (matching texture2D() on DataTexture bit-for-bit!).
  const avgColor = new THREE.Color().setRGB(
    (sr * inv) / 255,
    (sg * inv) / 255,
    (sb * inv) / 255,
    THREE.SRGBColorSpace,
  );
  // Real-world width / height ratio of this texture strip
  const aspect = Math.max(1.0, srcW / Math.max(1, rows));
  return { texture: tex, avgColor, aspect };
}

function createRoundedRectGuideGeometry(width: number, height: number, radius: number): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  const hw = width * 0.5;
  const hh = height * 0.5;
  const r = Math.min(radius, hw * 0.4, hh * 0.4);
  shape.moveTo(-hw + r, -hh);
  shape.lineTo(hw - r, -hh);
  shape.quadraticCurveTo(hw, -hh, hw, -hh + r);
  shape.lineTo(hw, hh - r);
  shape.quadraticCurveTo(hw, hh, hw - r, hh);
  shape.lineTo(-hw + r, hh);
  shape.quadraticCurveTo(-hw, hh, -hw, hh - r);
  shape.lineTo(-hw, -hh + r);
  shape.quadraticCurveTo(-hw, -hh, -hw + r, -hh);
  const pts = shape.getPoints(64).map((pt) => new THREE.Vector3(pt.x, pt.y, 0));
  return new THREE.BufferGeometry().setFromPoints(pts);
}

export const SpatialViewport = forwardRef<SpatialViewportHandle, SpatialViewportProps>(
  function SpatialViewport(props, ref) {
    const mountRef = useRef<HTMLDivElement>(null);
    const propsRef = useRef(props);
    propsRef.current = props;

    const [contextLost, setContextLost] = useState(false);

    const apiRef = useRef<{
      captureSnapshot: () => string | null;
      resetCamera: () => void;
      enterVR: () => Promise<{ ok: boolean; message: string }>;
      syncSceneProps: () => void;
      rebuildGeometry: () => void;
      setCameraPreset: (angle: PositioningAngle) => void;
    } | null>(null);

    useImperativeHandle(ref, () => ({
      captureSnapshot: () => apiRef.current?.captureSnapshot() ?? null,
      resetCamera: () => apiRef.current?.resetCamera(),
      enterVR: async () =>
        (await apiRef.current?.enterVR()) ?? {
          ok: false,
          message: "3D viewport is still initializing.",
        },
    }));

    // Mount WebGLRenderer & scene once
    useEffect(() => {
      const container = mountRef.current;
      if (!container) return;

      const isSoftwareGl = detectSoftwareWebGL();
      const pixelRatio = isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2);

      const renderer = new THREE.WebGLRenderer({
        antialias: !isSoftwareGl,
        powerPreference: "high-performance",
        preserveDrawingBuffer: false,
      });
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.06;
      renderer.setPixelRatio(pixelRatio);
      renderer.setSize(container.clientWidth || 800, container.clientHeight || 500);
      renderer.domElement.style.display = "block";
      renderer.domElement.style.width = "100%";
      renderer.domElement.style.height = "100%";
      renderer.domElement.style.touchAction = "none";
      renderer.domElement.setAttribute("data-testid", "spatial-canvas");
      container.appendChild(renderer.domElement);

      const scene = new THREE.Scene();
      const bgColor = new THREE.Color("#090a0e");
      scene.background = bgColor;
      const fog = new THREE.FogExp2(bgColor.getHex(), 0.015);
      scene.fog = fog;

      // Subtle cool studio environment lighting
      const pmrem = new THREE.PMREMGenerator(renderer);
      const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
      scene.environment = envTex;
      pmrem.dispose();

      const hemi = new THREE.HemisphereLight(0xeef3ff, 0x161820, 0.9);
      scene.add(hemi);
      const keyLight = new THREE.DirectionalLight(0xf6f8ff, 1.15);
      keyLight.position.set(5, 8, 12);
      scene.add(keyLight);

      const camera = new THREE.PerspectiveCamera(
        44,
        Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight),
        0.1,
        140,
      );
      camera.position.set(0, 0.05, 10.6);

      const controls = new OrbitControls(camera, renderer.domElement);
      controls.enableDamping = !isSoftwareGl;
      controls.dampingFactor = 0.07;
      controls.minDistance = 2.0;
      controls.maxDistance = 30.0;
      controls.maxPolarAngle = Math.PI * 0.78;
      controls.minPolarAngle = Math.PI * 0.16;
      controls.target.set(0, 0, 0.5);
      controls.update();

      // Root scene group for spatial photo reconstruction
      const reconstructionGroup = new THREE.Group();
      scene.add(reconstructionGroup);

      // Subtle frosted rounded-rect guide plane (shown only in Stage 3 / 4)
      const originGuideMat = new THREE.LineBasicMaterial({
        color: 0xe6eefc,
        transparent: true,
        opacity: 0.24,
        depthWrite: false,
      });
      const originGuide = new THREE.LineLoop(
        createRoundedRectGuideGeometry(PLANE_WIDTH, 5.625, 0.31),
        originGuideMat,
      );
      originGuide.position.z = 0;
      reconstructionGroup.add(originGuide);

      // Serene silky ambient color wash sitting far behind the floating window
      const initAuraData = new Uint8Array([10, 12, 18, 255]);
      let auraTexture: THREE.DataTexture = new THREE.DataTexture(initAuraData, 1, 1, THREE.RGBAFormat);
      auraTexture.colorSpace = THREE.SRGBColorSpace;
      auraTexture.needsUpdate = true;

      let ambientMat = new THREE.ShaderMaterial({
        uniforms: {
          uAuraMap: { value: auraTexture },
          uOpacity: { value: 0.95 },
          uBgColor: { value: bgColor.clone() },
        },
        vertexShader: AMBIENT_VERTEX_SHADER,
        fragmentShader: AMBIENT_FRAGMENT_SHADER,
        transparent: true,
        depthWrite: false,
      });
      const ambientObj = new THREE.Mesh(
        new THREE.PlaneGeometry(PLANE_WIDTH * 5.2, PLANE_WIDTH * 3.2),
        ambientMat,
      );
      ambientObj.position.set(0, 0, -16);
      scene.add(ambientObj);

      // Shared dynamic geometry/material holders
      let photoTexture: THREE.Texture | null = null;
      let loadedTextureUrl = "";
      let inpaintedTexture: THREE.Texture | null = null;
      let loadedInpaintUrl = "";
      const stereoCam = new THREE.StereoCamera();
      stereoCam.eyeSep = 0.064 * 2.4; // Comfortably scaled IPD for 10-unit spatial frame
      let xrSessionActive = false;
      let xrPrevGroupZ = 0;
      let pointsObj: THREE.Points | null = null;
      let pointsMat: THREE.ShaderMaterial | null = null;
      let meshObj: THREE.Mesh | null = null;
      let meshMat: THREE.ShaderMaterial | null = null;
      let fgMeshObj: THREE.Mesh | null = null;
      let fgMeshMat: THREE.ShaderMaterial | null = null;
      let wireObj: THREE.LineSegments | null = null;
      let wireMat: THREE.LineBasicMaterial | null = null;
      let raysObj: THREE.LineSegments | null = null;
      let raysMat: THREE.LineBasicMaterial | null = null;
      let backdropObj: THREE.Mesh | null = null;
      let backdropMat: THREE.ShaderMaterial | null = null;
      let groundExtObj: THREE.Mesh | null = null;
      let groundExtMat: THREE.ShaderMaterial | null = null;
      let groundExtTex: THREE.DataTexture | null = null;
      let skyExtObj: THREE.Mesh | null = null;
      let skyExtMat: THREE.ShaderMaterial | null = null;
      let skyExtTex: THREE.DataTexture | null = null;

      // Mutable animation & camera state
      let disposed = false;
      let renderRafId = 0;
      let loopTimerId = 0;
      let pollTimerId = 0;
      let renderBusy = false;
      let renderDirty = false;
      let loopRunning = false;
      let lastTickTime = performance.now();

      let posProgress = propsRef.current.positionProgress;
      let bldProgress = propsRef.current.buildProgress;
      let spatialAmt = propsRef.current.spatialEnabled ? 1.0 : 0.0;
      let immersiveAmt = propsRef.current.immersionMode === "immersive" ? 1.0 : 0.0;

      let prevStage: PipelineStage = propsRef.current.stage;
      let prevCameraMode: CameraMode = propsRef.current.cameraMode;
      let prevImmersionMode: ImmersionMode = propsRef.current.immersionMode;
      let prevSpatialEnabled = propsRef.current.spatialEnabled;
      let lastReportedPos = -1;
      let lastReportedBld = -1;
      let buildCompleteSent = false;
      let parallaxTime = 0;

      // Camera transition target
      let transitionActive = false;
      let userOverrideOrbit = false;
      const transitionPos = new THREE.Vector3();
      const transitionTarget = new THREE.Vector3();

      // Vision Pro cursor-driven head-tracking parallax (Stage 5 Explore)
      let headParallaxX = 0;
      let headParallaxY = 0;
      let targetParallaxX = 0;
      let targetParallaxY = 0;

      // First-person base position & look offsets
      let baseExplorePos = new THREE.Vector3(0, 0.04, 10.6);
      let fpYaw = 0;
      let fpPitch = 0;
      let fpTargetYaw = 0;
      let fpTargetPitch = 0;
      let isDraggingLook = false;
      let lastPointerX = 0;
      let lastPointerY = 0;
      const keysDown = new Set<string>();

      function clearReconstructionObjects() {
        if (pointsObj) {
          reconstructionGroup.remove(pointsObj);
          pointsObj.geometry.dispose();
          pointsMat?.dispose();
          pointsObj = null;
          pointsMat = null;
        }
        if (meshObj) {
          reconstructionGroup.remove(meshObj);
          meshObj.geometry.dispose();
          meshMat?.dispose();
          meshObj = null;
          meshMat = null;
        }
        if (fgMeshObj) {
          reconstructionGroup.remove(fgMeshObj);
          // Shares mGeo buffer with meshObj; only dispose material.
          fgMeshMat?.dispose();
          fgMeshObj = null;
          fgMeshMat = null;
        }
        if (wireObj) {
          reconstructionGroup.remove(wireObj);
          wireObj.geometry.dispose();
          wireMat?.dispose();
          wireObj = null;
          wireMat = null;
        }
        if (raysObj) {
          reconstructionGroup.remove(raysObj);
          raysObj.geometry.dispose();
          raysMat?.dispose();
          raysObj = null;
          raysMat = null;
        }
        if (backdropObj) {
          reconstructionGroup.remove(backdropObj);
          backdropObj.geometry.dispose();
          backdropMat?.dispose();
          backdropObj = null;
          backdropMat = null;
        }
        if (groundExtObj) {
          reconstructionGroup.remove(groundExtObj);
          groundExtObj.geometry.dispose();
          groundExtMat?.dispose();
          groundExtTex?.dispose();
          groundExtObj = null;
          groundExtMat = null;
          groundExtTex = null;
        }
        if (skyExtObj) {
          reconstructionGroup.remove(skyExtObj);
          skyExtObj.geometry.dispose();
          skyExtMat?.dispose();
          skyExtTex?.dispose();
          skyExtObj = null;
          skyExtMat = null;
          skyExtTex = null;
        }
      }

      function computePresetCamera(angle: PositioningAngle, depthScale: number) {
        const zCenter = depthScale * 0.22;
        if (angle === "front") {
          _camPresetPos.set(0, 0.06, 11.4);
          _camPresetTarget.set(0, 0, zCenter);
        } else if (angle === "side") {
          _camPresetPos.set(10.8, 1.4, 5.2);
          _camPresetTarget.set(0, -0.04, zCenter);
        } else {
          // Serene hero 3/4 angle showcasing sculpted spatial relief
          _camPresetPos.set(6.8, 1.75, 10.6);
          _camPresetTarget.set(-0.15, -0.04, zCenter);
        }
      }

      function computeExploreDistance(immersion: ImmersionMode, depthScale: number, aspect: number): number {
        const planeH = PLANE_WIDTH / Math.max(0.4, aspect);
        // Generous breathing room around floating rounded glass window above bottom ornament dock
        const windowZ = Math.max(10.8, planeH * 1.56 + depthScale * 0.65);
        if (immersion === "immersive") {
          return Math.max(6.2, planeH * 0.86 + depthScale * 0.52);
        }
        return windowZ;
      }

      function startExploreCamera(snap = false) {
        const p = propsRef.current;
        const aspect = p.photo.aspect || 16 / 9;
        const targetZ = computeExploreDistance(p.immersionMode, p.depthScale, aspect);
        baseExplorePos.set(0, 0.04, targetZ);
        fpYaw = 0;
        fpPitch = 0;
        fpTargetYaw = 0;
        fpTargetPitch = 0;
        if (snap || isSoftwareGl) {
          camera.position.copy(baseExplorePos);
          headParallaxX = 0;
          headParallaxY = 0;
          targetParallaxX = 0;
          targetParallaxY = 0;
          _lookAtTarget.set(0, 0, p.depthScale * 0.14 * spatialAmt);
          camera.lookAt(_lookAtTarget);
        }
        controls.enabled = false;
        transitionActive = false;
      }

      function rebuildOriginGuide(aspect: number) {
        const planeH = PLANE_WIDTH / Math.max(0.4, aspect);
        const cornerWorld = planeH * 0.056;
        originGuide.geometry.dispose();
        originGuide.geometry = createRoundedRectGuideGeometry(PLANE_WIDTH, planeH, cornerWorld);
      }

      function ensurePhotoTexture(
        dataUrl: string,
        fallbackRgba: Uint8ClampedArray,
        fw: number,
        fh: number,
      ) {
        if (loadedTextureUrl === dataUrl && photoTexture) return;
        loadedTextureUrl = dataUrl;
        if (photoTexture) {
          photoTexture.dispose();
          photoTexture = null;
        }
        // Instant synchronous texture from decoded RGBA (zero black flash on mount)
        const seedTex = new THREE.DataTexture(
          new Uint8Array(fallbackRgba),
          fw,
          fh,
          THREE.RGBAFormat,
        );
        seedTex.flipY = true;
        seedTex.colorSpace = THREE.SRGBColorSpace;
        seedTex.minFilter = THREE.LinearFilter;
        seedTex.magFilter = THREE.LinearFilter;
        seedTex.needsUpdate = true;
        photoTexture = seedTex;

        // Upgrade seamlessly to full-resolution crisp photograph once decoded
        const loader = new THREE.TextureLoader();
        loader.load(dataUrl, (hiResTex) => {
          if (disposed || loadedTextureUrl !== dataUrl) {
            hiResTex.dispose();
            return;
          }
          hiResTex.colorSpace = THREE.SRGBColorSpace;
          hiResTex.anisotropy = renderer.capabilities.getMaxAnisotropy();
          hiResTex.needsUpdate = true;
          const oldTex = photoTexture;
          photoTexture = hiResTex;
          if (meshMat) meshMat.uniforms.uMap.value = hiResTex;
          if (fgMeshMat) fgMeshMat.uniforms.uMap.value = hiResTex;
          if (backdropMat && !inpaintedTexture) backdropMat.uniforms.uMap.value = hiResTex;
          if (oldTex && oldTex !== hiResTex) oldTex.dispose();
          requestRender();
        });
      }

      function rebuildGeometry() {
        const p = propsRef.current;
        if (!p.rgba || p.rgba.length === 0 || p.sampleWidth < 4 || p.sampleHeight < 4) {
          return;
        }

        clearReconstructionObjects();
        ensurePhotoTexture(p.photo.dataUrl, p.rgba, p.sampleWidth, p.sampleHeight);

        const aspect = p.sampleWidth / Math.max(1, p.sampleHeight);
        const planeH = PLANE_WIDTH / Math.max(0.4, aspect);
        rebuildOriginGuide(aspect);

        // Soft obsidian ambient tint matching photo atmosphere in SRGBColorSpace
        const edgeRgb = computeDominantEdgeColor(p.rgba, p.sampleWidth, p.sampleHeight);
        bgColor.setRGB(
          (edgeRgb.r * 0.14 + 9 * 0.86) / 255,
          (edgeRgb.g * 0.14 + 10 * 0.86) / 255,
          (edgeRgb.b * 0.14 + 14 * 0.86) / 255,
          THREE.SRGBColorSpace,
        );
        fog.color.copy(bgColor);
        ambientMat.uniforms.uBgColor.value.copy(bgColor);
        // Refresh silky 6x4 color aura texture for ghost-free studio room glow
        const nextAura = buildAmbientAuraTexture(p.rgba, p.sampleWidth, p.sampleHeight);
        auraTexture.dispose();
        auraTexture = nextAura;
        ambientMat.uniforms.uAuraMap.value = auraTexture;

        // Smooth high-frequency brightness spikes out of 3D vertex geometry so walls stay straight
        const geoDepthField = smoothMeshDepthField(p.depthField, p.sampleWidth, p.sampleHeight);

        // Full native micro-pixel cloud (up to 1920 cols = ~2M individual points in ultra)
        const maxPointCols = isSoftwareGl ? 360 : 1920;
        const pointStep = Math.max(1, Math.ceil(p.sampleWidth / maxPointCols));
        const cloud = computePointCloudData(
          p.rgba,
          p.sampleWidth,
          p.sampleHeight,
          geoDepthField,
          pointStep,
          PLANE_WIDTH,
          p.depthScale,
          Boolean(p.flatGround),
        );
        const ptUvs = new Float32Array(cloud.count * 2);
        let uvPtr = 0;
        for (let y = 0; y < p.sampleHeight; y += pointStep) {
          const v = p.sampleHeight > 1 ? y / (p.sampleHeight - 1) : 0.5;
          for (let x = 0; x < p.sampleWidth; x += pointStep) {
            const u = p.sampleWidth > 1 ? x / (p.sampleWidth - 1) : 0.5;
            ptUvs[uvPtr++] = u;
            ptUvs[uvPtr++] = 1 - v;
          }
        }

        const pGeo = new THREE.BufferGeometry();
        pGeo.setAttribute("position", new THREE.BufferAttribute(cloud.targetPositions, 3));
        pGeo.setAttribute("aFlatPos", new THREE.BufferAttribute(cloud.flatPositions, 3));
        pGeo.setAttribute("aColor", new THREE.BufferAttribute(cloud.colors, 3));
        pGeo.setAttribute("aDelay", new THREE.BufferAttribute(cloud.delays, 1));
        pGeo.setAttribute("aDepth", new THREE.BufferAttribute(cloud.depths, 1));
        pGeo.setAttribute("aScale", new THREE.BufferAttribute(cloud.pointScales, 1));
        pGeo.setAttribute("aUv", new THREE.BufferAttribute(ptUvs.subarray(0, cloud.count * 2), 2));
        pGeo.computeBoundingSphere();

        pointsMat = new THREE.ShaderMaterial({
          uniforms: {
            uProgress: { value: posProgress },
            uPointSize: { value: p.pointSize },
            uOpacity: { value: 1.0 },
            uPixelRatio: { value: pixelRatio },
            uBuildProgress: { value: bldProgress },
            uBuildActive: { value: 0.0 },
            uHybridMode: { value: 0.0 },
            uSpatialAmount: { value: spatialAmt },
            uImmersive: { value: immersiveAmt },
            uPlaneWidth: { value: PLANE_WIDTH },
            uAspect: { value: aspect },
            uUseRoundedMask: { value: 1.0 },
            uPortalWindow: { value: 1.0 },
          },
          vertexShader: POINTS_VERTEX_SHADER,
          fragmentShader: POINTS_FRAGMENT_SHADER,
          transparent: true,
          depthWrite: true,
        });

        pointsObj = new THREE.Points(pGeo, pointsMat);
        pointsObj.frustumCulled = false;
        reconstructionGroup.add(pointsObj);

        // Whisper-delicate pearl-white optical depth rays (Stage 3 only)
        const rayStep = Math.max(12, Math.floor(p.sampleWidth / 11));
        const rayPositions: number[] = [];
        for (let y = 0; y < p.sampleHeight; y += rayStep) {
          const v = p.sampleHeight > 1 ? y / (p.sampleHeight - 1) : 0.5;
          const fy = (0.5 - v) * planeH;
          for (let x = 0; x < p.sampleWidth; x += rayStep) {
            const u = p.sampleWidth > 1 ? x / (p.sampleWidth - 1) : 0.5;
            const fx = (u - 0.5) * PLANE_WIDTH;
            const d = geoDepthField[y * p.sampleWidth + x] ?? 0;
            rayPositions.push(fx, fy, 0, fx, fy, (d - 0.35) * p.depthScale);
          }
        }
        const rayGeo = new THREE.BufferGeometry();
        rayGeo.setAttribute("position", new THREE.Float32BufferAttribute(rayPositions, 3));
        raysMat = new THREE.LineBasicMaterial({
          color: 0xdbe7f5,
          transparent: true,
          opacity: 0.14,
          depthWrite: false,
        });
        raysObj = new THREE.LineSegments(rayGeo, raysMat);
        reconstructionGroup.add(raysObj);

        // Soft optical out-of-focus backing plate behind the spatial relief mesh
        const bdGeo = new THREE.PlaneGeometry(PLANE_WIDTH * 1.06, planeH * 1.06, 48, 8);
        backdropMat = new THREE.ShaderMaterial({
          uniforms: {
            uMap: { value: photoTexture },
            uOpacity: { value: 0.0 },
            uAspect: { value: aspect },
            uImmersive: { value: immersiveAmt },
            uPortalWindow: { value: 1.0 },
            uPlaneWidth: { value: PLANE_WIDTH },
          },
          vertexShader: BACKDROP_VERTEX_SHADER,
          fragmentShader: BACKDROP_FRAGMENT_SHADER,
          transparent: true,
          depthWrite: false,
        });
        backdropObj = new THREE.Mesh(bdGeo, backdropMat);
        backdropObj.position.z = -p.depthScale * 0.38;
        reconstructionGroup.add(backdropObj);

        // Upgrade backdrop plate automatically with OpenCV Telea inpainted background
        if (p.inpaintedBackdropDataUrl) {
          if (loadedInpaintUrl !== p.inpaintedBackdropDataUrl || !inpaintedTexture) {
            const urlToLoad = p.inpaintedBackdropDataUrl;
            loadedInpaintUrl = urlToLoad;
            const inpLoader = new THREE.TextureLoader();
            inpLoader.load(urlToLoad, (tex) => {
              if (disposed || loadedInpaintUrl !== urlToLoad) {
                tex.dispose();
                return;
              }
              tex.colorSpace = THREE.SRGBColorSpace;
              tex.minFilter = THREE.LinearFilter;
              tex.magFilter = THREE.LinearFilter;
              tex.needsUpdate = true;
              const prev = inpaintedTexture;
              inpaintedTexture = tex;
              if (backdropMat) backdropMat.uniforms.uMap.value = tex;
              if (prev && prev !== tex) prev.dispose();
              requestRender();
            });
          } else if (inpaintedTexture) {
            backdropMat.uniforms.uMap.value = inpaintedTexture;
          }
        }

        // High-density indexed displaced spatial relief mesh (crisp edges & silhouettes)
        const targetMeshWidth = isSoftwareGl ? 220 : 480;
        const meshDepth = downsampleDepthField(
          geoDepthField,
          p.sampleWidth,
          p.sampleHeight,
          targetMeshWidth,
        );
        const meshData = buildDepthMeshGeometryData(
          meshDepth.width,
          meshDepth.height,
          meshDepth.field,
          {
            planeWidth: PLANE_WIDTH,
            depthScale: p.depthScale,
            edgeStretchLimit: 0.18,
            flatGround: Boolean(p.flatGround),
          },
        );
        const mGeo = new THREE.BufferGeometry();
        mGeo.setAttribute("position", new THREE.BufferAttribute(meshData.positions, 3));
        mGeo.setAttribute("uv", new THREE.BufferAttribute(meshData.uvs, 2));
        mGeo.setAttribute("aEdgeFade", new THREE.BufferAttribute(meshData.edgeFade, 1));
        mGeo.setAttribute("aDepth", new THREE.BufferAttribute(meshData.depths, 1));
        mGeo.setIndex(new THREE.BufferAttribute(meshData.indices, 1));
        mGeo.computeVertexNormals();
        mGeo.computeBoundingSphere();

        meshMat = new THREE.ShaderMaterial({
          uniforms: {
            uMap: { value: photoTexture },
            uOpacity: { value: 1.0 },
            uBuildProgress: { value: bldProgress },
            uAspect: { value: aspect },
            uImmersive: { value: immersiveAmt },
            uPortalWindow: { value: 1.0 },
            uRimEnabled: { value: 1.0 },
            uSpatialAmount: { value: spatialAmt },
            uPlaneWidth: { value: PLANE_WIDTH },
            uFogColor: { value: bgColor.clone() },
            uFogDensity: { value: fog.density },
            uFocusDepth: { value: 0.56 },
            uDofStrength: { value: 0.42 },
            // Layer 1 (Midground relief plane — full depth base up to foreground handoff)
            uLayerMin: { value: 0.0 },
            uLayerMax: { value: 0.72 },
            uLayerFeather: { value: 0.075 },
          },
          vertexShader: MESH_VERTEX_SHADER,
          fragmentShader: MESH_FRAGMENT_SHADER,
          transparent: true,
          side: THREE.DoubleSide,
        });

        meshObj = new THREE.Mesh(mGeo, meshMat);
        meshObj.renderOrder = 1;
        reconstructionGroup.add(meshObj);

        // Layer 2 (Foreground floating LDI plane — crisp depth separation over Midground & inpainted Background)
        fgMeshMat = meshMat.clone();
        fgMeshMat.uniforms.uMap = { value: photoTexture };
        fgMeshMat.uniforms.uLayerMin = { value: 0.62 };
        fgMeshMat.uniforms.uLayerMax = { value: 1.0 };
        fgMeshMat.uniforms.uLayerFeather = { value: 0.065 };
        fgMeshMat.uniforms.uDofStrength = { value: 0.32 };
        fgMeshObj = new THREE.Mesh(mGeo, fgMeshMat);
        fgMeshObj.position.z = 0.025 * p.depthScale;
        fgMeshObj.renderOrder = 2;
        reconstructionGroup.add(fgMeshObj);

        // Seamless Ground Extension Plane (matches grass, tiles, wood, water, sand, road)
        // Attached flush at the bottom edge of the reconstructed mesh and extending beneath the viewer.
        let bottomSumY = 0;
        let bottomSumZ = 0;
        let topSumY = 0;
        let topSumZ = 0;
        const mw = meshDepth.width;
        const mh = meshDepth.height;
        const sampleStrideX = Math.max(1, Math.floor(mw / 32));
        let edgeCount = 0;
        for (let x = 0; x < mw; x += sampleStrideX) {
          const bIdx = ((mh - 1) * mw + x) * 3;
          const tIdx = x * 3;
          bottomSumY += meshData.positions[bIdx + 1];
          bottomSumZ += meshData.positions[bIdx + 2];
          topSumY += meshData.positions[tIdx + 1];
          topSumZ += meshData.positions[tIdx + 2];
          edgeCount++;
        }
        const avgBottomY = edgeCount > 0 ? bottomSumY / edgeCount : -planeH * 0.5;
        const avgBottomZ = edgeCount > 0 ? bottomSumZ / edgeCount : 0;
        const avgTopY = edgeCount > 0 ? topSumY / edgeCount : planeH * 0.5;
        const avgTopZ = edgeCount > 0 ? topSumZ / edgeCount : -p.depthScale * 0.5;

        const gStrip = buildSeamlessStripTexture(p.rgba, p.sampleWidth, p.sampleHeight, "bottom");
        groundExtTex = gStrip.texture;
        const gWidth = PLANE_WIDTH * 8.0;
        const gDepth = 56.0;
        const tileWorldW = PLANE_WIDTH * 0.92;
        const tileWorldH = tileWorldW / gStrip.aspect;
        const repeatX = gWidth / Math.max(0.5, tileWorldW);
        const repeatZ = gDepth / Math.max(0.5, tileWorldH);
        const gGeo = new THREE.PlaneGeometry(gWidth, gDepth, 1, 1);
        groundExtMat = new THREE.ShaderMaterial({
          uniforms: {
            uStripMap: { value: groundExtTex },
            uFadeColor: { value: gStrip.avgColor.clone() },
            uAvgColor: { value: gStrip.avgColor.clone() },
            uRepeat: { value: new THREE.Vector2(repeatX, repeatZ) },
            uOpacity: { value: p.flatGround ? 1.0 : 0.0 },
            uPixelMode: { value: p.renderMode === "points" ? 1.0 : 0.0 },
          },
          vertexShader: /* glsl */ `
            varying vec2 vUv;
            void main() {
              vUv = uv;
              gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
            }
          `,
          fragmentShader: /* glsl */ `
            uniform sampler2D uStripMap;
            uniform vec3 uFadeColor;
            uniform vec3 uAvgColor;
            uniform vec2 uRepeat;
            uniform float uOpacity;
            uniform float uPixelMode;
            varying vec2 vUv;
            void main() {
              vec2 uvBase = vUv;
              float dotMask = 1.0;
              if (uPixelMode > 0.5) {
                // Non-repeating photographic micro-grain (zero moiré interference waves!)
                float n = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
                dotMask = mix(0.84, 1.0, n);
              }
              // Exact 1:1 isotropic world-meter UV scale prevents grass/tile stretching.
              vec2 uvA = vec2(uvBase.x * uRepeat.x, (1.0 - uvBase.y) * uRepeat.y);
              vec2 uvB = vec2(uvBase.x * uRepeat.x * 0.53 + 0.37, (1.0 - uvBase.y) * uRepeat.y * 0.53 + 0.19);
              vec3 texA = texture2D(uStripMap, uvA).rgb;
              vec3 texB = texture2D(uStripMap, uvB).rgb;
              vec3 col = mix(texA, texB, 0.32);
              vec3 matched = mix(uAvgColor, col, 0.92);

              // Feather ALL outer edges softly (left, right, near, and especially far back horizon)
              // so the extended grass/floor dissolves seamlessly into the atmosphere with zero hard lines.
              float radialX = abs(vUv.x - 0.5) * 2.0;
              float sideFade = 1.0 - smoothstep(0.45, 0.96, radialX);
              float nearFade = smoothstep(0.0, 0.14, vUv.y);
              float backFade = 1.0 - smoothstep(0.58, 0.98, vUv.y);
              float outerFade = sideFade * nearFade * backFade;
              vec3 finalCol = mix(uFadeColor, matched, mix(0.55, 1.0, backFade));
              float alpha = uOpacity * outerFade * dotMask;
              if (alpha < 0.015) discard;
              gl_FragColor = vec4(finalCol, alpha);
              #include <colorspace_fragment>
            }
          `,
          transparent: true,
          depthWrite: true,
          side: THREE.DoubleSide,
        });
        groundExtObj = new THREE.Mesh(gGeo, groundExtMat);
        groundExtObj.rotation.x = -Math.PI / 2;
        groundExtObj.position.set(0, avgBottomY - 0.005, avgBottomZ + gDepth * 0.5 - 8.5);
        groundExtObj.renderOrder = 0;
        groundExtObj.visible = Boolean(p.flatGround);
        reconstructionGroup.add(groundExtObj);

        // Full 360° Seamless Sky / Ceiling Canopy Sphere (zero black horizon gap!)
        const sStrip = buildSeamlessStripTexture(p.rgba, p.sampleWidth, p.sampleHeight, "top");
        skyExtTex = sStrip.texture;
        const zenithCol = sStrip.avgColor.clone().multiplyScalar(0.92);
        const horizonCol = sStrip.avgColor.clone().lerp(new THREE.Color().setRGB(0.86, 0.92, 0.98, THREE.SRGBColorSpace), 0.12);
        const skyGeo = new THREE.SphereGeometry(58, 40, 24);
        skyExtMat = new THREE.ShaderMaterial({
          uniforms: {
            uStripMap: { value: skyExtTex },
            uHorizonColor: { value: horizonCol },
            uZenithColor: { value: zenithCol },
            uGroundColor: { value: gStrip.avgColor.clone().multiplyScalar(0.85) },
            uOpacity: { value: p.flatGround ? 1.0 : 0.0 },
            uPixelMode: { value: p.renderMode === "points" ? 1.0 : 0.0 },
          },
          vertexShader: /* glsl */ `
            varying vec2 vUv;
            varying vec3 vLocalDir;
            void main() {
              vUv = uv;
              vLocalDir = normalize(position);
              gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
            }
          `,
          fragmentShader: /* glsl */ `
            uniform sampler2D uStripMap;
            uniform vec3 uHorizonColor;
            uniform vec3 uZenithColor;
            uniform vec3 uGroundColor;
            uniform float uOpacity;
            uniform float uPixelMode;
            varying vec2 vUv;
            varying vec3 vLocalDir;
            void main() {
              vec2 sampleUv = vUv;
              float dirY = vLocalDir.y;
              float dotMask = 1.0;
              if (uPixelMode > 0.5) {
                // Non-repeating photographic micro-grain across the 360° sky/ceiling dome (zero moiré!)
                float n = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
                dotMask = mix(0.86, 1.0, n);
              }
              float y = dirY;
              vec3 finalCol;
              if (y >= 0.0) {
                float elev = clamp(y, 0.0, 1.0);
                // Smoothly blend top-edge color (zero hard mountain-tip ghosts!)
                vec3 grad = mix(uHorizonColor, uZenithColor, pow(elev, 0.65));
                vec3 texSoft = (
                  texture2D(uStripMap, vec2(sampleUv.x * 2.0, 0.5)).rgb +
                  texture2D(uStripMap, vec2(sampleUv.x * 2.0 + 0.04, 0.5)).rgb +
                  texture2D(uStripMap, vec2(sampleUv.x * 2.0 - 0.04, 0.5)).rgb
                ) / 3.0;
                finalCol = mix(grad, texSoft, 0.24 * (1.0 - elev * 0.5));
              } else {
                // Seamless horizon-to-ground fill eliminates any dark band behind the photo
                float below = clamp(-y * 3.2, 0.0, 1.0);
                finalCol = mix(uHorizonColor, uGroundColor, smoothstep(0.0, 1.0, below));
              }
              gl_FragColor = vec4(finalCol, uOpacity * dotMask);
              #include <colorspace_fragment>
            }
          `,
          transparent: true,
          depthWrite: false,
          side: THREE.BackSide,
        });
        skyExtObj = new THREE.Mesh(skyGeo, skyExtMat);
        skyExtObj.position.set(0, avgTopY * 0.15, avgTopZ);
        skyExtObj.renderOrder = -2;
        skyExtObj.visible = Boolean(p.flatGround);
        reconstructionGroup.add(skyExtObj);

        // Delicate silver-white architectural wireframe scaffold
        const wireStride = Math.max(4, Math.floor(meshDepth.width / 32));
        const wireVerts: number[] = [];
        const maxWireJump = 0.28;
        for (let y = 0; y < meshDepth.height; y += wireStride) {
          for (let x = 0; x < meshDepth.width - wireStride; x += wireStride) {
            const idxA = y * meshDepth.width + x;
            const idxB = idxA + wireStride;
            if (Math.abs(meshDepth.field[idxA] - meshDepth.field[idxB]) > maxWireJump) continue;
            const a = idxA * 3;
            const b = idxB * 3;
            wireVerts.push(
              meshData.positions[a], meshData.positions[a + 1], meshData.positions[a + 2] + 0.025,
              meshData.positions[b], meshData.positions[b + 1], meshData.positions[b + 2] + 0.025,
            );
          }
        }
        for (let x = 0; x < meshDepth.width; x += wireStride) {
          for (let y = 0; y < meshDepth.height - wireStride; y += wireStride) {
            const idxA = y * meshDepth.width + x;
            const idxB = (y + wireStride) * meshDepth.width + x;
            if (Math.abs(meshDepth.field[idxA] - meshDepth.field[idxB]) > maxWireJump) continue;
            const a = idxA * 3;
            const b = idxB * 3;
            wireVerts.push(
              meshData.positions[a], meshData.positions[a + 1], meshData.positions[a + 2] + 0.025,
              meshData.positions[b], meshData.positions[b + 1], meshData.positions[b + 2] + 0.025,
            );
          }
        }
        const wireGeo = new THREE.BufferGeometry();
        wireGeo.setAttribute("position", new THREE.Float32BufferAttribute(wireVerts, 3));
        wireMat = new THREE.LineBasicMaterial({
          color: 0xe4ecfa,
          transparent: true,
          opacity: 0.22,
          depthWrite: false,
        });
        wireObj = new THREE.LineSegments(wireGeo, wireMat);
        reconstructionGroup.add(wireObj);

        applyVisualWeights();
        requestRender();
      }

      function applyVisualWeights() {
        const p = propsRef.current;
        const activeSpatial = p.stage === "explore" ? spatialAmt : 1.0;
        const activeImmersive =
          p.stage === "explore" && p.cameraMode === "explore" ? immersiveAmt : 0.0;
        const isPortalWindow =
          p.stage === "explore" &&
            p.cameraMode === "explore" &&
            immersiveAmt < 0.35 &&
            !p.flatGround &&
            !p.freeWalk
            ? 1.0
            : 0.0;

        if (pointsMat && pointsObj) {
          pointsMat.uniforms.uProgress.value =
            p.stage === "positioning" ? posProgress : 1.0;
          pointsMat.uniforms.uPointSize.value = p.pointSize;
          pointsMat.uniforms.uBuildProgress.value =
            p.stage === "building" ? bldProgress : 0.0;
          pointsMat.uniforms.uBuildActive.value = p.stage === "building" ? 1.0 : 0.0;
          pointsMat.uniforms.uSpatialAmount.value = activeSpatial;
          pointsMat.uniforms.uImmersive.value = activeImmersive;
          pointsMat.uniforms.uUseRoundedMask.value =
            p.stage === "positioning" || p.flatGround || p.freeWalk ? 0.0 : 1.0;
          pointsMat.uniforms.uPortalWindow.value = isPortalWindow;

          const isHybrid = p.stage === "explore" && p.renderMode === "hybrid";
          pointsMat.uniforms.uHybridMode.value = isHybrid ? 1.0 : 0.0;
          pointsMat.depthWrite = !isHybrid;

          let ptOpacity = 0;
          if (p.stage === "positioning" || p.stage === "building") {
            ptOpacity = 1.0;
          } else if (p.stage === "explore") {
            if (p.renderMode === "points") ptOpacity = 1.0;
            else if (p.renderMode === "hybrid") ptOpacity = 0.44;
          }
          pointsMat.uniforms.uOpacity.value = ptOpacity;
          pointsObj.visible = ptOpacity > 0.01;
        }

        if (meshMat && meshObj) {
          let mOpacity = 0;
          let mBuild = 1.0;
          if (p.stage === "building") {
            mOpacity = 1.0;
            mBuild = bldProgress;
          } else if (p.stage === "explore") {
            if (p.renderMode === "mesh" || p.renderMode === "hybrid") {
              mOpacity = 1.0;
              mBuild = 1.0;
            }
          }
          if (photoTexture && meshMat.uniforms.uMap.value !== photoTexture) {
            meshMat.uniforms.uMap.value = photoTexture;
          }
          meshMat.uniforms.uOpacity.value = mOpacity;
          meshMat.uniforms.uBuildProgress.value = mBuild;
          meshMat.uniforms.uSpatialAmount.value = activeSpatial;
          meshMat.uniforms.uImmersive.value = activeImmersive;
          meshMat.uniforms.uPortalWindow.value = isPortalWindow;
          meshMat.uniforms.uRimEnabled.value =
            p.stage === "explore" && p.cameraMode === "explore" ? 1.0 : 0.35;
          meshObj.visible = mOpacity > 0.01;

          if (fgMeshMat && fgMeshObj) {
            if (photoTexture && fgMeshMat.uniforms.uMap.value !== photoTexture) {
              fgMeshMat.uniforms.uMap.value = photoTexture;
            }
            fgMeshMat.uniforms.uOpacity.value = mOpacity;
            fgMeshMat.uniforms.uBuildProgress.value = mBuild;
            fgMeshMat.uniforms.uSpatialAmount.value = activeSpatial;
            fgMeshMat.uniforms.uImmersive.value = activeImmersive;
            fgMeshMat.uniforms.uPortalWindow.value = isPortalWindow;
            fgMeshMat.uniforms.uRimEnabled.value =
              p.stage === "explore" && p.cameraMode === "explore" ? 1.0 : 0.35;
            fgMeshObj.position.z = 0.025 * p.depthScale * activeSpatial;
            fgMeshObj.visible = mOpacity > 0.01;
          }
        }

        if (backdropMat && backdropObj) {
          const preferredBackdrop = inpaintedTexture ?? photoTexture;
          if (preferredBackdrop && backdropMat.uniforms.uMap.value !== preferredBackdrop) {
            backdropMat.uniforms.uMap.value = preferredBackdrop;
          }
          // Soft optical blur behind foreground silhouettes in Explore mode (zero black holes!)
          let bdOpacity = 0;
          if (
            p.stage === "explore" &&
            (p.renderMode === "mesh" || p.renderMode === "hybrid") &&
            p.cameraMode === "explore"
          ) {
            bdOpacity = 0.96 * activeSpatial;
          }
          backdropMat.uniforms.uOpacity.value = bdOpacity;
          backdropMat.uniforms.uImmersive.value = activeImmersive;
          backdropMat.uniforms.uPortalWindow.value = isPortalWindow;
          backdropObj.position.z = -p.depthScale * 0.38 * activeSpatial - 0.04;
          backdropObj.visible = bdOpacity > 0.02;
        }

        // Seamless Ground Extension & Overhead Sky/Ceiling Canopy (Flat Land mode only)
        const showEnvExt = Boolean(p.flatGround) && p.stage === "explore" && activeSpatial > 0.05;
        const isPurePixels = p.renderMode === "points" ? 1.0 : 0.0;
        if (groundExtMat && groundExtObj) {
          groundExtMat.uniforms.uOpacity.value = showEnvExt ? activeSpatial : 0.0;
          groundExtMat.uniforms.uPixelMode.value = isPurePixels;
          groundExtObj.visible = showEnvExt;
        }
        if (skyExtMat && skyExtObj) {
          skyExtMat.uniforms.uOpacity.value = showEnvExt ? activeSpatial : 0.0;
          skyExtMat.uniforms.uPixelMode.value = isPurePixels;
          skyExtObj.visible = showEnvExt;
        }

        // Silky ambient light wash behind floating window (dimmed when full sky dome is active)
        ambientMat.uniforms.uOpacity.value = showEnvExt
          ? 0.0
          : p.stage === "explore" && p.cameraMode === "orbit"
            ? 0.65
            : 0.96;

        if (wireMat && wireObj) {
          let wOpacity = 0;
          if (p.stage === "building") {
            wOpacity =
              Math.sin(Math.min(1, bldProgress) * Math.PI) * 0.32 +
              (1 - bldProgress) * 0.1;
          } else if (p.stage === "explore" && p.renderMode === "wireframe") {
            wOpacity = 0.72;
          } else if (p.stage === "explore" && p.renderMode === "hybrid") {
            wOpacity = 0.16;
          }
          wireMat.opacity = wOpacity;
          wireObj.visible = wOpacity > 0.01;
        }

        if (raysMat && raysObj) {
          const rOpacity =
            p.stage === "positioning" ? Math.min(0.16, posProgress * 0.2) : 0;
          raysMat.opacity = rOpacity;
          raysObj.visible = rOpacity > 0.01;
        }

        originGuideMat.opacity =
          p.stage === "positioning" ? 0.24 : p.stage === "building" ? 0.1 : 0.0;
        originGuide.visible = originGuideMat.opacity > 0.01;
      }

      function setCameraPreset(angle: PositioningAngle) {
        userOverrideOrbit = false;
        computePresetCamera(angle, propsRef.current.depthScale);
        transitionPos.copy(_camPresetPos);
        transitionTarget.copy(_camPresetTarget);
        controls.enabled = true;
        transitionActive = true;
        ensureLoopRunning();
      }

      function syncSceneProps() {
        const p = propsRef.current;
        let forceImmediateDraw = false;

        if (p.stage === "explore") {
          posProgress = 1.0;
          bldProgress = 1.0;
        }

        // Handle Stage transitions
        if (p.stage !== prevStage) {
          prevStage = p.stage;
          forceImmediateDraw = true;
          if (p.stage === "positioning") {
            posProgress = p.positionProgress;
            lastReportedPos = -1;
            setCameraPreset(p.positioningAngle);
          } else if (p.stage === "building") {
            bldProgress = p.buildProgress;
            lastReportedBld = -1;
            buildCompleteSent = false;
            setCameraPreset("threeQuarter");
          } else if (p.stage === "explore") {
            posProgress = 1.0;
            bldProgress = 1.0;
            spatialAmt = p.spatialEnabled ? 1.0 : 0.0;
            immersiveAmt = p.immersionMode === "immersive" ? 1.0 : 0.0;
            if (p.cameraMode === "explore") {
              startExploreCamera(true);
            } else {
              setCameraPreset("threeQuarter");
              if (isSoftwareGl) {
                camera.position.copy(_camPresetPos);
                controls.target.copy(_camPresetTarget);
                controls.update();
                transitionActive = false;
              }
            }
          }
          prevCameraMode = p.cameraMode;
          prevImmersionMode = p.immersionMode;
          prevSpatialEnabled = p.spatialEnabled;
        }

        // Handle CameraMode switch (Explore <-> Orbit)
        if (p.stage === "explore" && p.cameraMode !== prevCameraMode) {
          prevCameraMode = p.cameraMode;
          forceImmediateDraw = true;
          if (p.cameraMode === "explore") {
            immersiveAmt = p.immersionMode === "immersive" ? 1.0 : 0.0;
            startExploreCamera(true);
          } else {
            setCameraPreset("threeQuarter");
            if (isSoftwareGl) {
              camera.position.copy(_camPresetPos);
              controls.target.copy(_camPresetTarget);
              controls.update();
              transitionActive = false;
            }
          }
        }

        // Handle Window <-> Immersive switch
        if (p.immersionMode !== prevImmersionMode) {
          prevImmersionMode = p.immersionMode;
          if (p.stage === "explore" && p.cameraMode === "explore") {
            const aspect = p.photo.aspect || 16 / 9;
            baseExplorePos.z = computeExploreDistance(p.immersionMode, p.depthScale, aspect);
            if (isSoftwareGl) {
              immersiveAmt = p.immersionMode === "immersive" ? 1.0 : 0.0;
              camera.position.copy(baseExplorePos);
              _lookAtTarget.set(0, 0, p.depthScale * 0.14 * spatialAmt);
              camera.lookAt(_lookAtTarget);
              forceImmediateDraw = true;
            }
          }
        }

        // Handle 2D <-> Spatial toggle
        if (p.spatialEnabled !== prevSpatialEnabled) {
          prevSpatialEnabled = p.spatialEnabled;
          if (isSoftwareGl) {
            spatialAmt = p.spatialEnabled ? 1.0 : 0.0;
            forceImmediateDraw = true;
          }
        }

        if (p.stage === "positioning" && !p.isPlayingPosition) {
          posProgress = p.positionProgress;
        }
        if (p.stage === "building" && !p.isPlayingBuild) {
          bldProgress = p.buildProgress;
        }

        applyVisualWeights();

        if (forceImmediateDraw) {
          if (controls.enabled) controls.update();
          renderOnce();
        }

        if (shouldKeepLooping()) {
          ensureLoopRunning();
        } else {
          requestRender();
        }
      }

      function shouldKeepLooping(): boolean {
        const p = propsRef.current;
        if (p.stage === "positioning" && p.isPlayingPosition && posProgress < 1) return true;
        if (p.stage === "building" && p.isPlayingBuild && bldProgress < 1) return true;
        if (transitionActive) return true;

        if (p.stage === "explore") {
          const targetSpatial = p.spatialEnabled ? 1.0 : 0.0;
          const targetImm = p.immersionMode === "immersive" ? 1.0 : 0.0;
          if (Math.abs(spatialAmt - targetSpatial) > 0.002) return true;
          if (Math.abs(immersiveAmt - targetImm) > 0.002) return true;
        }

        if (p.stage === "explore" && p.cameraMode === "explore") {
          const aspect = p.photo.aspect || 16 / 9;
          const goalZ = computeExploreDistance(p.immersionMode, p.depthScale, aspect);
          if (Math.abs(camera.position.z - goalZ) > 0.01 && !isSoftwareGl) return true;
          if (keysDown.size > 0) return true;
          if (
            Math.abs(headParallaxX - targetParallaxX) > 0.002 ||
            Math.abs(headParallaxY - targetParallaxY) > 0.002 ||
            Math.abs(fpYaw - fpTargetYaw) > 0.001 ||
            Math.abs(fpPitch - fpTargetPitch) > 0.001
          ) {
            return true;
          }
          if (p.autoParallax && !isSoftwareGl) return true;
        }
        return false;
      }

      function afterDraw(cb: () => void, isLoop: boolean) {
        const gl = renderer.getContext() as WebGL2RenderingContext;
        const schedule = (fn: () => void, ms: number) => {
          if (isLoop) {
            window.clearTimeout(loopTimerId);
            loopTimerId = window.setTimeout(fn, ms);
          } else {
            window.clearTimeout(pollTimerId);
            pollTimerId = window.setTimeout(fn, ms);
          }
        };
        if (!gl || typeof gl.fenceSync !== "function") {
          schedule(cb, 80);
          return;
        }
        const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        gl.flush();
        let polls = 0;
        const poll = () => {
          if (disposed) {
            if (sync) gl.deleteSync(sync);
            return;
          }
          polls++;
          const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
          if (state === gl.UNSIGNALED && polls < 12) {
            schedule(poll, 5);
          } else {
            if (sync) gl.deleteSync(sync);
            schedule(cb, 80);
          }
        };
        schedule(poll, 5);
      }

      function stepSimulation(dt: number) {
        const p = propsRef.current;

        // Smooth morph for 2D <-> Spatial & Window <-> Immersive
        const targetSpatial = p.spatialEnabled ? 1.0 : 0.0;
        const targetImm = p.immersionMode === "immersive" ? 1.0 : 0.0;
        const morphRate = 1 - Math.exp(-6.2 * dt);
        spatialAmt += (targetSpatial - spatialAmt) * morphRate;
        immersiveAmt += (targetImm - immersiveAmt) * morphRate;
        if (Math.abs(spatialAmt - targetSpatial) < 0.002) spatialAmt = targetSpatial;
        if (Math.abs(immersiveAmt - targetImm) < 0.002) immersiveAmt = targetImm;

        // Stage 3: pixel flight playback
        if (p.stage === "positioning" && p.isPlayingPosition) {
          posProgress = Math.min(1, posProgress + dt * 0.28);
          if (Math.abs(posProgress - lastReportedPos) > 0.02 || posProgress >= 1) {
            lastReportedPos = posProgress;
            p.onPositionProgressChange?.(posProgress);
          }
        }

        // Stage 4: optical spatial construction sweep
        if (p.stage === "building" && p.isPlayingBuild) {
          bldProgress = Math.min(1, bldProgress + dt * 0.36);
          if (Math.abs(bldProgress - lastReportedBld) > 0.02 || bldProgress >= 1) {
            lastReportedBld = bldProgress;
            p.onBuildProgressChange?.(bldProgress);
          }
          if (bldProgress >= 1 && !buildCompleteSent) {
            buildCompleteSent = true;
            p.onBuildComplete?.();
          }
        }

        // Scripted damped camera transitions (Stage 3/4 & Orbit)
        if (transitionActive && !userOverrideOrbit && controls.enabled) {
          const factor = 1 - Math.exp(-4.2 * dt);
          camera.position.lerp(transitionPos, factor);
          controls.target.lerp(transitionTarget, factor);
          if (
            camera.position.distanceTo(transitionPos) < 0.03 &&
            controls.target.distanceTo(transitionTarget) < 0.03
          ) {
            camera.position.copy(transitionPos);
            controls.target.copy(transitionTarget);
            transitionActive = false;
          }
        }

        if (controls.enabled) {
          controls.update();
        }

        // Stage 5: Apple Vision Pro spatial viewing + cursor head-tracking parallax
        if (p.stage === "explore" && p.cameraMode === "explore") {
          const aspect = p.photo.aspect || 16 / 9;
          const desiredZ = computeExploreDistance(p.immersionMode, p.depthScale, aspect);
          const posSmooth = 1 - Math.exp(-5.5 * dt);
          const lookSmooth = 1 - Math.exp(-9.0 * dt);

          fpYaw += (fpTargetYaw - fpYaw) * lookSmooth;
          fpPitch += (fpTargetPitch - fpPitch) * lookSmooth;

          // Subtle head-tracking eye drift around center
          headParallaxX += (targetParallaxX - headParallaxX) * posSmooth;
          headParallaxY += (targetParallaxY - headParallaxY) * posSmooth;

          // Smooth keyboard movement adjusts baseExplorePos
          const speed = 4.2 * dt;
          _forward.set(0, 0, -1).applyQuaternion(camera.quaternion);
          _right.crossVectors(_forward, _up).normalize();
          _v1.set(0, 0, 0);

          if (keysDown.has("KeyW") || keysDown.has("ArrowUp")) _v1.add(_forward);
          if (keysDown.has("KeyS") || keysDown.has("ArrowDown")) _v1.sub(_forward);
          if (keysDown.has("KeyD") || keysDown.has("ArrowRight")) _v1.add(_right);
          if (keysDown.has("KeyA") || keysDown.has("ArrowLeft")) _v1.sub(_right);
          if (keysDown.has("KeyE") || keysDown.has("Space")) _v1.y += 1;
          if (keysDown.has("KeyQ") || keysDown.has("ShiftLeft") || keysDown.has("ShiftRight")) {
            _v1.y -= 1;
          }

          if (_v1.lengthSq() > 0.0001) {
            _v1.normalize().multiplyScalar(speed);
            baseExplorePos.add(_v1);
          } else {
            // Gently ease Z when toggling between Window and Immersive
            baseExplorePos.z += (desiredZ - baseExplorePos.z) * posSmooth;
          }

          if (p.autoParallax && !p.freeWalk && !isSoftwareGl && !isDraggingLook && keysDown.size === 0) {
            parallaxTime += dt * 0.6;
            targetParallaxX = Math.sin(parallaxTime) * 0.85;
            targetParallaxY = Math.sin(parallaxTime * 0.7) * 0.25;
          }

          const isWalk = Boolean(p.freeWalk);
          const clamped = clampExplorationCamera(
            baseExplorePos,
            isWalk
              ? {
                minX: -PLANE_WIDTH * 0.56,
                maxX: PLANE_WIDTH * 0.56,
                minY: -2.6,
                maxY: 2.8,
                minZ: -p.depthScale * 0.45,
                maxZ: Math.max(15.0, p.depthScale * 1.4 + 9.0),
              }
              : {
                minX: -PLANE_WIDTH * 0.42,
                maxX: PLANE_WIDTH * 0.42,
                minY: -2.0,
                maxY: 2.2,
                minZ: Math.max(2.6, p.depthScale * 0.62 + 1.2),
                maxZ: Math.max(15.0, p.depthScale * 1.4 + 9.0),
              },
          );
          baseExplorePos.set(clamped.x, clamped.y, clamped.z);

          if (isWalk) {
            // Free-walk camera: no forced center pull so you can step past the fence
            // and tilt straight down (-76°) to look directly at the water below you.
            camera.position.copy(baseExplorePos);
            _euler.set(fpPitch, fpYaw, 0, "YXZ");
            camera.quaternion.setFromEuler(_euler);
          } else {
            const parallaxScale = 0.28 + 0.72 * spatialAmt;
            camera.position.set(
              baseExplorePos.x + headParallaxX * parallaxScale,
              baseExplorePos.y + headParallaxY * parallaxScale,
              baseExplorePos.z,
            );

            // Gently look toward the spatial focal center so foreground objects glide across background
            _lookAtTarget.set(
              baseExplorePos.x * 0.22,
              baseExplorePos.y * 0.22,
              p.depthScale * 0.14 * spatialAmt,
            );
            camera.lookAt(_lookAtTarget);

            if (Math.abs(fpYaw) > 0.0005 || Math.abs(fpPitch) > 0.0005) {
              _euler.set(fpPitch, fpYaw, 0, "YXZ");
              camera.quaternion.multiply(
                new THREE.Quaternion().setFromEuler(_euler),
              );
            }
          }
        }

        applyVisualWeights();
      }

      function renderOnce() {
        const p = propsRef.current;
        if (p.sbsStereo && !xrSessionActive) {
          // Side-by-Side (SBS) 3D Stereo mode for XREAL/Rokid/Viture glasses & Cardboard VR
          const size = new THREE.Vector2();
          renderer.getSize(size);
          const halfW = Math.floor(size.x * 0.5);
          const h = size.y;
          camera.aspect = Math.max(0.5, halfW / Math.max(1, h));
          camera.updateProjectionMatrix();
          stereoCam.aspect = 0.5;
          stereoCam.update(camera);

          renderer.setScissorTest(true);
          renderer.setScissor(0, 0, halfW, h);
          renderer.setViewport(0, 0, halfW, h);
          renderer.render(scene, stereoCam.cameraL);

          renderer.setScissor(halfW, 0, size.x - halfW, h);
          renderer.setViewport(halfW, 0, size.x - halfW, h);
          renderer.render(scene, stereoCam.cameraR);

          renderer.setScissorTest(false);
          renderer.setViewport(0, 0, size.x, h);
          return;
        }
        renderer.render(scene, camera);
      }

      function requestRender() {
        if (disposed) return;
        if (loopRunning) {
          applyVisualWeights();
          renderOnce();
          return;
        }
        if (renderBusy) {
          renderDirty = true;
          return;
        }
        renderBusy = true;
        cancelAnimationFrame(renderRafId);
        renderRafId = requestAnimationFrame(() => {
          if (disposed) return;
          renderDirty = false;
          if (controls.enabled) controls.update();
          applyVisualWeights();
          renderOnce();
          const done = () => {
            renderBusy = false;
            if (renderDirty && !disposed) requestRender();
          };
          if (isSoftwareGl) afterDraw(done, false);
          else done();
        });
      }

      function ensureLoopRunning() {
        if (disposed || loopRunning) return;
        loopRunning = true;
        lastTickTime = performance.now();

        const tick = () => {
          if (disposed) return;
          const now = performance.now();
          const dt = Math.min(0.08, Math.max(0.001, (now - lastTickTime) / 1000));
          lastTickTime = now;

          stepSimulation(dt);
          renderOnce();

          if (shouldKeepLooping()) {
            if (isSoftwareGl) afterDraw(tick, true);
            else renderRafId = requestAnimationFrame(tick);
          } else {
            loopRunning = false;
          }
        };

        if (isSoftwareGl) {
          afterDraw(tick, true);
        } else {
          renderRafId = requestAnimationFrame(tick);
        }
      }

      const onOrbitStart = () => {
        userOverrideOrbit = true;
        transitionActive = false;
      };
      const onOrbitChange = () => {
        if (!loopRunning) requestRender();
      };
      controls.addEventListener("start", onOrbitStart);
      controls.addEventListener("change", onOrbitChange);

      // Head-tracking parallax + drag-to-look listeners
      const onPointerDown = (e: PointerEvent) => {
        if (propsRef.current.stage !== "explore" || propsRef.current.cameraMode !== "explore") {
          return;
        }
        isDraggingLook = true;
        lastPointerX = e.clientX;
        lastPointerY = e.clientY;
        renderer.domElement.setPointerCapture(e.pointerId);
      };

      const onPointerMove = (e: PointerEvent) => {
        if (propsRef.current.stage !== "explore" || propsRef.current.cameraMode !== "explore") {
          return;
        }
        if (isDraggingLook) {
          const dx = e.clientX - lastPointerX;
          const dy = e.clientY - lastPointerY;
          lastPointerX = e.clientX;
          lastPointerY = e.clientY;
          if (propsRef.current.freeWalk) {
            fpTargetYaw = THREE.MathUtils.clamp(fpTargetYaw - dx * 0.0042, -1.65, 1.65);
            fpTargetPitch = THREE.MathUtils.clamp(fpTargetPitch - dy * 0.0042, -1.32, 1.10);
          } else {
            fpTargetYaw = THREE.MathUtils.clamp(fpTargetYaw - dx * 0.0032, -0.55, 0.55);
            fpTargetPitch = THREE.MathUtils.clamp(fpTargetPitch - dy * 0.0028, -0.38, 0.38);
          }
          ensureLoopRunning();
        } else {
          if (!propsRef.current.freeWalk) {
            const rect = renderer.domElement.getBoundingClientRect();
            if (rect.width > 0 && rect.height > 0) {
              const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
              const ny = -(((e.clientY - rect.top) / rect.height) * 2 - 1);
              targetParallaxX = THREE.MathUtils.clamp(nx * 1.15, -1.25, 1.25);
              targetParallaxY = THREE.MathUtils.clamp(ny * 0.62, -0.7, 0.7);
              ensureLoopRunning();
            }
          }
        }
      };

      const onPointerLeave = () => {
        if (propsRef.current.stage === "explore" && propsRef.current.cameraMode === "explore") {
          targetParallaxX = 0;
          targetParallaxY = 0;
          ensureLoopRunning();
        }
      };

      const onPointerUp = (e: PointerEvent) => {
        if (!isDraggingLook) return;
        isDraggingLook = false;
        try {
          renderer.domElement.releasePointerCapture(e.pointerId);
        } catch {
          // ignore
        }
      };

      const onWheel = (e: WheelEvent) => {
        if (propsRef.current.stage !== "explore" || propsRef.current.cameraMode !== "explore") {
          return;
        }
        e.preventDefault();
        _v2.set(0, 0, -1).applyQuaternion(camera.quaternion);
        _v3.copy(_v2).multiplyScalar(-e.deltaY * 0.006);
        baseExplorePos.add(_v3);
        const clamped = clampExplorationCamera(baseExplorePos, {
          minX: -PLANE_WIDTH * 0.42,
          maxX: PLANE_WIDTH * 0.42,
          minY: -2.0,
          maxY: 2.2,
          minZ: Math.max(2.6, propsRef.current.depthScale * 0.62 + 1.2),
          maxZ: Math.max(15.0, propsRef.current.depthScale * 1.4 + 9.0),
        });
        baseExplorePos.set(clamped.x, clamped.y, clamped.z);
        camera.position.set(
          baseExplorePos.x + headParallaxX,
          baseExplorePos.y + headParallaxY,
          baseExplorePos.z,
        );
        requestRender();
      };

      const onKeyDown = (e: KeyboardEvent) => {
        if (
          e.target instanceof HTMLInputElement ||
          e.target instanceof HTMLTextAreaElement ||
          e.target instanceof HTMLSelectElement
        ) {
          return;
        }
        if (propsRef.current.stage !== "explore" || propsRef.current.cameraMode !== "explore") {
          return;
        }
        if (
          [
            "KeyW",
            "KeyA",
            "KeyS",
            "KeyD",
            "KeyQ",
            "KeyE",
            "ArrowUp",
            "ArrowDown",
            "ArrowLeft",
            "ArrowRight",
            "Space",
            "ShiftLeft",
            "ShiftRight",
          ].includes(e.code)
        ) {
          if (e.code.startsWith("Arrow") || e.code === "Space") {
            e.preventDefault();
          }
          keysDown.add(e.code);
          ensureLoopRunning();
        }
      };
      const onKeyUp = (e: KeyboardEvent) => {
        keysDown.delete(e.code);
      };

      const onContextLost = (e: Event) => {
        e.preventDefault();
        setContextLost(true);
      };
      const onContextRestored = () => {
        setContextLost(false);
        requestRender();
      };

      renderer.domElement.addEventListener("pointerdown", onPointerDown);
      renderer.domElement.addEventListener("pointermove", onPointerMove);
      renderer.domElement.addEventListener("pointerleave", onPointerLeave);
      renderer.domElement.addEventListener("pointerup", onPointerUp);
      renderer.domElement.addEventListener("pointercancel", onPointerUp);
      renderer.domElement.addEventListener("wheel", onWheel, { passive: false });
      renderer.domElement.addEventListener("webglcontextlost", onContextLost);
      renderer.domElement.addEventListener("webglcontextrestored", onContextRestored);
      window.addEventListener("keydown", onKeyDown);
      window.addEventListener("keyup", onKeyUp);

      const resizeObserver = new ResizeObserver((entries) => {
        const entry = entries[0];
        if (!entry) return;
        const w = Math.max(1, Math.floor(entry.contentRect.width));
        const h = Math.max(1, Math.floor(entry.contentRect.height));
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
        requestRender();
      });
      resizeObserver.observe(container);

      apiRef.current = {
        captureSnapshot: () => {
          try {
            renderOnce();
            return renderer.domElement.toDataURL("image/png");
          } catch {
            return null;
          }
        },
        resetCamera: () => {
          if (propsRef.current.stage === "explore" && propsRef.current.cameraMode === "explore") {
            startExploreCamera(true);
            requestRender();
          } else {
            setCameraPreset(propsRef.current.positioningAngle);
          }
        },
        enterVR: async () => {
          const nav = navigator as Navigator & {
            xr?: {
              isSessionSupported: (mode: string) => Promise<boolean>;
              requestSession: (mode: string, opts?: Record<string, unknown>) => Promise<XRSession>;
            };
          };
          if (!nav.xr) {
            return {
              ok: false,
              message: "WebXR not available in this browser. Use SBS 3D mode for AR/VR glasses, or open on Quest/Vision Pro.",
            };
          }
          try {
            const supported = await nav.xr.isSessionSupported("immersive-vr");
            if (!supported) {
              return {
                ok: false,
                message: "No immersive VR headset detected. Try SBS 3D mode for stereo glasses or connect a Quest/PCVR headset.",
              };
            }
            const session = await nav.xr.requestSession("immersive-vr", {
              optionalFeatures: ["local-floor", "bounded-floor"],
            });
            renderer.xr.enabled = true;
            xrSessionActive = true;
            xrPrevGroupZ = reconstructionGroup.position.z;
            // Place the floating spatial scene comfortably in front of the viewer at eye height
            reconstructionGroup.position.z = -5.5;
            reconstructionGroup.position.y = 1.4;
            session.addEventListener("end", () => {
              xrSessionActive = false;
              renderer.xr.enabled = false;
              renderer.setAnimationLoop(null);
              reconstructionGroup.position.z = xrPrevGroupZ;
              reconstructionGroup.position.y = 0;
              requestRender();
            });
            await renderer.xr.setSession(session);
            renderer.setAnimationLoop(() => {
              if (!disposed) {
                applyVisualWeights();
                renderer.render(scene, camera);
              }
            });
            return { ok: true, message: "Entered immersive WebXR VR session." };
          } catch (err) {
            return {
              ok: false,
              message: err instanceof Error ? err.message : "Could not start WebXR VR session.",
            };
          }
        },
        syncSceneProps,
        rebuildGeometry,
        setCameraPreset,
      };

      // Initial build + framing
      rebuildGeometry();
      if (propsRef.current.stage === "explore" && propsRef.current.cameraMode === "explore") {
        startExploreCamera(true);
      } else {
        computePresetCamera(propsRef.current.positioningAngle, propsRef.current.depthScale);
        camera.position.copy(_camPresetPos);
        controls.target.copy(_camPresetTarget);
        controls.update();
      }
      if (!isSoftwareGl) {
        renderer.compile(scene, camera);
      }
      syncSceneProps();

      return () => {
        disposed = true;
        cancelAnimationFrame(renderRafId);
        clearTimeout(loopTimerId);
        clearTimeout(pollTimerId);
        resizeObserver.disconnect();
        controls.removeEventListener("start", onOrbitStart);
        controls.removeEventListener("change", onOrbitChange);
        controls.dispose();
        renderer.domElement.removeEventListener("pointerdown", onPointerDown);
        renderer.domElement.removeEventListener("pointermove", onPointerMove);
        renderer.domElement.removeEventListener("pointerleave", onPointerLeave);
        renderer.domElement.removeEventListener("pointerup", onPointerUp);
        renderer.domElement.removeEventListener("pointercancel", onPointerUp);
        renderer.domElement.removeEventListener("wheel", onWheel);
        renderer.domElement.removeEventListener("webglcontextlost", onContextLost);
        renderer.domElement.removeEventListener("webglcontextrestored", onContextRestored);
        window.removeEventListener("keydown", onKeyDown);
        window.removeEventListener("keyup", onKeyUp);

        clearReconstructionObjects();
        ambientObj.geometry.dispose();
        ambientMat.dispose();
        auraTexture.dispose();
        originGuide.geometry.dispose();
        originGuideMat.dispose();
        photoTexture?.dispose();
        envTex.dispose();
        renderer.dispose();
        if (renderer.domElement.parentElement === container) {
          container.removeChild(renderer.domElement);
        }
        apiRef.current = null;
      };
    }, []);

    // Rebuild 3D geometry only when image pixels, depth field, depthScale, or projection mode changes
    useEffect(() => {
      apiRef.current?.rebuildGeometry();
    }, [props.photo.dataUrl, props.rgba, props.sampleWidth, props.sampleHeight, props.depthField, props.depthScale, props.flatGround]);

    // Sync uniforms, visibility, playback, and camera/spatial modes cleanly
    useEffect(() => {
      apiRef.current?.syncSceneProps();
    }, [
      props.stage,
      props.renderMode,
      props.cameraMode,
      props.spatialEnabled,
      props.immersionMode,
      props.pointSize,
      props.positionProgress,
      props.buildProgress,
      props.isPlayingPosition,
      props.isPlayingBuild,
      props.autoParallax,
    ]);

    // Explicit camera angle preset changes in Stage 3 / 4
    useEffect(() => {
      if (props.stage === "positioning" || props.stage === "building") {
        apiRef.current?.setCameraPreset(props.positioningAngle);
      }
    }, [props.positioningAngle, props.stage]);

    return (
      <div className="relative h-full w-full overflow-hidden bg-[#090a0e]">
        <div ref={mountRef} className="h-full w-full" />
        {contextLost && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#090a0e]/90 text-center">
            <p className="font-display text-lg font-medium text-[#f5f6f8]">
              Spatial view paused
            </p>
            <p className="mt-1 text-sm text-white/60">
              Restoring graphics context…
            </p>
          </div>
        )}
      </div>
    );
  },
);
