# Depthfield

Transform a **single ordinary photograph** into an interactive Apple Vision Pro-style **2.5D spatial scene** with high-density micro-pixels, depth-ray 3D placement animation, optical focus sweep reconstruction, and local GPU monocular depth estimation.

Runs **100% locally** — no external inference APIs or API keys required.

---

## Features

- **5-Stage Spatial Pipeline**:
  1. **Upload** — Drop any JPEG/PNG or pick a built-in sample scene (*Kyoto Lantern Alley*, *Alpine Lake Pier*, *Victorian Conservatory*).
  2. **Depth Map** — Split comparison preview (Original / Depth / Normals), resolution selector (`fast`, `high`, `ultra`), live tuning sliders (Detail, Perspective, Haze, Contrast, Relief, Invert), and PNG export.
  3. **3D Pixels** — High-density micro-pixel cloud popping straight out of a flat rounded origin frame with delicate pearl-white depth displacement rays, progress scrubber, and `Front | 3/4 | Side` angle presets.
  4. **Build Scene** — Coordinated diagonal pearlescent optical focus sweep that solidifies the floating pixels into a textured spatial relief mesh.
  5. **Spatial** — Smooth Vision Pro-style viewing with cursor head-tracking parallax, `Window` / `Immersive` curved modes, `2D` / `Spatial` morph, `Photo` / `Hybrid` / `Pixels` / `Mesh` render modes, WASD/drag exploration, and PNG snapshot export.
- **High-Density Micro-Pixels**:
  - Depth map resolutions: `fast: 384px`, `high: 640px`, `ultra: 900px` wide.
  - Up to **640 columns** (~230k–360k+ individual points on GPU) with crisp micro-pixel shader sizing (`gl_PointSize` down to `1.0px`, default `pointSize: 1.8`).
- **Local AI Depth Upgrade (`Depth Anything V2 Small`)**:
  - Ships with an optional lightweight Python GPU server (`depth_server.py`) using **PyTorch + Transformers (FP16 CUDA)** for sharp, semantically aware depth maps (~0.5s on an RTX 3050 6GB).
  - Automatically falls back to the built-in instant classical computer vision depth estimator if the Python server is offline.

---

## Project Structure

```text
depthfield/
├── depth_server.py            # Local Depth Anything V2 Small GPU server (127.0.0.1:8765)
├── server.ts                  # Express + Vite server with /api/depth proxy routes
├── src/
│   ├── App.tsx                # Pipeline state & automatic AI depth upgrade
│   ├── types/scene.ts         # Quality tiers, sample photos, and scene types
│   ├── components/
│   │   ├── TopBar.tsx         # Stage stepper navigation
│   │   ├── UploadStage.tsx    # Drag-and-drop photo upload & sample gallery
│   │   ├── DepthStage.tsx     # Interactive depth/normal split comparison
│   │   ├── SpatialViewport.tsx# Three.js WebGL2 engine, GLSL shaders & parallax camera
│   │   └── ViewportDock.tsx   # Floating glass controls dock
│   └── utils/
│       ├── depthMap.ts        # Classical CV multi-cue depth estimator & mesh builder
│       ├── imageProcessor.ts  # Pixel sampling, depth/normal PNG rendering
│       └── pipeline.ts        # Stage navigation & camera bounds clamping
└── package.json
```

---

## Quick Start

### 1. Run the Web App (instant local CV depth)

**Prerequisites:** Node.js 18+

```bash
npm install --legacy-peer-deps
npm run dev
```

Open **http://localhost:3000** in your browser.

### 2. Optional: Enable Local AI Depth (`Depth Anything V2 Small` GPU Server)

For dramatically sharper, semantically aware depth maps (people, doorways, foliage, overlapping objects), run `depth_server.py` in a second terminal using a Python 3.11 environment with `torch`, `transformers`, `opencv-python`, `numpy`, and `Pillow`:

```bash
python depth_server.py
```

The server listens on `http://127.0.0.1:8765` (proxied automatically by `server.ts` at `/api/depth`). It downloads and caches `depth-anything/Depth-Anything-V2-Small-hf` once locally and runs offline on CUDA GPU (with CPU fallback) thereafter.

---

## Production Build

```bash
npm run build
NODE_ENV=production npm start
```

---

## Controls

| Input | Action |
|---|---|
| Move cursor (Spatial mode) | Gentle head-tracking parallax |
| Mouse drag | Look / orbit |
| `W` `A` `S` `D` / Arrow keys | Move around the spatial window |
| `Q` / `E` | Move down / up |
| `Pixels` slider | Scrub the 3D pixel pop-out animation |
| `Front` / `3/4` / `Side` | Switch viewing angle preset |
| Reset button | Recenter spatial camera |

---

## Tech Stack

- **Frontend:** React 19, TypeScript, Vite 8, Tailwind CSS 4, Three.js, Lucide Icons
- **Server:** Express, `tsx`
- **Local AI Depth (optional):** Python 3.11, PyTorch, Hugging Face Transformers (`Depth Anything V2 Small`), OpenCV, NumPy
