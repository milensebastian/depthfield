"""Local GPU-accelerated depth + disocclusion inpainting server.

Supports Depth Anything V2 Small (fast) and Base (higher detail) in FP16 CUDA
VRAM with automatic CPU fallback. Computes an edge-aware inpainted background
plate via OpenCV Telea inpainting so peeking sideways behind foreground objects
in 3D/VR reveals filled background instead of dark gaps.
"""

from __future__ import annotations

import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

HOST = "127.0.0.1"
PORT = 8765
CACHE_DIR = Path.home() / ".cache" / "landscape_3d_explorer" / "models"

MODEL_REGISTRY = {
    "small": {
        "id": "depth-anything/Depth-Anything-V2-Small-hf",
        "label": "Depth Anything V2 Small",
    },
    "base": {
        "id": "depth-anything/Depth-Anything-V2-Base-hf",
        "label": "Depth Anything V2 Base",
    },
}


def compute_inpainted_backdrop(
    rgb_np: np.ndarray,
    depth_norm: np.ndarray,
) -> bytes:
    """Create an inpainted background JPEG behind foreground depth silhouettes."""
    h, w = rgb_np.shape[:2]
    max_w = 640
    if w > max_w:
        scale = max_w / float(w)
        iw, ih = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        rgb_work = cv2.resize(rgb_np, (iw, ih), interpolation=cv2.INTER_AREA)
        d_work = cv2.resize(depth_norm, (iw, ih), interpolation=cv2.INTER_LINEAR)
    else:
        rgb_work = rgb_np
        d_work = depth_norm

    gx = cv2.Sobel(d_work, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d_work, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)

    local_mean = cv2.blur(d_work, (17, 17))
    strong_edge = (grad > 0.14).astype(np.uint8)
    edge_band = cv2.dilate(strong_edge, np.ones((9, 9), np.uint8), iterations=1)
    fg_edge_mask = ((edge_band > 0) & (d_work >= local_mean - 0.02)).astype(np.uint8) * 255
    fg_edge_mask = cv2.dilate(fg_edge_mask, np.ones((5, 5), np.uint8), iterations=1)

    bgr = cv2.cvtColor(rgb_work, cv2.COLOR_RGB2BGR)
    if np.count_nonzero(fg_edge_mask) > 0:
        inpainted_bgr = cv2.inpaint(bgr, fg_edge_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    else:
        inpainted_bgr = bgr

    inpainted_bgr = cv2.GaussianBlur(inpainted_bgr, (5, 5), sigmaX=1.2)
    ok, enc = cv2.imencode(".jpg", inpainted_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
    if not ok:
        raise RuntimeError("Failed to encode inpainted backdrop JPEG.")
    return enc.tobytes()


class LocalDepthEngine:
    """Manages Depth Anything V2 Small/Base in GPU VRAM (FP16) or CPU fallback."""

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.device_name = (
            torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU"
        )
        self.active_size: str = "small"
        self.processor = None
        self.model = None
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._load_size("small")

    def _load_size(self, size_key: str) -> None:
        size_key = size_key if size_key in MODEL_REGISTRY else "small"
        if self.model is not None and self.active_size == size_key:
            return

        info = MODEL_REGISTRY[size_key]
        print(
            f"[depth_server] Loading {info['label']} ({info['id']}) on {self.device.upper()}...",
            flush=True,
        )
        t0 = time.perf_counter()

        if self.model is not None:
            del self.model
            del self.processor
            self.model = None
            self.processor = None
            if self.device == "cuda":
                torch.cuda.empty_cache()

        try:
            proc = AutoImageProcessor.from_pretrained(
                info["id"], cache_dir=str(CACHE_DIR), local_files_only=True
            )
            mod = AutoModelForDepthEstimation.from_pretrained(
                info["id"], cache_dir=str(CACHE_DIR), local_files_only=True
            )
        except Exception:
            proc = AutoImageProcessor.from_pretrained(info["id"], cache_dir=str(CACHE_DIR))
            mod = AutoModelForDepthEstimation.from_pretrained(info["id"], cache_dir=str(CACHE_DIR))

        mod.eval().to(device=self.device, dtype=self.dtype)
        if self.device == "cuda":
            with torch.inference_mode():
                dummy = Image.new("RGB", (256, 256), (128, 128, 128))
                inp = proc(images=dummy, return_tensors="pt")
                inp = {
                    k: (v.to(device=self.device, dtype=self.dtype) if v.is_floating_point() else v.to(self.device))
                    for k, v in inp.items()
                }
                _ = mod(**inp)
            torch.cuda.synchronize()

        self.processor = proc
        self.model = mod
        self.active_size = size_key
        print(
            f"[depth_server] {info['label']} ready in {(time.perf_counter() - t0):.2f}s!",
            flush=True,
        )

    def predict(
        self,
        image_bytes: bytes,
        target_w: int,
        target_h: int,
        model_size: str = "small",
        with_inpaint: bool = True,
    ) -> tuple[np.ndarray, int, str | None, str]:
        self._load_size(model_size)
        t0 = time.perf_counter()
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        rgb_np = np.array(pil_img, dtype=np.uint8)

        inputs = self.processor(images=pil_img, return_tensors="pt")
        if self.device == "cuda":
            inputs = {
                k: (v.to(device=self.device, dtype=self.dtype) if v.is_floating_point() else v.to(self.device))
                for k, v in inputs.items()
            }
        else:
            inputs = {k: v.to("cpu") for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self.model(**inputs)
            pred = outputs.predicted_depth

        resized = torch.nn.functional.interpolate(
            pred.unsqueeze(1).float(),
            size=(target_h, target_w),
            mode="bicubic",
            align_corners=False,
        )
        depth = resized.squeeze().cpu().numpy().astype(np.float32)

        if not np.isfinite(depth).all():
            depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)

        p_lo = float(np.percentile(depth, 0.5))
        p_hi = float(np.percentile(depth, 99.5))
        if p_hi - p_lo > 1e-6:
            depth = (depth - p_lo) / (p_hi - p_lo)
        else:
            d_min, d_max = float(depth.min()), float(depth.max())
            depth = (depth - d_min) / max(d_max - d_min, 1e-6)

        depth = np.clip(depth, 0.0, 1.0).astype(np.float32)
        depth = cv2.bilateralFilter(depth, d=5, sigmaColor=0.035, sigmaSpace=5.0)
        depth = np.clip(depth, 0.0, 1.0).astype(np.float32)

        inpainted_url: str | None = None
        if with_inpaint:
            try:
                jpg_bytes = compute_inpainted_backdrop(rgb_np, depth)
                inpainted_url = "data:image/jpeg;base64," + base64.b64encode(jpg_bytes).decode("ascii")
            except Exception as exc:
                print(f"[depth_server] Inpaint warning: {exc}", flush=True)

        ms = int(round((time.perf_counter() - t0) * 1000.0))
        label = MODEL_REGISTRY[self.active_size]["label"]
        return np.ascontiguousarray(depth, dtype=np.float32), ms, inpainted_url, label


ENGINE = LocalDepthEngine()


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "model": MODEL_REGISTRY[ENGINE.active_size]["label"],
                    "modelSize": ENGINE.active_size,
                    "availableModels": list(MODEL_REGISTRY.keys()),
                    "device": ENGINE.device,
                    "deviceName": ENGINE.device_name,
                },
            )
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/depth":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            data = json.loads(body.decode("utf-8"))
            data_url = str(data.get("imageDataUrl", ""))
            width = max(16, min(1600, int(data.get("width", 640))))
            height = max(16, min(1600, int(data.get("height", 360))))
            model_size = str(data.get("modelSize", "small")).lower()
            with_inpaint = bool(data.get("inpaint", True))

            b64_part = data_url.split(",", 1)[1] if "," in data_url else data_url
            img_bytes = base64.b64decode(b64_part)

            depth_arr, duration_ms, inpainted_url, label = ENGINE.predict(
                img_bytes, width, height, model_size=model_size, with_inpaint=with_inpaint
            )
            depth_b64 = base64.b64encode(depth_arr.tobytes()).decode("ascii")
            self._send_json(
                200,
                {
                    "ok": True,
                    "width": width,
                    "height": height,
                    "depthFloat32Base64": depth_b64,
                    "inpaintedBackdropDataUrl": inpainted_url,
                    "durationMs": duration_ms,
                    "model": label,
                    "modelSize": ENGINE.active_size,
                    "device": ENGINE.device,
                    "deviceName": ENGINE.device_name,
                },
            )
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, format: str, *args) -> None:
        pass


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[depth_server] Listening on http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
