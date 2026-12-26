"""Local GPU-accelerated monocular depth server using Depth Anything V2 Small.

Uses only Python stdlib (http.server) + already-installed PyTorch, Transformers,
OpenCV, NumPy, and Pillow. Runs 100% locally offline from cached weights.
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
MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
CACHE_DIR = Path.home() / ".cache" / "landscape_3d_explorer" / "models"


class LocalDepthEngine:
    """Singleton holding Depth Anything V2 Small in GPU VRAM (FP16) or CPU fallback."""

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.device_name = (
            torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU"
        )
        print(f"[depth_server] Loading {MODEL_ID} on {self.device.upper()} ({self.device_name})...", flush=True)
        t0 = time.perf_counter()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        try:
            self.processor = AutoImageProcessor.from_pretrained(
                MODEL_ID, cache_dir=str(CACHE_DIR), local_files_only=True
            )
            self.model = AutoModelForDepthEstimation.from_pretrained(
                MODEL_ID, cache_dir=str(CACHE_DIR), local_files_only=True
            )
        except Exception:
            self.processor = AutoImageProcessor.from_pretrained(MODEL_ID, cache_dir=str(CACHE_DIR))
            self.model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID, cache_dir=str(CACHE_DIR))

        self.model.eval().to(device=self.device, dtype=self.dtype)
        # Warm up once on GPU so the first real user image is instantaneous.
        if self.device == "cuda":
            with torch.inference_mode():
                dummy = Image.new("RGB", (256, 256), (128, 128, 128))
                inp = self.processor(images=dummy, return_tensors="pt")
                inp = {
                    k: (v.to(device=self.device, dtype=self.dtype) if v.is_floating_point() else v.to(self.device))
                    for k, v in inp.items()
                }
                _ = self.model(**inp)
            torch.cuda.synchronize()
        print(f"[depth_server] Ready in {(time.perf_counter() - t0):.2f}s on {self.device_name}!", flush=True)

    def predict(self, image_bytes: bytes, target_w: int, target_h: int) -> tuple[np.ndarray, int]:
        t0 = time.perf_counter()
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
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
        # Edge-preserving bilateral filter keeps silhouettes razor-sharp while removing flat-wall noise.
        depth = cv2.bilateralFilter(depth, d=5, sigmaColor=0.035, sigmaSpace=5.0)
        depth = np.clip(depth, 0.0, 1.0).astype(np.float32)
        ms = int(round((time.perf_counter() - t0) * 1000.0))
        return np.ascontiguousarray(depth, dtype=np.float32), ms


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
                    "model": "Depth Anything V2 Small",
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
            if "," in data_url:
                b64_part = data_url.split(",", 1)[1]
            else:
                b64_part = data_url
            img_bytes = base64.b64decode(b64_part)

            depth_arr, duration_ms = ENGINE.predict(img_bytes, width, height)
            depth_b64 = base64.b64encode(depth_arr.tobytes()).decode("ascii")
            self._send_json(
                200,
                {
                    "ok": True,
                    "width": width,
                    "height": height,
                    "depthFloat32Base64": depth_b64,
                    "durationMs": duration_ms,
                    "model": "Depth Anything V2 Small",
                    "device": ENGINE.device,
                    "deviceName": ENGINE.device_name,
                },
            )
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, format: str, *args) -> None:
        # Keep console output crisp and readable.
        pass


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[depth_server] Listening on http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
