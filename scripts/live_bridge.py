"""Local callback bridge with static 3D web hosting and Presence Detection v3 Deep Learning (5-Model ONNX Ensemble).
Serves 3D web UI on http://127.0.0.1:8765/ and WebSocket on /ws.
"""
import asyncio
import math
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn
from threadpoolctl import threadpool_limits

from network_utils import load_network_config
import realtime_node1 as realtime

ROOT = Path(__file__).resolve().parents[1]
NAMES = {0: "EMPTY", 1: "OCCUPIED", "KHÔNG CÓ NGƯỜI": "EMPTY", "CÓ NGƯỜI": "OCCUPIED"}
TEXT = {
    "EMPTY": "KHÔNG CÓ NGƯỜI",
    "OCCUPIED": "CÓ NGƯỜI",
    "CALIBRATING": "ĐANG THU TÍN HIỆU",
    "OOD": "TÍN HIỆU NGOÀI PHÂN BỐ",
    "OFFLINE": "MẤT TÍN HIỆU",
    "MODEL_ERROR": "MODEL ERROR",
    "TRAFFIC_ERROR": "TRAFFIC ERROR",
}

def clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x

class Hub:
    def __init__(self):
        cfg = load_network_config()
        self.lock = threading.Lock()
        self.row = None
        self.last_packet = None
        self.last_window = None
        self.error = None
        self.sequence = 0
        self.esp_ip = cfg["resolved_esp32_ip"] or "auto"
        self.laptop_ip = cfg["resolved_laptop_ip"]
        self.udp_port = cfg["udp_port"]
        self.ping_hz = cfg["ping_hz"]

    def window(self, row):
        with self.lock:
            self.row = clean(row.copy())
            self.last_window = time.monotonic()
            self.sequence += 1

    def status(self, event):
        with self.lock:
            if event["kind"] == "packet":
                self.last_packet = event["at"]
                if event.get("source_ip"):
                    self.esp_ip = event["source_ip"]
            elif event["kind"] == "error":
                self.error = event

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            r = (self.row or {}).copy()
            age = None if self.last_packet is None else max(0, now - self.last_packet)
            node_online = age is not None and age < 6
            fresh = self.last_window is not None and now - self.last_window < 6
            state = "CALIBRATING"
            stable = NAMES.get(r.get("stable_state"))
            prediction = r.get("prediction")

            if self.error:
                state = self.error["state"]
            elif not node_online and not fresh:
                state = "OFFLINE"
            elif r.get("feature_status") == "CALIBRATING":
                state = "CALIBRATING"
            elif r.get("feature_status") != "OK" or r.get("packet_count_384", 0) < 15:
                state = "CALIBRATING"
            elif r.get("ood_status") == "OUT OF DISTRIBUTION":
                state = "OOD"
            elif stable in ("EMPTY", "OCCUPIED"):
                state = stable
            elif prediction in (0, 1):
                state = NAMES.get(prediction)

            reliable = state in ("EMPTY", "OCCUPIED")
            diagnostics = fresh and r.get("feature_status") in ("OK", "CALIBRATING") and self.error is None

            features = {}
            if fresh:
                for key in ["temporal_motion_energy", "mean_temporal_std", "temporal_rms_difference", "csi_mean_amplitude"]:
                    features[key] = r.get(key, 0.0)

            return dict(
                app="wifi-csi-node1-live",
                timestamp=r.get("timestamp"),
                server_time=datetime.now(timezone.utc).isoformat(),
                sequence=self.sequence,
                node_id=1,
                state=state,
                display_state=TEXT.get(state, state),
                prediction=prediction if diagnostics else None,
                current_state=NAMES.get(prediction) if diagnostics else None,
                p_empty=r.get("p_empty") if diagnostics else None,
                p_occupied=r.get("p_occupied") if diagnostics else None,
                confidence=r.get("confidence") if diagnostics else None,
                stable_state=stable if reliable else None,
                packet_count_384=r.get("packet_count_384", 0) if fresh else 0,
                packet_rate=r.get("packet_rate", 0) if fresh else 0,
                ood_status=r.get("ood_status", "IN_RANGE"),
                ood_score=r.get("ood_score") if fresh else None,
                ood_threshold=r.get("ood_threshold") if fresh else None,
                dl_votes=r.get("dl_votes") if diagnostics else None,
                feature_status=r.get("feature_status", "WAITING"),
                features=features,
                model=r.get("model_name", "Presence v3 DL (5-DL Ensemble · ONNX)"),
                traffic={"target": self.esp_ip, "requested_rate": self.ping_hz, "laptop_ip": self.laptop_ip, "udp_port": self.udp_port},
                node_status="ONLINE" if (node_online or fresh) else "OFFLINE",
                last_packet_age_s=age if age is not None else (now - self.last_window if self.last_window else None),
                detail=self.error.get("detail") if self.error else None,
            )

hub = Hub()
stop = threading.Event()
server = None

def worker():
    try:
        is_replay = "--replay" in sys.argv or os.environ.get("CSI_REPLAY") == "1"
        dl_arch = os.environ.get("CSI_DL_ARCH", "ensemble")
        args = ["--windows", "1200", "--pre-roll", "0", "--dl-arch", dl_arch]
        if is_replay:
            args.append("--replay")
        with threadpool_limits(limits=1):
            realtime.main(args, hub.window, hub.status, stop)
        if not stop.is_set():
            hub.status({"kind": "error", "state": "MODEL_ERROR", "detail": "Session ended; restart demo"})
    except Exception as e:
        hub.status({"kind": "error", "state": "MODEL_ERROR", "detail": str(e)})

@asynccontextmanager
async def lifespan(app):
    task = None
    if os.getenv("CSI_DISABLE_WORKER") != "1":
        task = threading.Thread(target=worker, name="csi-inference", daemon=True)
        task.start()
    yield
    stop.set()
    if task:
        await asyncio.to_thread(task.join, 3)

app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/status")
def status():
    return hub.snapshot()

@app.websocket("/ws")
async def stream(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            await ws.send_json(hub.snapshot())
            await asyncio.sleep(0.25)
    except (WebSocketDisconnect, RuntimeError):
        pass

@app.post("/api/stop")
async def shutdown(request: Request):
    token = os.environ.get("CSI_STOP_TOKEN")
    if not token or request.headers.get("authorization") != "Bearer " + token:
        raise HTTPException(403)
    stop.set()
    if server:
        server.should_exit = True
    return {"stopping": True}

# Mount static 3D web UI
dist_path = ROOT / "wifi_csi_3d_demo" / "dist"
if dist_path.exists():
    app.mount("/", StaticFiles(directory=str(dist_path), html=True), name="static")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8765))
    print(
        f"Web 3D UI: http://127.0.0.1:{port}/ (LAN: http://{hub.laptop_ip}:{port}/) "
        f"| UDP CSI Port: {hub.udp_port} | ESP32-S3: {hub.esp_ip}",
        flush=True,
    )
    server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning"))
    server.run()
