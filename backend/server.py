import asyncio
import io
import json
import os
import sys
import tempfile
from contextlib import asynccontextmanager
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from environment import GPUEnvironment
from benchmark_schedulers import benchmark_all_schedulers
from workload.task_generator import VideoTask, VideoProfile


# ─────────────────────────────────────────────────────────────────────────────
# VIDEO ANALYSIS UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

def _classify_profile(width: int, height: int, fps: float, duration: float) -> str:
    """
    Classify a video into Light / Medium / Heavy / Extreme based on actual parameters.

    Thresholds (documented):
      - LIGHT   : height ≤ 720  OR  (height ≤ 1080 and fps ≤ 30 and duration ≤ 30)
      - MEDIUM  : height ≤ 1080 and fps ≤ 60 and duration ≤ 60
      - HEAVY   : height ≤ 1440
      - EXTREME : height > 1440  (i.e. 4K and above)
    """
    if height <= 720:
        return "Light"
    if height <= 1080 and fps <= 30 and duration <= 60:
        return "Medium"
    if height <= 1080 and (fps > 30 or duration > 60):
        return "Heavy"
    if height <= 1440:
        return "Heavy"
    return "Extreme"


def _estimate_resources(width: int, height: int, fps: float, duration: float, frames: int):
    """
    Estimate VRAM (GB) and execution steps from video parameters.

    Formula:
        total_pixels = width × height × frames
        max_pixels   = 3840 × 2160 × 60 × 180  (4K, 60fps, 180s)

    VRAM scales with pixels-per-frame (resolution):
        memory_factor = (width * height) / (3840 * 2160)
        estimated_vram ∈ [1.0, 7.5] GB

    Execution time scales with total pixel count:
        time_factor = total_pixels / max_pixels
        execution_steps ∈ [1, 20]
    """
    MAX_PIXELS = 3840 * 2160 * 60 * 180
    pixels_per_frame = width * height
    total_pixels = pixels_per_frame * frames

    memory_factor = pixels_per_frame / (3840 * 2160)
    estimated_vram = max(1.0, min(7.5, round(memory_factor * 7.5, 2)))

    time_factor = total_pixels / MAX_PIXELS
    execution_steps = max(1, min(20, int(time_factor * 20) + 1))

    return estimated_vram, execution_steps


def analyze_video_opencv(file_bytes: bytes, filename: str) -> dict:
    """Extract video metadata using OpenCV. Falls back gracefully on failure."""
    try:
        import cv2
        import numpy as np

        # Write to temp file so OpenCV can open it
        suffix = os.path.splitext(filename)[-1].lower() or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        try:
            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                raise ValueError("OpenCV could not open video file")

            width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps    = float(cap.get(cv2.CAP_PROP_FPS))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

            # Guard against broken metadata
            if fps <= 0:
                fps = 30.0
            if frame_count <= 0:
                frame_count = max(1, int(fps * 10))  # assume 10s fallback

            duration = frame_count / fps

            # Resolution label
            if height >= 2160:
                res_label = "4K"
            elif height >= 1440:
                res_label = "1440p"
            elif height >= 1080:
                res_label = "1080p"
            elif height >= 720:
                res_label = "720p"
            else:
                res_label = f"{height}p"

            # Bitrate estimate from file size
            file_size_bytes = len(file_bytes)
            bitrate_bps = (file_size_bytes * 8) / max(1.0, duration)
            bitrate_mbps = round(bitrate_bps / 1_000_000, 2)

            return {
                "filename": filename,
                "file_size_mb": round(file_size_bytes / (1024 * 1024), 2),
                "width": width,
                "height": height,
                "resolution": res_label,
                "fps": round(fps, 2),
                "duration": round(duration, 2),
                "frames": frame_count,
                "codec": "H.264",  # cv2 basic probe; actual codec needs ffprobe
                "bitrate": f"{bitrate_mbps} Mbps",
            }
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    except ImportError:
        # OpenCV not available – produce sensible fallback from file size heuristic
        return _fallback_analysis(file_bytes, filename)
    except Exception as e:
        return _fallback_analysis(file_bytes, filename, error=str(e))


def _fallback_analysis(file_bytes: bytes, filename: str, error: str = None) -> dict:
    """
    When OpenCV is unavailable or fails, generate a plausible analysis
    based on file size so the system still produces a real VideoTask.
    """
    size_mb = len(file_bytes) / (1024 * 1024)

    # Heuristic: assume ~5 Mbps average bitrate → derive duration
    bitrate_mbps = 5.0
    duration = max(5.0, (size_mb * 8) / bitrate_mbps)

    # Default to 1080p/30fps for fallback
    width, height, fps = 1920, 1080, 30.0
    frames = int(fps * duration)

    return {
        "filename": filename,
        "file_size_mb": round(size_mb, 2),
        "width": width,
        "height": height,
        "resolution": "1080p",
        "fps": fps,
        "duration": round(duration, 2),
        "frames": frames,
        "codec": "Unknown",
        "bitrate": f"{bitrate_mbps} Mbps",
        "fallback": True,
        "fallback_reason": error or "OpenCV not available",
    }


def build_video_task_from_meta(meta: dict, task_id: str) -> VideoTask:
    """
    Create a deterministic VideoTask from extracted video metadata.
    No random noise – same video always produces same workload.
    """
    width      = meta["width"]
    height     = meta["height"]
    fps        = meta["fps"]
    duration   = meta["duration"]
    frames     = meta["frames"]
    resolution = meta["resolution"]

    estimated_vram, execution_steps = _estimate_resources(width, height, fps, duration, frames)
    profile_name = _classify_profile(width, height, fps, duration)

    SEVERITY_MAP = {"Light": "LOW", "Medium": "MEDIUM", "Heavy": "HIGH", "Extreme": "VERY HIGH"}
    workload_severity = SEVERITY_MAP.get(profile_name, "MEDIUM")

    task = VideoTask.__new__(VideoTask)
    # Manually set all fields (bypass __init__ to avoid random noise)
    task.task_type         = "Video"
    task.profile_name      = profile_name
    task.resolution        = resolution
    task.width             = width
    task.height            = height
    task.fps               = fps
    task.duration          = duration
    task.frames            = frames
    task.codec             = meta.get("codec", "H.264")
    task.bitrate           = meta.get("bitrate", "N/A")
    task.workload_severity = workload_severity
    task.memory_required   = estimated_vram
    task.execution_time    = execution_steps
    task.description       = f"{profile_name} Video ({resolution})"
    task.priority          = "medium"
    task.execution_progress= 0
    task.preempted         = False
    task.preemption_count  = 0
    task.original_execution_time = None
    task.id                = task_id
    task.created_time      = None
    task._set_performance_characteristics()

    return task


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL STATE
# ─────────────────────────────────────────────────────────────────────────────

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        payload = json.dumps(message, default=str)
        dead_connections = []
        for connection in self.active_connections:
            try:
                await connection.send_text(payload)
            except Exception:
                dead_connections.append(connection)
        for connection in dead_connections:
            self.disconnect(connection)


manager = ConnectionManager()
env = GPUEnvironment(scheduler="marl")
simulation_running = False
benchmark_results = None
benchmark_lock = asyncio.Lock()
last_selected_scheduler = "marl"

# Video queue: list of VideoTask objects waiting to be assigned
video_queue: List[VideoTask] = []
# Counter for task IDs
video_task_counter = 0
# Most recent MARL decision metadata
last_marl_decision: dict = {}
# Most recent incoming video metadata (for frontend display)
last_video_meta: dict = {}
# Uploaded video bytes (for HTML5 preview – stored temporarily)
uploaded_video_cache: dict = {}   # task_id -> bytes


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

async def broadcast_dashboard_state():
    state = _build_full_state()
    await manager.broadcast(state)


def _build_full_state() -> dict:
    """Combine environment dashboard state with video-pipeline-specific fields."""
    base = env.get_dashboard_state()

    # Serialise video queue
    serialised_queue = []
    for t in video_queue:
        serialised_queue.append({
            "id": t.id,
            "resolution": t.resolution,
            "fps": t.fps,
            "duration": t.duration,
            "workload_severity": t.workload_severity,
            "memory_required": t.memory_required,
        })

    base["video_queue"] = serialised_queue
    base["last_marl_decision"] = last_marl_decision
    base["last_video_meta"] = last_video_meta
    return base


def _next_task_id() -> str:
    global video_task_counter
    video_task_counter += 1
    return f"video_{video_task_counter:04d}"


def _record_env_event(message: str, event_type: str = "info"):
    env._record_event(message, event_type)


def _compute_gpu_scores(task: VideoTask) -> List[float]:
    """Return per-GPU bid scores from the MARL manager (for UI display)."""
    cluster_state = env.marl_manager.get_cluster_state(env.gpus)
    cluster_state["current_task_memory"] = task.memory_required
    cluster_state["current_task_time"] = task.execution_time

    scores = []
    for i, (gpu, agent) in enumerate(zip(env.gpus, env.marl_manager.agents)):
        import numpy as np
        score = env.marl_manager.compute_bid_score(gpu, task, agent, cluster_state)
        scores.append(float(score) if not (score != score) else -99.0)  # NaN guard
    return scores


def _assign_task_to_env(task: VideoTask) -> dict:
    """
    Run the MARL scheduling loop for one task:
    - Observe all 4 GPUs
    - MARL selects one GPU
    - Assign task
    - Record decision metadata
    Returns the decision dict.
    """
    import numpy as np

    env._register_task(task)

    gpu_scores = _compute_gpu_scores(task)

    # Select via MARL
    cluster_state = env.marl_manager.get_cluster_state(env.gpus)
    selected_gpu_id = env.marl_manager.select_gpu_for_task(task, env.gpus, cluster_state)
    selected_gpu = env.gpus[selected_gpu_id]

    # Check VRAM feasibility
    if task.memory_required > selected_gpu.memory_capacity:
        return {
            "status": "queued",
            "reason": f"All GPUs lack sufficient VRAM ({task.memory_required:.1f} GB required, max is {selected_gpu.memory_capacity} GB). Task queued.",
            "task_id": task.id,
        }

    success = env._try_assign(selected_gpu, task)

    if success:
        # Calculate reward and update agent
        reward = env.marl_manager.calculate_reward(selected_gpu, task, True)
        agent = env.marl_manager.agents[selected_gpu_id]
        cs = env.marl_manager.get_cluster_state(env.gpus)
        state = agent.get_state(selected_gpu, cs)
        next_cs = env.marl_manager.get_cluster_state(env.gpus)
        next_state = agent.get_state(selected_gpu, next_cs)
        agent.update(state, 0, reward, next_state)

        # Build decision report
        score_val = gpu_scores[selected_gpu_id]
        gpu_score_display = {}
        for i, s in enumerate(gpu_scores):
            label = f"GPU {env.gpus[i].id}"
            gpu_score_display[label] = round(s, 4)

        decision = {
            "status": "assigned",
            "task_id": task.id,
            "selected_gpu": f"GPU {selected_gpu.id}",
            "selected_gpu_index": selected_gpu_id,
            "decision_score": round(score_val, 4),
            "gpu_scores": gpu_score_display,
            "gpu_state_at_decision": {
                "memory_pct": round(selected_gpu.get_memory_usage_percentage(), 1),
                "temperature": selected_gpu.temperature,
                "queue": selected_gpu.get_queue_length(),
                "running": selected_gpu.get_running_tasks_count(),
                "fragmentation": round(selected_gpu.get_fragmentation_percentage(), 1),
                "crashed": selected_gpu.crashed,
                "status": "CRASHED" if selected_gpu.crashed else (
                    "BUSY" if selected_gpu.get_total_load() > 2 else "ACTIVE"
                ),
            },
        }
        return decision
    else:
        # Assignment failed – try least loaded fallback
        gpu = min(env.gpus, key=lambda g: g.get_total_load())
        if env._try_assign(gpu, task):
            return {
                "status": "assigned_fallback",
                "task_id": task.id,
                "selected_gpu": f"GPU {gpu.id}",
                "reason": "Primary selection failed; assigned to least-loaded GPU.",
            }
        return {
            "status": "queued",
            "task_id": task.id,
            "reason": "No GPU could accept this task right now. Task queued.",
        }


# ─────────────────────────────────────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="AETHERGRID Video GPU Scheduler API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# VIDEO UPLOAD & ANALYSIS  (STEP 2 & 3)
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/analyze-video")
async def analyze_video(file: UploadFile = File(...)):
    """
    Accept a video file upload, extract metadata via OpenCV, derive a VideoTask,
    and immediately schedule it via MARL onto one of the 4 simulated GPUs.
    """
    global last_marl_decision, last_video_meta

    # Validate extension
    fname = file.filename or "upload.mp4"
    ext = os.path.splitext(fname)[-1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return {
            "error": f"Unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        }

    # Read bytes
    try:
        file_bytes = await file.read()
    except Exception as e:
        return {"error": f"Failed to read uploaded file: {e}"}

    if len(file_bytes) == 0:
        return {"error": "Uploaded file is empty."}

    # Analyse
    meta = analyze_video_opencv(file_bytes, fname)
    last_video_meta = meta

    # Log
    _record_env_event(f"Video uploaded: {fname}", "info")
    _record_env_event(
        f"Video analyzed: {meta['width']}×{meta['height']}, {meta['fps']} FPS, {meta['duration']}s",
        "info",
    )

    # Build VideoTask
    task_id = _next_task_id()
    try:
        task = build_video_task_from_meta(meta, task_id)
    except Exception as e:
        return {"error": f"Failed to build VideoTask: {e}"}

    _record_env_event(f"Workload classified as {task.workload_severity} ({task.profile_name})", "info")
    _record_env_event(f"Estimated VRAM: {task.memory_required} GB", "info")

    # Schedule via MARL
    _record_env_event("MARL evaluating 4 GPUs…", "info")
    try:
        decision = _assign_task_to_env(task)
    except Exception as e:
        decision = {"status": "error", "reason": str(e), "task_id": task_id}

    if decision.get("status") in ("queued", "error"):
        video_queue.append(task)
        _record_env_event(f"Task {task_id} queued: {decision.get('reason', '')}", "warning")
    else:
        _record_env_event(f"MARL selected {decision.get('selected_gpu', '?')}", "success")
        _record_env_event(f"Video {task_id} assigned to {decision.get('selected_gpu', '?')}", "success")

    last_marl_decision = {**decision, "task_meta": meta}

    # Cache video bytes for preview serving
    uploaded_video_cache[task_id] = (file_bytes, ext, fname)

    # Push real-time state to all WebSocket clients
    await broadcast_dashboard_state()

    return {
        "task_id": task_id,
        "meta": meta,
        "task": {
            "id": task.id,
            "profile_name": task.profile_name,
            "workload_severity": task.workload_severity,
            "memory_required": task.memory_required,
            "execution_steps": task.execution_time,
            "resolution": task.resolution,
            "fps": task.fps,
            "duration": task.duration,
            "frames": task.frames,
            "codec": task.codec,
            "bitrate": task.bitrate,
        },
        "decision": decision,
    }


@app.get("/video-preview/{task_id}")
async def video_preview(task_id: str):
    """Serve uploaded video bytes for HTML5 preview in the frontend."""
    if task_id not in uploaded_video_cache:
        from fastapi.responses import JSONResponse
        return JSONResponse({"error": "Video not found"}, status_code=404)

    file_bytes, ext, fname = uploaded_video_cache[task_id]
    ext_to_mime = {
        ".mp4": "video/mp4",
        ".avi": "video/x-msvideo",
        ".mov": "video/quicktime",
        ".mkv": "video/x-matroska",
        ".webm": "video/webm",
    }
    mime = ext_to_mime.get(ext, "video/mp4")
    from fastapi.responses import Response
    return Response(content=file_bytes, media_type=mime)


# ─────────────────────────────────────────────────────────────────────────────
# SIMULATION CONTROL
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/start")
@app.post("/api/simulation/start")
async def start_simulation():
    global simulation_running
    simulation_running = True
    await broadcast_dashboard_state()
    return {"status": "started"}


@app.post("/pause")
@app.post("/api/simulation/pause")
async def pause_simulation():
    global simulation_running
    simulation_running = False
    await broadcast_dashboard_state()
    return {"status": "paused"}


@app.post("/reset")
@app.post("/api/simulation/reset")
async def reset_simulation():
    global env, simulation_running, last_selected_scheduler, video_queue
    global last_marl_decision, last_video_meta, video_task_counter
    env = GPUEnvironment(scheduler=last_selected_scheduler)
    simulation_running = False
    video_queue = []
    last_marl_decision = {}
    last_video_meta = {}
    video_task_counter = 0
    await broadcast_dashboard_state()
    return {"status": "reset"}


class SchedulerRequest(BaseModel):
    scheduler: str


@app.post("/set-scheduler")
@app.post("/api/simulation/set-scheduler")
async def set_scheduler(req: SchedulerRequest):
    global last_selected_scheduler
    scheduler = req.scheduler
    allowed = {
        "random", "round_robin", "fcfs", "least_loaded", "rl", "marl",
        "traditional_fcfs", "traditional_round_robin", "traditional_least_loaded",
    }
    if scheduler not in allowed:
        return {"status": "error", "message": "invalid scheduler"}
    last_selected_scheduler = scheduler
    env.scheduler = scheduler
    return {"status": "ok", "scheduler": env.scheduler}


@app.get("/dashboard-state")
@app.get("/api/simulation/dashboard-state")
def get_dashboard_state():
    return _build_full_state()


# ─────────────────────────────────────────────────────────────────────────────
# VIDEO QUEUE DRAIN (background step)
# ─────────────────────────────────────────────────────────────────────────────

def _try_drain_queue():
    """Attempt to assign queued videos to now-available GPUs."""
    if not video_queue:
        return

    assigned_indices = []
    for i, task in enumerate(video_queue):
        if env.task_queue.get_task_status(task.id) is not None and env.task_queue.get_task_status(task.id).value != "QUEUED":
            assigned_indices.append(i)
            continue
        for gpu in env.gpus:
            if gpu.is_available_for_task(task.memory_required):
                success = env._try_assign(gpu, task)
                if success:
                    _record_env_event(
                        f"Queued task {task.id} assigned to GPU {gpu.id} from queue", "success"
                    )
                    assigned_indices.append(i)
                    break

    for i in sorted(assigned_indices, reverse=True):
        video_queue.pop(i)


# ─────────────────────────────────────────────────────────────────────────────
# WEBSOCKET
# ─────────────────────────────────────────────────────────────────────────────

@app.websocket("/ws/simulation")
async def websocket_simulation(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        await websocket.send_text(json.dumps(_build_full_state(), default=str))
        while True:
            if simulation_running:
                env.step()
                _try_drain_queue()
                state = _build_full_state()
                await manager.broadcast(state)
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:
        manager.disconnect(websocket)


# ─────────────────────────────────────────────────────────────────────────────
# BENCHMARKS
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/run-benchmarks")
@app.post("/api/simulation/run-benchmarks")
async def run_benchmarks(steps: int = 50, runs: int = 10, seed: int = 42):
    global benchmark_results
    async with benchmark_lock:
        results = await asyncio.to_thread(benchmark_all_schedulers, steps, runs, seed)
        benchmark_results = results
    return {
        "status": "completed",
        "schedulers": [r.get("Scheduler") for r in (benchmark_results or [])],
    }


@app.get("/benchmarks")
@app.get("/api/simulation/benchmarks")
async def get_benchmarks():
    if benchmark_results is None:
        return {
            "available": False,
            "message": "No benchmark results. POST /run-benchmarks to run.",
        }
    return {"available": True, "results": benchmark_results}


if __name__ == "__main__":
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)