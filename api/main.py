"""
FastAPI backend — Week 6.

Endpoints:
  GET  /health                 status + feature flags
  GET  /demo                   list of pre-computed demo results
  POST /analyze                upload model + CSV, start a job (if uploads enabled)
  GET  /results/{job_id}       poll job status / partial / final results
  GET  /report/{job_id}/pdf    download the PDF report
  GET  /jobs                   debug listing (only if ENABLE_JOBS_ENDPOINT=1)

Environment variables:
  ENABLE_UPLOADS         "1" (default) or "0" — turn off on the public deployment
  ALLOWED_ORIGINS        comma-separated CORS origins, default "*"
  ENABLE_JOBS_ENDPOINT   "1" to expose /jobs (debug only)
  GEMINI_API_KEY         needed for Agent 3 on uploaded analyses
"""
import gc
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

VERSION = "1.2.0"
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_PATH = os.path.join(ROOT_DIR, "demo", "demo_results.json")
DEMO_PREFIX = "demo-"

app = FastAPI(
    title="AI Autopsy API",
    description="Autonomous ML failure investigation system",
    version=VERSION,
)

_origins = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,  # we use no cookies
    allow_methods=["*"],
    allow_headers=["*"],
)

jobs: dict = {}  # in-memory job store (lost on restart)
analysis_lock = threading.Lock()  # 512 MB instance: one analysis at a time
os.makedirs("tmp", exist_ok=True)


def uploads_enabled() -> bool:
    """Return True when model/CSV uploads are enabled."""
    return os.getenv("ENABLE_UPLOADS", "1") == "1"


# ── Demo data ─────────────────────────────────────────────────────────────────

def load_demo_jobs() -> int:
    """Loads pre-computed results into the job store at startup."""
    if not os.path.exists(DEMO_PATH):
        logger.warning(
            f"No demo data at {DEMO_PATH} — demo mode empty. "
            "Run: python3 scripts/generate_demo_data.py"
        )
        return 0
    with open(DEMO_PATH) as f:
        demos = json.load(f)
    for job_id, job in demos.items():
        jobs[job_id] = job
    logger.info(f"Loaded {len(demos)} demo results")
    return len(demos)


load_demo_jobs()


# ── Validators ────────────────────────────────────────────────────────────────

def validate_model_file(file_path: str):
    """
    Returns None if the file loads as a model with predict(), else an error string.
    SECURITY: joblib.load executes code embedded in the file. That is why
    uploads must be disabled (ENABLE_UPLOADS=0) on any public deployment.
    """
    try:
        import joblib

        model = joblib.load(file_path)
        has_predict = hasattr(model, "predict")
        del model
        gc.collect()
        if not has_predict:
            return (
                "File loaded but has no predict() method. "
                "Upload a trained sklearn classifier."
            )
        return None
    except Exception as e:
        return (
            f"Could not load model file: {e}. "
            "Upload a joblib-saved sklearn .pkl file."
        )


def validate_csv_file(file_path: str):
    """Validate that the uploaded CSV has predicted/actual columns and rows."""
    try:
        import pandas as pd

        df = pd.read_csv(file_path)
        for col in ("predicted", "actual"):
            if col not in df.columns:
                return (
                    f"CSV is missing the '{col}' column. "
                    "Use scripts/train_models.py to generate valid CSVs."
                )
        if len(df) == 0:
            return "CSV has 0 rows — no mispredictions to analyse."
        return None
    except Exception as e:
        return f"Could not read CSV file: {e}"


# ── Background task ───────────────────────────────────────────────────────────

def run_analysis(job_id: str, model_path: str, csv_path: str, model_name: str):
    """Serialize analyses so a 512 MB instance only runs one at a time."""
    with analysis_lock:  # later jobs wait here with status "queued"
        _run_analysis(job_id, model_path, csv_path, model_name)


def _run_analysis(job_id: str, model_path: str, csv_path: str, model_name: str):
    """
    Runs the 3-agent graph. Uses graph.stream(stream_mode="values"), which
    yields the full state after every node, so we can publish partial results
    (Agent 1 output appears while Agents 2/3 are still running).
    """
    logger.info(f"Job {job_id[:8]} starting — {model_name}")
    jobs[job_id]["status"] = "running"
    t0 = time.time()

    try:
        from src.graph import build_graph, make_initial_state

        graph = build_graph()
        final = None

        for snapshot in graph.stream(
            make_initial_state(model_path, csv_path, model_name),
            stream_mode="values",
        ):
            final = snapshot
            jobs[job_id].update(
                {
                    "investigator": snapshot.get("investigator_output"),
                    "counterfactual": snapshot.get("counterfactual_output"),
                    "report": snapshot.get("report_output"),
                    "timing": snapshot.get("timing") or {},
                }
            )

        total_s = round(time.time() - t0, 2)

        if final is None or final.get("error"):
            err = (final or {}).get("error", "Pipeline produced no output")
            jobs[job_id].update({"status": "failed", "error": err, "total_s": total_s})
            logger.error(f"Job {job_id[:8]} failed: {err}")
            return

        jobs[job_id].update({"status": "complete", "total_s": total_s, "error": None})
        logger.info(f"Job {job_id[:8]} complete in {total_s}s")

    except Exception as e:
        total_s = round(time.time() - t0, 2)
        logger.error(f"Job {job_id[:8]} crashed after {total_s}s: {e}")
        jobs[job_id].update({"status": "failed", "error": str(e), "total_s": total_s})
    finally:
        tmp_dir = f"tmp/{job_id}"
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir)
        gc.collect()


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Also used by the frontend to wake the free-tier server."""
    return {
        "status": "ok",
        "version": VERSION,
        "jobs_in_memory": len(jobs),
        "uploads_enabled": uploads_enabled(),
    }


@app.get("/demo")
async def list_demos():
    """List pre-computed demo jobs available at startup."""
    items = []
    for jid, j in jobs.items():
        if jid.startswith(DEMO_PREFIX):
            items.append(
                {
                    "job_id": jid,
                    "label": j.get("model_name"),
                    "severity": (j.get("report") or {}).get("severity"),
                    "total_failures": (j.get("investigator") or {}).get(
                        "total_failures"
                    ),
                }
            )
    return {"demos": sorted(items, key=lambda d: d["job_id"])}


@app.post("/analyze")
async def analyze(
    background_tasks: BackgroundTasks,
    model_file: UploadFile = File(...),
    csv_file: UploadFile = File(...),
    model_name: str = Form("Unknown Model"),
):
    """Upload a model (.pkl) and mispredictions (.csv) to run the 3-agent pipeline."""
    if not uploads_enabled():
        raise HTTPException(
            403,
            "Uploads are disabled on this deployment (pickle files can execute "
            "code). Try a demo, or run AI Autopsy locally to analyse your own model.",
        )

    if not model_file.filename.endswith(".pkl"):
        raise HTTPException(
            400, "Model file must be a .pkl file (joblib-saved sklearn model)"
        )
    if not csv_file.filename.endswith(".csv"):
        raise HTTPException(400, "CSV file must be a .csv file")

    job_id = str(uuid.uuid4())
    tmp_dir = f"tmp/{job_id}"
    os.makedirs(tmp_dir, exist_ok=True)
    model_path = f"{tmp_dir}/model.pkl"
    csv_path = f"{tmp_dir}/mispredictions.csv"

    with open(model_path, "wb") as f:
        shutil.copyfileobj(model_file.file, f)
    with open(csv_path, "wb") as f:
        shutil.copyfileobj(csv_file.file, f)

    model_error = validate_model_file(model_path)
    if model_error:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise HTTPException(400, model_error)

    csv_error = validate_csv_file(csv_path)
    if csv_error:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise HTTPException(400, csv_error)

    jobs[job_id] = {"status": "queued", "model_name": model_name}
    background_tasks.add_task(run_analysis, job_id, model_path, csv_path, model_name)

    logger.info(f"Job {job_id[:8]} queued — {model_file.filename}")
    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Poll GET /results/{job_id} every 3s.",
    }


@app.get("/results/{job_id}")
async def get_results(job_id: str):
    """Poll job status, partial outputs, or final analysis results."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(
            404, f"Job {job_id} not found (the server may have restarted)."
        )
    return job


# Plain `def` (not async): FastAPI runs it in a worker thread, so the
# 1-2 second PDF render does not block other requests.
@app.get("/report/{job_id}/pdf")
def download_pdf(job_id: str):
    """Render and download a completed job report as PDF."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(
            404, f"Job {job_id} not found (the server may have restarted)."
        )
    if job.get("status") != "complete":
        raise HTTPException(
            409, "Analysis is not complete yet — try again in a moment."
        )

    try:
        from src.pdf_generator import generate_pdf

        pdf_bytes = generate_pdf(job)
    except (ImportError, OSError) as e:
        logger.error(f"PDF libraries unavailable: {e}")
        raise HTTPException(
            501, f"PDF generation is unavailable on this server: {e}"
        )
    except Exception as e:
        logger.error(f"PDF generation failed for {job_id[:8]}: {e}")
        raise HTTPException(500, f"PDF generation failed: {e}")

    safe_name = re.sub(
        r"[^A-Za-z0-9_-]+", "_", job.get("model_name") or "report"
    ).strip("_")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="ai-autopsy-{safe_name}.pdf"'
        },
    )


@app.get("/jobs")
async def list_jobs():
    """Debug only. Disabled by default: it would expose every visitor's job ID."""
    if os.getenv("ENABLE_JOBS_ENDPOINT", "0") != "1":
        raise HTTPException(404, "Not found")
    return {
        "total": len(jobs),
        "jobs": [
            {
                "job_id": jid,
                "status": j.get("status"),
                "model": j.get("model_name", "unknown"),
                "total_s": j.get("total_s"),
            }
            for jid, j in jobs.items()
        ],
    }
