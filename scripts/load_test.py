"""
Load / reliability test against a deployed AI Autopsy API.

Usage:
    python3 scripts/load_test.py https://YOUR-API.onrender.com [runs]

Each run: upload churn model + CSV -> poll until complete -> download PDF.
Target: 9/10 runs succeed.
Requires ENABLE_UPLOADS=1 on the server (turn it off AFTER this test).
"""
import statistics
import sys
import time

import httpx

if len(sys.argv) < 2:
    sys.exit(
        "Usage: python3 scripts/load_test.py https://YOUR-API.onrender.com [runs]"
    )

BASE = sys.argv[1].rstrip("/")
RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
MODEL = sys.argv[3] if len(sys.argv) > 3 else "models/churn_rf.pkl"
CSV = "data/mispredictions/churn_wrong.csv"
POLL_EVERY, MAX_WAIT = 3, 240

model_bytes = open(MODEL, "rb").read()
csv_bytes = open(CSV, "rb").read()
print(f"Model upload size: {len(model_bytes)/1e6:.1f} MB")

print(f"Waking {BASE} (first call may take ~1 minute)...")
health = httpx.get(f"{BASE}/health", timeout=150).json()
print(f"  health: {health}")
if not health.get("uploads_enabled", True):
    sys.exit("Uploads are disabled on the server. Set ENABLE_UPLOADS=1 for the test.")

ok, times, failures = 0, [], []

for i in range(1, RUNS + 1):
    t0 = time.time()
    try:
        r = httpx.post(
            f"{BASE}/analyze",
            files={
                "model_file": (
                    "churn_rf.pkl",
                    model_bytes,
                    "application/octet-stream",
                ),
                "csv_file": ("churn_wrong.csv", csv_bytes, "text/csv"),
            },
            data={"model_name": f"Load test {i}"},
            timeout=120,
        )
        r.raise_for_status()
        job_id = r.json()["job_id"]

        status, job = "queued", {}
        while time.time() - t0 < MAX_WAIT:
            job = httpx.get(f"{BASE}/results/{job_id}", timeout=30).json()
            status = job.get("status")
            if status in ("complete", "failed"):
                break
            time.sleep(POLL_EVERY)

        if status != "complete":
            raise RuntimeError(f"status={status} error={job.get('error')}")

        report = job.get("report") or {}
        if report.get("error"):
            raise RuntimeError(f"reporter error: {report['error'][:100]}")

        pdf = httpx.get(f"{BASE}/report/{job_id}/pdf", timeout=60)
        if pdf.status_code != 200 or pdf.content[:4] != b"%PDF":
            raise RuntimeError(f"PDF failed: HTTP {pdf.status_code}")

        elapsed = time.time() - t0
        times.append(elapsed)
        ok += 1
        print(
            f"  Run {i:2d}: OK   {elapsed:5.1f}s  "
            f"severity={report.get('severity')}  pdf={len(pdf.content)//1024}KB"
        )

    except Exception as e:
        failures.append((i, str(e)))
        print(f"  Run {i:2d}: FAIL {time.time() - t0:5.1f}s  {e}")

    time.sleep(5)  # breathing room for the free tier + Gemini rate limit

print("\n" + "=" * 50)
print(f"Succeeded: {ok}/{RUNS}")
if times:
    print(f"Time per run: avg {statistics.mean(times):.1f}s, max {max(times):.1f}s")
for i, err in failures:
    print(f"  Run {i}: {err}")
print("PASS" if ok >= RUNS * 0.9 else "FAIL — read the failures above and the Render logs")
