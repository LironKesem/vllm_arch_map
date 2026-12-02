#!/usr/bin/env python3
"""Stdlib-only REST API wrapper for vllm_arch_map/run_ab_regression.py."""

import json
import os
import shutil
import subprocess
import threading
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

VLLM_VENV = os.getenv("VLLM_VENV", "/opt/vllm")
PYTHON_BIN = os.getenv("VLLM_PYTHON_BIN", f"{VLLM_VENV}/bin/python")
ARCH_MAP_DIR = Path(os.getenv("ARCH_MAP_DIR", "/opt/vllm_arch_map"))
RUN_SCRIPT = Path(os.getenv("MODEL_ARCH_MAP_SCRIPT", str(ARCH_MAP_DIR / "run_ab_regression.py")))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "/work/out"))
AB_CONFIG_PATH = Path(os.getenv("AB_CONFIG", "/opt/arch-map-api/ab_config.json"))
HOST = os.getenv("API_HOST", "0.0.0.0")
PORT = int(os.getenv("API_PORT", "8080"))

DEFAULT_AB_CONFIG: Dict[str, Any] = {
    "gpu": 0,
    "model": "nvidia/Qwen3-30B-A3B-NVFP4",
    "config_a": "cutlass: --linear-backend cutlass",
    "config_b": "b12x: --linear-backend flashinfer_b12x --moe-backend flashinfer_b12x --enforce-eager",
    "common_flags": "--trust-remote-code --gpu-memory-utilization 0.8",
    "workload": ["prefill:128,1,2"],
    "ncu": True,
}


def load_default_config() -> Dict[str, Any]:
    if AB_CONFIG_PATH.exists():
        try:
            data = json.loads(AB_CONFIG_PATH.read_text(encoding="utf-8"))
            merged = dict(DEFAULT_AB_CONFIG)
            merged.update(data)
            return merged
        except Exception:
            pass
    else:
        try:
            AB_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
            AB_CONFIG_PATH.write_text(json.dumps(DEFAULT_AB_CONFIG, indent=2), encoding="utf-8")
        except Exception:
            pass
    return dict(DEFAULT_AB_CONFIG)


class JobManager:
    def __init__(self) -> None:
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self._state_lock = threading.Lock()
        self._gpu_locks: Dict[int, threading.Lock] = {}
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    def _get_gpu_lock(self, gpu: int) -> threading.Lock:
        with self._state_lock:
            if gpu not in self._gpu_locks:
                self._gpu_locks[gpu] = threading.Lock()
            return self._gpu_locks[gpu]

    def build_command(self, params: Dict[str, Any], job_out_dir: Path) -> List[str]:
        cmd = [
            PYTHON_BIN,
            str(RUN_SCRIPT),
            "--model", str(params["model"]),
            "--config-a", str(params["config_a"]),
            "--config-b", str(params["config_b"]),
            "--common-flags", str(params["common_flags"]),
            "--workload", *([str(params["workload"])] if isinstance(params.get("workload"), str) else [str(w) for w in params.get("workload", ["prefill:128,1,2"])]),
            "-o", str(job_out_dir),
        ]
        if params.get("ncu", True):
            cmd.append("--ncu")
        return cmd

    def submit(self, overrides: Dict[str, Any]) -> Dict[str, Any]:
        params = load_default_config()
        params.update({k: v for k, v in overrides.items() if v is not None})

        gpu = int(params.get("gpu", 0))
        job_id = f"ab_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job_out_dir = OUTPUT_DIR / job_id
        job_out_dir.mkdir(parents=True, exist_ok=True)
        log_path = job_out_dir / "runner.log"
        cmd = self.build_command(params, job_out_dir)

        record: Dict[str, Any] = {
            "job_id": job_id,
            "status": "queued",
            "gpu": gpu,
            "params": params,
            "command": cmd,
            "output_dir": str(job_out_dir),
            "log_file": str(log_path),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "started_at": None,
            "finished_at": None,
            "return_code": None,
            "error": None,
        }
        with self._state_lock:
            self.jobs[job_id] = record

        t = threading.Thread(target=self._run_worker, args=(job_id,), daemon=True)
        t.start()
        return record

    def _run_worker(self, job_id: str) -> None:
        with self._state_lock:
            record = self.jobs[job_id]
        gpu_lock = self._get_gpu_lock(record["gpu"])

        with gpu_lock:
            with self._state_lock:
                record["status"] = "running"
                record["started_at"] = datetime.now(timezone.utc).isoformat()

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(record["gpu"])
            env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

            log_path = Path(record["log_file"])
            try:
                with log_path.open("w", encoding="utf-8") as lf:
                    proc = subprocess.run(
                        record["command"],
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        env=env,
                        cwd=str(ARCH_MAP_DIR),
                        check=False,
                    )
                with self._state_lock:
                    record["return_code"] = proc.returncode
                    record["status"] = "succeeded" if proc.returncode == 0 else "failed"
            except Exception as exc:
                with self._state_lock:
                    record["error"] = str(exc)
                    record["status"] = "failed"
            finally:
                with self._state_lock:
                    record["finished_at"] = datetime.now(timezone.utc).isoformat()

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._state_lock:
            rec = self.jobs.get(job_id)
            return dict(rec) if rec else None

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._state_lock:
            return [dict(j) for j in self.jobs.values()]

    def zip_traces(self, job_id: str) -> Path:
        rec = self.get_job(job_id)
        if not rec:
            raise FileNotFoundError(job_id)
        out_dir = Path(rec["output_dir"])
        archive_base = out_dir.parent / f"{job_id}_traces"
        return Path(shutil.make_archive(str(archive_base), "zip", root_dir=out_dir))


MANAGER = JobManager()


class APIHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, code: int, text: str) -> None:
        body = text.encode("utf-8", errors="replace")
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)

        if path == "/health":
            self._send_json(HTTPStatus.OK, {
                "status": "ok",
                "python_bin": PYTHON_BIN,
                "python_exists": Path(PYTHON_BIN).exists(),
                "script": str(RUN_SCRIPT),
                "script_exists": RUN_SCRIPT.exists(),
                "ncu_path": shutil.which("ncu"),
                "output_dir": str(OUTPUT_DIR),
            })
            return

        if path == "/config":
            self._send_json(HTTPStatus.OK, load_default_config())
            return

        if path == "/jobs":
            self._send_json(HTTPStatus.OK, {"jobs": MANAGER.list_jobs()})
            return

        if path.startswith("/jobs/"):
            parts = path.split("/")
            job_id = parts[2]
            job = MANAGER.get_job(job_id)
            if not job:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Job {job_id} not found"})
                return

            if len(parts) == 3:
                self._send_json(HTTPStatus.OK, job)
                return

            if len(parts) == 4 and parts[3] == "logs":
                tail = int(query.get("tail", ["200"])[0])
                log_path = Path(job["log_file"])
                if not log_path.exists():
                    self._send_text(HTTPStatus.OK, "")
                    return
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                self._send_text(HTTPStatus.OK, "\n".join(lines[-tail:]))
                return

            if len(parts) == 4 and parts[3] == "trace":
                if job["status"] in ("queued", "running"):
                    self._send_json(HTTPStatus.CONFLICT, {"error": f"Job is {job['status']}"})
                    return
                zip_path = MANAGER.zip_traces(job_id)
                data = zip_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="{zip_path.name}"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return

        if path == "/config":
            cfg = load_default_config()
            cfg.update(body)
            AB_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
            AB_CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            self._send_json(HTTPStatus.OK, cfg)
            return

        if path == "/jobs/ab-regression":
            job = MANAGER.submit(body)
            self._send_json(HTTPStatus.ACCEPTED, job)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[{datetime.now(timezone.utc).isoformat()}] {self.address_string()} - {fmt % args}", flush=True)


if __name__ == "__main__":
    load_default_config()
    server = ThreadingHTTPServer((HOST, PORT), APIHandler)
    print(f"arch-map-api listening on http://{HOST}:{PORT}", flush=True)
    server.serve_forever()