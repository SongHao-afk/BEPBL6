"""Bounded in-memory queue for slow full-page scans. Single process by design."""
from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

log = logging.getLogger(__name__)


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class QueueFull(Exception):
    pass


class ScanManager:
    def __init__(self, service, capacity: int = 8, ttl_seconds: int = 3600):
        self.service = service
        self.capacity = capacity
        self.ttl_seconds = ttl_seconds
        self.lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="upig_crawl")
        self._closed = False

    def submit(self, url: str) -> dict:
        with self.lock:
            if self._closed:
                raise RuntimeError("Scan service is stopping")
            self._prune()
            active = sum(j["status"] in ("queued", "running") for j in self.jobs.values())
            if active >= self.capacity:
                raise QueueFull("Too many active scans; retry later")
            job_id = uuid.uuid4().hex
            job = {
                "scan_id": job_id,
                "url": url,
                "status": "queued",
                "created_at": iso_now(),
                "started_at": None,
                "completed_at": None,
                "result": None,
                "error": None,
                "_updated": time.monotonic(),
            }
            self.jobs[job_id] = job
            self.executor.submit(self._run, job_id, url)
            return self._public(job)

    def _run(self, job_id: str, url: str):
        with self.lock:
            job = self.jobs[job_id]
            job.update(status="running", started_at=iso_now(), _updated=time.monotonic())
        try:
            result = self.service.scan_url(url)
            with self.lock:
                job.update(status="completed", result=result, completed_at=iso_now(),
                           _updated=time.monotonic())
        except Exception as exc:
            log.exception("U-PIG scan %s failed", job_id)
            with self.lock:
                job.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:150]}",
                           completed_at=iso_now(), _updated=time.monotonic())

    def get(self, job_id: str) -> dict | None:
        with self.lock:
            self._prune()
            job = self.jobs.get(job_id)
            return self._public(job) if job else None

    def counts(self) -> dict[str, int]:
        with self.lock:
            self._prune()
            active = sum(j["status"] in ("queued", "running") for j in self.jobs.values())
            return {"active": active, "capacity": self.capacity}

    def _prune(self):
        now = time.monotonic()
        for k in list(self.jobs):
            j = self.jobs[k]
            if j["status"] in ("completed", "failed") and now - j["_updated"] > self.ttl_seconds:
                del self.jobs[k]

    @staticmethod
    def _public(job: dict) -> dict:
        return {k: v for k, v in job.items() if not k.startswith("_")}

    def close(self):
        with self.lock:
            self._closed = True
        # Let completed current requests finish, but do not block shutdown indefinitely.
        self.executor.shutdown(wait=False, cancel_futures=True)
