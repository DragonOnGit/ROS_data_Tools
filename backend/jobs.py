"""Cancellable background jobs and progress events.

The worker side is deliberately independent of Qt so it can be hosted by a
FastAPI sidecar and exercised directly in unit tests.
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class CancellationToken:
    _event: threading.Event = field(default_factory=threading.Event)

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled():
            raise RuntimeError("Job cancelled")


@dataclass
class Job:
    id: str
    stage: str
    status: str = "queued"
    current: int = 0
    total: int = 0
    message: str = ""
    result: Any = None
    error: Optional[str] = None
    created_at: str = field(default_factory=_now)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    token: CancellationToken = field(default_factory=CancellationToken)
    future: Optional[Future] = field(default=None, repr=False)

    def event(self) -> Dict[str, Any]:
        event = {
            "type": "job.progress" if self.status == "running" else f"job.{self.status}",
            "job_id": self.id,
            "stage": self.stage,
            "current": self.current,
            "total": self.total,
            "message": self.message,
            "status": self.status,
            "error": self.error,
        }
        if self.status == "completed":
            event["result"] = self.result
        return event


class JobManager:
    """Run blocking bag operations without tying them to an event loop."""

    def __init__(self, max_workers: int = 2, loop: Optional[asyncio.AbstractEventLoop] = None):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ros-tools")
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.RLock()
        self._subscribers: List[asyncio.Queue] = []
        self._loop = loop

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue()
        with self._lock:
            self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        with self._lock:
            if queue in self._subscribers:
                self._subscribers.remove(queue)

    def _publish(self, event: Dict[str, Any]) -> None:
        with self._lock:
            subscribers = list(self._subscribers)
        if not subscribers:
            return
        loop = self._loop
        for queue in subscribers:
            if loop and loop.is_running():
                loop.call_soon_threadsafe(queue.put_nowait, event)

    def _update(self, job: Job, **values: Any) -> None:
        with self._lock:
            for key, value in values.items():
                setattr(job, key, value)
            event = job.event()
        self._publish(event)

    def submit(
        self,
        stage: str,
        task: Callable[[CancellationToken, Callable[[int, int, str], None]], Any],
    ) -> Job:
        job = Job(id=str(uuid.uuid4()), stage=stage)
        with self._lock:
            self._jobs[job.id] = job

        def progress(current: int, total: int = 0, message: str = "") -> None:
            self._update(job, current=int(current), total=int(total), message=str(message))

        def run() -> Any:
            self._update(job, status="running", started_at=_now())
            try:
                result = task(job.token, progress)
                if job.token.is_cancelled():
                    self._update(job, status="cancelled", finished_at=_now(), message="已取消")
                    return None
                self._update(job, status="completed", result=result, finished_at=_now())
                return result
            except Exception as exc:
                status = "cancelled" if job.token.is_cancelled() else "failed"
                self._update(job, status=status, error=str(exc), finished_at=_now())
                raise

        job.future = self._executor.submit(run)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job:
            return False
        job.token.cancel()
        self._update(job, message="正在取消...")
        return True

    def snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [job.event() for job in self._jobs.values()]

    def close(self) -> None:
        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            job.token.cancel()
        self._executor.shutdown(wait=True, cancel_futures=True)
