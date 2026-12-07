from __future__ import annotations

import asyncio
import datetime
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional


@dataclass
class JobState:
    id: str
    kind: str
    title: str
    status: str = "running"  # running | succeeded | failed | cancelled
    created_at: str = field(
        default_factory=lambda: datetime.datetime.now().strftime("%H:%M:%S")
    )
    finished_at: Optional[str] = None
    result: Optional[Any] = None
    error: Optional[str] = None
    log_count: int = 0

    def to_summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "status": self.status,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "result": self.result,
            "error": self.error,
            "log_count": self.log_count,
        }


class LogHub:
    """Broadcasts live console logs and job updates over SSE."""

    def __init__(self, max_lines: int = 2000, max_finished_jobs: int = 50) -> None:
        self._max_lines = max_lines
        self._max_finished_jobs = max_finished_jobs
        self._global_logs: list[dict[str, Any]] = []
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self.jobs: dict[str, JobState] = {}
        self.active_job_id: Optional[str] = None
        self._active_task: Optional[asyncio.Task[Any]] = None
        self._cancelled_jobs: set[str] = set()
        self._cancelling_jobs: set[str] = set()
        self._closing: bool = False

    def reset_shutdown(self) -> None:
        self._closing = False

    def close(self) -> None:
        self._closing = True
        sentinel = {"type": "_shutdown"}
        for q in list(self._subscribers):
            try:
                q.put_nowait(sentinel)
            except asyncio.QueueFull:
                try:
                    q.get_nowait()
                    q.put_nowait(sentinel)
                except (asyncio.QueueEmpty, asyncio.QueueFull):
                    pass

    def create_job(self, kind: str, title: str) -> JobState:
        job = JobState(id=uuid.uuid4().hex[:10], kind=kind, title=title)
        self.jobs[job.id] = job
        self.active_job_id = job.id
        self._active_task = None
        self.emit_event("job", job.to_summary())
        self.log(f"=== 开始任务: {title} ===", level="info", job_id=job.id)
        return job

    def attach_task(self, job_id: str, task: asyncio.Task[Any]) -> None:
        if self.active_job_id == job_id:
            self._active_task = task

    def is_cancelled(self, job_id: Optional[str]) -> bool:
        return bool(job_id and job_id in self._cancelled_jobs)

    def is_cancelling(self, job_id: Optional[str]) -> bool:
        return bool(job_id and job_id in self._cancelling_jobs)

    def begin_cancel_active_job(self) -> tuple[Optional[str], Optional[asyncio.Task[Any]]]:
        """Marks the active job as cancelling and cancels its task without releasing active_job_id yet."""
        job_id = self.active_job_id
        task = self._active_task
        if job_id:
            self._cancelled_jobs.add(job_id)
            self._cancelling_jobs.add(job_id)
        if task is not None and not task.done():
            task.cancel()
        return job_id, task

    def cancel_active_job(self, reason: str = "用户手动终止") -> bool:
        job_id, task = self.begin_cancel_active_job()
        cancelled = False
        if job_id:
            self.finish_job(job_id, status="cancelled", error=reason)
            cancelled = True
        if task is not None:
            cancelled = True
        self._active_task = None
        return cancelled

    def _prune_finished_jobs(self) -> None:
        if self._max_finished_jobs < 0:
            return
        finished_ids = [
            jid
            for jid, job in self.jobs.items()
            if job.status in ("succeeded", "failed", "cancelled") and jid != self.active_job_id
        ]
        excess = len(finished_ids) - self._max_finished_jobs
        if excess <= 0:
            return
        for jid in finished_ids[:excess]:
            self.jobs.pop(jid, None)
            self._cancelled_jobs.discard(jid)
            self._cancelling_jobs.discard(jid)

    def finish_job(
        self,
        job_id: str,
        *,
        status: str,
        result: Any = None,
        error: Optional[str] = None,
    ) -> None:
        self._cancelling_jobs.discard(job_id)
        job = self.jobs.get(job_id)
        if not job:
            return
        if job.status in ("succeeded", "failed", "cancelled"):
            return
        job.status = status
        job.result = result
        job.error = error
        job.finished_at = datetime.datetime.now().strftime("%H:%M:%S")
        if self.active_job_id == job_id:
            self.active_job_id = None
            self._active_task = None
        if status == "succeeded":
            self.log(f"=== 任务完成: {job.title} ===", level="success", job_id=job_id)
        elif status == "cancelled":
            self.log(f"=== 任务已取消: {job.title} ===", level="warn", job_id=job_id)
        else:
            self.log(
                f"=== 任务失败: {job.title} ({error or 'unknown error'}) ===",
                level="error",
                job_id=job_id,
            )
        self.emit_event("job", job.to_summary())
        self._prune_finished_jobs()

    def log(
        self,
        message: str,
        *,
        level: str = "info",
        job_id: Optional[str] = None,
    ) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        entry = {
            "type": "log",
            "ts": ts,
            "level": level,
            "job_id": job_id,
            "message": message,
        }
        self._global_logs.append(entry)
        if len(self._global_logs) > self._max_lines:
            self._global_logs = self._global_logs[-self._max_lines :]
        if job_id and job_id in self.jobs:
            self.jobs[job_id].log_count += 1
        self._broadcast(entry)

    def emit_event(self, event_type: str, payload: Any) -> None:
        self._broadcast({"type": event_type, "payload": payload})

    def _broadcast(self, item: dict[str, Any]) -> None:
        is_progress = item.get("type") == "progress"
        for q in list(self._subscribers):
            try:
                q.put_nowait(item)
            except asyncio.QueueFull:
                if is_progress:
                    continue
                try:
                    q.get_nowait()
                    q.put_nowait(item)
                except (asyncio.QueueEmpty, asyncio.QueueFull):
                    pass

    def recent_jobs(self, limit: int = 8) -> list[dict[str, Any]]:
        items = list(self.jobs.values())[-limit:]
        return [j.to_summary() for j in reversed(items)]

    def last_job_summary(self) -> Optional[dict[str, Any]]:
        if self.active_job_id and self.active_job_id in self.jobs:
            return self.jobs[self.active_job_id].to_summary()
        if not self.jobs:
            return None
        return list(self.jobs.values())[-1].to_summary()

    def emit_progress(
        self,
        job_id: Optional[str],
        *,
        percent: Optional[int] = None,
        detail: str = "",
    ) -> None:
        self.emit_event(
            "progress",
            {"job_id": job_id, "percent": percent, "detail": detail},
        )

    def recent_logs(self, limit: int = 300) -> list[dict[str, Any]]:
        return self._global_logs[-limit:]

    async def subscribe(self, heartbeat_sec: float = 20.0) -> AsyncIterator[Optional[dict[str, Any]]]:
        if self._closing:
            return
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=500)
        self._subscribers.add(q)
        try:
            while not self._closing:
                try:
                    item = await asyncio.wait_for(q.get(), timeout=heartbeat_sec)
                except asyncio.TimeoutError:
                    if self._closing:
                        break
                    yield None
                    continue
                if self._closing or (isinstance(item, dict) and item.get("type") == "_shutdown"):
                    break
                yield item
        finally:
            self._subscribers.discard(q)
