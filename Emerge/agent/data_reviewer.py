"""Always-on data reviewer running beside the main agent.

It is inert unless the driver is collecting (``.collection/collection.json``
exists). Each clip the driver uploads to the review queue is reviewed by the
``data_review`` subagent; kept clips are written in the training data format.
The main agent never sees any of this. When the agent run ends, the reviewer
asks the controller to close the open phase and drains the queue.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Callable

from loguru import logger

from Emerge.providers.base import LLMProvider
from Emerge.runtime.controller_control import (
    new_close_phase_request,
    read_json,
    result_file,
    write_request,
)
from Emerge.subagents.data_review import build_data_review_subagent, build_review_task
from Emerge.subagents.models import SubagentStatus
from robot.collection.queue import (
    claim_clip,
    clip_dataset_root,
    load_clip_arrays,
    pending_clips,
    quarantine_clip,
    read_clip_meta,
    read_manifest,
    recover_claimed,
    release_clip,
    remove_clip,
)

_FINAL_RESULT_STATUSES = {"succeeded", "failed", "expired"}


class DataReviewer:
    def __init__(
        self,
        *,
        workspace: Path,
        provider: LLMProvider,
        model: str,
        config: Any,
        emit: Callable[[str, dict], None] | None = None,
    ) -> None:
        self.workspace = Path(workspace)
        self.provider = provider
        self.model = model
        self.config = config
        self._emit = emit or (lambda kind, data: None)
        self._task: asyncio.Task | None = None
        self._inflight: set[asyncio.Task] = set()
        self._stopping = False
        self._recovered_roots: set[Path] = set()

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def active(self) -> bool:
        return read_manifest(self.workspace) is not None

    def start(self) -> bool:
        if self.is_running:
            return False
        self._stopping = False
        self._recovered_roots.clear()
        recovered = recover_claimed(self.workspace)
        if recovered:
            logger.info("Data reviewer re-queued {} interrupted clip(s)", recovered)
        self._task = asyncio.get_running_loop().create_task(self._run(), name="data-reviewer")
        logger.info("Data reviewer started")
        return True

    async def finish(self, *, discard_open_phase: bool = False) -> None:
        """Close the open phase, review everything queued, then stop.

        ``discard_open_phase`` is set when the run was cut short (timeout,
        cancel); the controller then drops the open phase instead of uploading it.
        """
        poll_task = self._task
        if poll_task is None or poll_task.done():
            return
        try:
            if self.active:
                await self._request_close_phase(discard=discard_open_phase)
                await self._drain()
        finally:
            self._stopping = True
            poll_task.cancel()
            await asyncio.gather(poll_task, return_exceptions=True)
            for task in list(self._inflight):
                task.cancel()
            await asyncio.gather(*self._inflight, return_exceptions=True)
            self._task = None
            logger.info("Data reviewer stopped")

    async def _run(self) -> None:
        from robot.collection.dataset import recover_publications

        while not self._stopping:
            try:
                manifest = read_manifest(self.workspace) or {}
                for value in manifest.get("rollouts", {}).values():
                    root = Path(value).resolve()
                    if root not in self._recovered_roots:
                        await asyncio.to_thread(recover_publications, root)
                        self._recovered_roots.add(root)
                self._dispatch_pending()
            except Exception:
                logger.exception("Data reviewer poll failed")
            await asyncio.sleep(self.config.poll_interval_seconds)

    def _dispatch_pending(self) -> None:
        if not self.active:
            return
        for clip_dir in pending_clips(self.workspace):
            if len(self._inflight) >= self.config.max_concurrency:
                return
            claimed = claim_clip(self.workspace, clip_dir)
            if claimed is None:
                continue
            task = asyncio.get_running_loop().create_task(self._review(claimed))
            self._inflight.add(task)
            task.add_done_callback(self._inflight.discard)

    async def _review(self, clip_dir: Path) -> None:
        """Review a trusted clip with a shared retry budget for review and storage."""
        from robot.collection.dataset import write_kept_clip, write_review_record

        try:
            meta = await asyncio.to_thread(read_clip_meta, clip_dir)
            root = clip_dataset_root(self.workspace, clip_dir, meta)
            attempts = max(0, int(meta.get("review_attempts", 0)))
        except (OSError, ValueError, TypeError, KeyError):
            logger.exception("Rejected collection metadata in {}", clip_dir.name)
            quarantine_clip(self.workspace, clip_dir)
            return
        try:
            arrays = await asyncio.to_thread(load_clip_arrays, clip_dir)
            task = build_review_task(
                meta, arrays,
                sample_frames=self.config.sample_frames,
                timeout=self.config.review_timeout_seconds,
            )
            agent = build_data_review_subagent(self.provider, model=self.model)
            result = await agent.run(task)
            if result.status != SubagentStatus.SUCCESS:
                raise RuntimeError(result.error or result.status.value)
            review = dict(result.output)
        except asyncio.CancelledError:
            release_clip(self.workspace, clip_dir)
            raise
        except Exception as exc:
            attempts += 1
            meta["review_attempts"] = attempts
            logger.warning("Data review failed for clip {} (attempt {}): {}",
                           meta["clip_id"], attempts, exc)
            if attempts < self.config.max_review_attempts:
                release_clip(self.workspace, clip_dir, attempts=attempts)
                return
            review = {"decision": "discard", "reason": f"review failed: {exc}"}
            arrays = None

        try:
            if review["decision"] == "keep" and arrays is not None:
                record = await asyncio.to_thread(
                    write_kept_clip, root, meta, arrays, review
                )
            else:
                record = await asyncio.to_thread(
                    write_review_record, root, meta, review
                )
        except Exception:
            attempts += 1
            meta["review_attempts"] = attempts
            logger.exception("Data reviewer could not store clip {} (attempt {})", meta["clip_id"], attempts)
            if attempts < self.config.max_review_attempts:
                release_clip(self.workspace, clip_dir, attempts=attempts)
                return
            try:
                await asyncio.to_thread(
                    write_review_record, root, meta,
                    {"decision": "discard", "reason": "storing the clip failed repeatedly"},
                )
            except Exception:
                logger.exception("Could not record discarded clip {}; quarantining locally", meta["clip_id"])
                quarantine_clip(self.workspace, clip_dir)
                return
            remove_clip(clip_dir)
            return
        remove_clip(clip_dir)
        logger.info("Data review | clip={} skill={} calls={} decision={} demo={} reason={}",
                    meta["clip_id"], meta["skill"], meta["vla_calls"],
                    review["decision"], record.get("demo"), review["reason"])
        self._emit("data_review.completed", {
            "clip_id": meta["clip_id"], "skill": meta["skill"],
            "instruction": meta["instruction"], "vla_calls": meta["vla_calls"],
            "decision": review["decision"], "reason": review["reason"],
            "demo": record.get("demo"),
        })

    async def _request_close_phase(self, *, discard: bool) -> None:
        request = new_close_phase_request(self.config.close_phase_timeout_seconds, discard=discard)
        write_request(self.workspace, request)
        deadline = time.monotonic() + self.config.close_phase_timeout_seconds + 1.0
        path = result_file(self.workspace, request["request_id"])
        while time.monotonic() < deadline:
            result = read_json(path)
            if result is not None and result.get("status") in _FINAL_RESULT_STATUSES:
                if result["status"] != "succeeded":
                    logger.warning("close_phase request ended as {}", result["status"])
                return
            await asyncio.sleep(0.2)
        logger.warning("Controller did not answer the close_phase request")

    async def _drain(self) -> None:
        deadline = time.monotonic() + self.config.drain_timeout_seconds
        while time.monotonic() < deadline:
            self._dispatch_pending()
            if not self._inflight and not pending_clips(self.workspace):
                return
            await asyncio.sleep(0.2)
        logger.warning("Data reviewer drain timed out; clips stay queued for the next run")
