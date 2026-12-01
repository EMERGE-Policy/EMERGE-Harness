"""Bounded SAM3 microbatch execution; successful CPU results are never rerun."""
from collections import deque
import gc
import logging

import torch

from external_model_server.model_service.contracts import ServiceError

logger = logging.getLogger(__name__)


def _attempt(infer, inputs):
    # Exit the exception handler/function before cleanup or another forward pass:
    # an OOM traceback otherwise retains the failed call's GPU tensor locals.
    try:
        return infer(inputs), None
    except torch.cuda.OutOfMemoryError as exc:
        return None, str(exc)


def _release_failed_allocations():
    gc.collect()
    torch.cuda.empty_cache()


def run_microbatches(inputs, infer, *, max_views=2, max_prompts=2, oom_retries=8,
                     cleanup=_release_failed_allocations):
    """Inputs: (object_keys, prompts, PIL image, max_instances); outputs on CPU.

    Limits apply to *internal* model calls, independently of request batching.
    Split failed view groups, then prompt groups. A singleton gets one cleanup
    retry. The entire request has a finite OOM budget, including all splits.
    """
    if max_views < 1 or max_prompts < 1 or oom_retries < 0:
        raise ValueError("SAM3 microbatch limits must be positive; retries nonnegative")
    jobs = []
    results = [[] for _ in inputs]
    for view_index, (keys, prompts, image, instances) in enumerate(inputs):
        if not keys or len(keys) != len(prompts):
            raise ValueError("SAM3 requires matching nonempty keys and prompts")
        for offset in range(0, len(keys), max_prompts):
            jobs.append((view_index, (keys[offset:offset + max_prompts],
                                     prompts[offset:offset + max_prompts], image, instances)))
    pending = deque((jobs[i:i + max_views], False) for i in range(0, len(jobs), max_views))
    failures = 0
    while pending:
        batch, singleton_retried = pending.popleft()
        outputs, error = _attempt(infer, [entry for _, entry in batch])
        if error is None:
            if len(outputs) != len(batch):
                raise RuntimeError("SAM3 microbatch result count mismatch")
            for (index, _), masks in zip(batch, outputs, strict=True):
                results[index].extend(masks)
            del outputs
            continue
        cleanup()
        failures += 1
        logger.warning("SAM3 CUDA OOM: inputs=%d prompts=%d recovery=%d/%d; %s",
                       len(batch), sum(len(entry[1]) for _, entry in batch),
                       failures, oom_retries, error)
        if failures > oom_retries or singleton_retried:
            raise ServiceError(
                "RESOURCE_EXHAUSTED",
                "SAM3 CUDA OOM: bounded microbatch recovery exhausted; "
                "restore GPU capacity before resubmitting. " + error,
                retryable=False,
            )
        if len(batch) > 1:
            mid = len(batch) // 2
            pending.appendleft((batch[mid:], False))
            pending.appendleft((batch[:mid], False))
        else:
            index, (keys, prompts, image, instances) = batch[0]
            if len(keys) > 1:
                mid = len(keys) // 2
                pending.appendleft(([(index, (keys[mid:], prompts[mid:], image, instances))], False))
                pending.appendleft(([(index, (keys[:mid], prompts[:mid], image, instances))], False))
            else:
                pending.appendleft((batch, True))
    return results
