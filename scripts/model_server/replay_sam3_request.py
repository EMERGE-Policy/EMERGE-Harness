#!/usr/bin/env python3
"""Replay saved RGB through an isolated SAM3 instance; never move the robot."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from Emerge.subagents.object_location.tools.observation import ObservationStore
from external_model_server.sam3_server import SAM3InferenceService


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--prompt", action="append", required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--requests-per-batch", type=int, default=1)
    p.add_argument("--microbatch-views", type=int, default=2)
    p.add_argument("--microbatch-prompts", type=int, default=2)
    args = p.parse_args()
    if min(args.repeats, args.requests_per_batch, args.microbatch_views, args.microbatch_prompts) < 1:
        p.error("batch limits and repeats must be positive")
    obs = ObservationStore(args.workspace).load()
    request = {"views": [{"name": v.name, "rgb": v.rgb} for v in obs.views],
               "targets": [{"object_key": f"target_{i}", "prompt": prompt}
                           for i, prompt in enumerate(args.prompt)], "max_instances": 4}
    service = SAM3InferenceService({"model_path": args.model_path,
                                   "microbatch_views": args.microbatch_views,
                                   "microbatch_prompts": args.microbatch_prompts})
    try:
        service.load()
        for repeat in range(args.repeats):
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            results = service.infer_batch([request] * args.requests_per_batch)
            torch.cuda.synchronize()
            assert len(results) == args.requests_per_batch
            assert all([v["view_name"] for v in r["views"]] == [v.name for v in obs.views] for r in results)
            expected = {t["object_key"] for t in request["targets"]}
            assert all({t["object_key"] for t in v["targets"]} == expected for r in results for v in r["views"])
            print(json.dumps({"repeat": repeat + 1, "requests": len(results),
                              "views": len(obs.views), "prompts": len(args.prompt),
                              "seconds": round(time.monotonic() - started, 3),
                              "allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 1),
                              "reserved_mib": round(torch.cuda.memory_reserved() / 2**20, 1),
                              "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)}), flush=True)
            del results
    finally:
        service.close()


if __name__ == "__main__":
    main()
