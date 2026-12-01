#!/usr/bin/env python3
"""Replay saved RGB/calibration without robot actions or calls to running servers."""

import argparse
import json
import logging
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Emerge.subagents.object_location.tools.observation import ObservationStore
from external_model_server.localization_types import VGGTViewInput
from external_model_server.vggt_backend import VGGTBackend
from external_model_server.vggt_recovery_backend import RecoveringVGGTBackend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, action='append', required=True)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    backend = RecoveringVGGTBackend({'model_path': args.model_path})
    report = []
    for workspace in args.workspace:
        observation = ObservationStore(workspace).load()
        views = [VGGTViewInput(v.name, v.rgb, v.intrinsics, v.T_world_camera) for v in observation.views]
        backend._validate_views(views, reference_view=observation.reference_view)
        entry = {'workspace': str(workspace.resolve()), 'reference_view': observation.reference_view,
                 'views': [{'name': v.name, 'shape': list(v.rgb.shape),
                            'intrinsics': v.intrinsics.tolist(),
                            'camera_center': v.T_world_camera[:3, 3].tolist()} for v in views]}
        original_depth = None
        try:
            result = VGGTBackend.infer_batch(backend, [(views, observation.reference_view)])[0]
            entry['original'] = {'ok': True, 'alignment': result.alignment.to_dict()}
            original_depth = {v.name: v.depth_m.copy() for v in result.views}
            del result
        except RuntimeError as exc:
            entry['original'] = {'ok': False, 'error': str(exc)}
        try:
            result = backend.infer(views, reference_view=observation.reference_view)
            entry['recovery'] = {'ok': True, 'alignment': result.alignment.to_dict(),
                                 'selected_views': [v.name for v in result.views],
                                 'finite_depth_fraction': {v.name: float(np.isfinite(v.depth_m).mean()) for v in result.views}}
            if original_depth is not None:
                entry['recovery']['max_depth_difference_m'] = max(
                    float(np.max(np.abs(v.depth_m - original_depth[v.name])))
                    for v in result.views
                )
            del result
        except RuntimeError as exc:
            entry['recovery'] = {'ok': False, 'error': str(exc)}
        report.append(entry)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(entry), flush=True)
    backend.close()


if __name__ == '__main__':
    main()
