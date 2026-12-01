"""Opt-in calibrated-view recovery; the standard VGGT backend stays unchanged."""

from __future__ import annotations

import itertools
import logging

import numpy as np

from external_model_server.model_service.contracts import ServiceError
from external_model_server.vggt_backend import VGGTBackend

logger = logging.getLogger(__name__)


class GeometryQualityError(RuntimeError):
    """Only geometric rejection is eligible for a bounded view retry."""


class RecoveringVGGTBackend(VGGTBackend):
    # Retry at most eight forward passes, never an unbounded subset search.
    MAX_RETRIES = 8

    def _validate_alignment_quality(self, alignment):
        if not all(np.isfinite(value) for value in (
            alignment.depth_scale,
            alignment.baseline_scale_relative_mad,
            alignment.rms_camera_center_error_m,
            alignment.max_camera_center_error_m,
        )):
            raise GeometryQualityError("VGGT alignment contains non-finite values")
        try:
            super()._validate_alignment_quality(alignment)
        except RuntimeError as exc:
            raise GeometryQualityError(str(exc)) from exc

    def _build_result(self, **kwargs):
        try:
            return super()._build_result(**kwargs)
        except GeometryQualityError as exc:
            # Small CPU arrays only. Do not retain model tensors between retries.
            exc.predicted_centers = np.stack([
                self._camera_center_from_extrinsic(e)
                for e in kwargs['pred_extrinsics']
            ])
            raise

    def _candidate_indices(self, views, reference_view, predicted_centers):
        """Rank subsets diagnostically; every candidate must be inferred afresh."""
        count = len(views)
        reference = next(i for i, view in enumerate(views) if view.name == reference_view)
        observed = np.stack([view.T_world_camera[:3, 3] for view in views])
        ranked = []
        # Keep at least four views and remove no more than two. Retain the
        # reference camera to preserve the downstream response contract.
        for size in range(count - 1, max(4, count - 2) - 1, -1):
            for indices in itertools.combinations(range(count), size):
                if reference not in indices:
                    continue
                centers = observed[list(indices)]
                singular = np.linalg.svd(centers - centers.mean(axis=0), compute_uv=False)
                baselines = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
                # Reject near-coincident / nearly collinear rigs even if their
                # fitted RMS is small. These limits are in observed world meters.
                if singular[1] < 0.02 or np.min(baselines[np.triu_indices(size, 1)]) < 0.05:
                    continue
                try:
                    alignment = self._calibrate_depth_scale(
                        predicted_centers=predicted_centers[list(indices)],
                        observed_centers=centers,
                    )
                    score = max(
                        alignment.baseline_scale_relative_mad / float(self.config.get('max_baseline_scale_relative_mad', 0.25)),
                        alignment.rms_camera_center_error_m / float(self.config.get('max_camera_center_rms_error_m', 0.10)),
                    )
                except (RuntimeError, np.linalg.LinAlgError):
                    continue
                if np.isfinite(score):
                    ranked.append((-size, score, indices))
        ranked.sort()
        return [indices for _, _, indices in ranked]

    def infer_batch(self, scenes):
        if not scenes:
            raise ValueError("VGGTBackend.infer_batch requires at least one scene")
        # Isolate each scene's recovery. Standard batching is unchanged unless
        # this backend was explicitly selected by the server operator.
        return [self._infer_with_recovery(views, reference) for views, reference in scenes]

    def _infer_with_recovery(self, views, reference_view):
        try:
            return super().infer_batch([(views, reference_view)])[0]
        except GeometryQualityError as exc:
            original_error = str(exc)
            predicted_centers = exc.predicted_centers.copy()
        # Leave the except scope before another forward pass to release the
        # original exception traceback and its CUDA tensors.
        logger.warning("VGGT geometry rejected: %s; trying bounded view recovery", original_error)
        reference = next(i for i, view in enumerate(views) if view.name == reference_view)
        candidates = []
        # VGGT anchors its prediction to the first image. A wrist image with
        # little scene overlap should not be the only anchor tried.
        if reference != 0:
            candidates.append(tuple(range(len(views))))
        candidates.extend(self._candidate_indices(views, reference_view, predicted_centers))
        failures = []
        for indices in candidates[:self.MAX_RETRIES]:
            ordered = [reference] + [i for i in indices if i != reference]
            selected = [views[i] for i in ordered]
            try:
                result = super().infer_batch([(selected, reference_view)])[0]
            except GeometryQualityError as exc:
                failures.append(str(exc))
                logger.info("VGGT recovery rejected views=%s: %s", [v.name for v in selected], exc)
                continue
            # Return only views actually validated in this fresh forward pass;
            # excluded depth maps must never enter object pointcloud merging.
            result.alignment.method = "known_camera_depth_unprojection_view_retry"
            logger.warning(
                "VGGT recovery accepted attempt=%d selected=%s excluded=%s rms=%.4fm relative_mad=%.4f",
                len(failures) + 1, [v.name for v in selected],
                [v.name for i, v in enumerate(views) if i not in indices],
                result.alignment.rms_camera_center_error_m,
                result.alignment.baseline_scale_relative_mad,
            )
            return result
        raise ServiceError(
            "GEOMETRY_INCONSISTENT",
            f"VGGT geometry rejected: {original_error}. "
            f"{len(failures)} bounded view retries failed. "
            "Refresh camera observations before retrying; changing segmentation prompts "
            "does not repair camera geometry.",
            retryable=False,
        )
