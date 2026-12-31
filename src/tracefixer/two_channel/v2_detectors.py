"""Two-channel v2 detectors: early-layer orthogonal/centroid format shift + late-layer workflow novelty.

Fixes the two geometric findings from PR #33 (`HOLD_PARTIAL_TWO_CHANNEL`):
  1. Format shift (`C2_fmt`): instead of projecting INSIDE the 4-wrapper difference subspace
     (where unseen wrappers vanish orthogonally), measure either:
       - `orth_res_frac`: normalized residual orthogonal to the seen-wrapper activation subspace `U_seen`.
       - `orth_res_norm`: raw norm of the residual orthogonal to `U_seen` in RMS-unit space.
       - `full_nearest_centroid`: min L2 distance to the 4 seen-wrapper means in full 4096-D RMS-unit space.
       - `within_std_centroid`: min diagonal-standardized L2 distance to the 4 seen-wrapper means.
     Controls: `rand_orth_res_frac` (random rank-16 basis) and PR #33 `nuis_centroid`.
  2. Workflow novelty (`C2_wf`): anchored at late semantic layers `L28`/`L31` with a clean
     dedicated non-OOS formatting calibration family (`cal_w5_fmt_q95`) alongside `cal_4w_q95`
     and `lowo_4w_q95` — strictly zero OOS peeking.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tracefixer.sem_inv_02.observers import rms_unit_stats


class FormatShiftDetectorV2:
    """Format-shift detector operating in full RMS-unit space or orthogonal to seen-wrapper subspace."""

    def __init__(self, mode: str = "full_nearest_centroid", rank: int = 16, random_seed: int | None = None) -> None:
        valid = {
            "orth_res_frac",
            "orth_res_norm",
            "full_nearest_centroid",
            "within_std_centroid",
            "wrapper_span_orth_frac",
            "rand_orth_res_frac",
        }
        if mode not in valid:
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.rank = rank
        self.random_seed = random_seed
        self.mu_x_: np.ndarray | None = None
        self.rms_: float = 1.0
        self.basis_: np.ndarray | None = None
        self.centroids_: dict[str, np.ndarray] = {}
        self.within_std_: np.ndarray | None = None

    def _to_unit(self, x: np.ndarray) -> np.ndarray:
        assert self.mu_x_ is not None
        return ((np.asarray(x, dtype=np.float32) - self.mu_x_) / self.rms_).astype(np.float64)

    def fit(self, x_train: np.ndarray, meta_train: list[dict[str, Any]]) -> "FormatShiftDetectorV2":
        self.mu_x_, self.rms_ = rms_unit_stats(x_train)
        u_tr = self._to_unit(x_train)
        wrappers = [m["wrapper"] for m in meta_train]
        uniq_w = sorted(set(wrappers))

        self.centroids_ = {}
        centered_within = []
        for w in uniq_w:
            idx = [i for i, ww in enumerate(wrappers) if ww == w]
            mu_w = u_tr[idx].mean(axis=0)
            self.centroids_[w] = mu_w
            centered_within.append(u_tr[idx] - mu_w[None, :])
        cw_mat = np.concatenate(centered_within, axis=0)
        std_w = cw_mat.std(axis=0)
        med = float(np.median(std_w[std_w > 1e-8])) if np.any(std_w > 1e-8) else 1.0
        self.within_std_ = np.maximum(std_w, 0.25 * med)

        if self.mode in ("orth_res_frac", "orth_res_norm"):
            _, _, vt = np.linalg.svd(u_tr, full_matrices=False)
            k = min(self.rank, vt.shape[0])
            self.basis_ = vt[:k]
        elif self.mode == "wrapper_span_orth_frac":
            # Exact subspace spanned by the seen wrapper centroids + top within-wrapper PCs up to rank
            w_mat = np.stack([self.centroids_[w] for w in uniq_w], axis=0)
            _, _, vt_w = np.linalg.svd(w_mat, full_matrices=False)
            r_w = min(len(uniq_w), vt_w.shape[0], self.rank)
            b_w = vt_w[:r_w]
            if r_w < self.rank:
                cw_res = cw_mat - (cw_mat @ b_w.T) @ b_w
                _, _, vt_c = np.linalg.svd(cw_res, full_matrices=False)
                rem = min(self.rank - r_w, vt_c.shape[0])
                self.basis_ = np.concatenate([b_w, vt_c[:rem]], axis=0)
            else:
                self.basis_ = b_w
        elif self.mode == "rand_orth_res_frac":
            seed = 0 if self.random_seed is None else self.random_seed
            rng = np.random.default_rng(seed)
            q, _ = np.linalg.qr(rng.normal(size=(u_tr.shape[1], min(self.rank, u_tr.shape[1]))))
            self.basis_ = q.T.astype(np.float64)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        u = self._to_unit(x)
        if self.mode in ("orth_res_frac", "wrapper_span_orth_frac", "rand_orth_res_frac"):
            assert self.basis_ is not None
            proj = (u @ self.basis_.T) @ self.basis_
            perp = u - proj
            return np.linalg.norm(perp, axis=-1) / (np.linalg.norm(u, axis=-1) + 1e-8)
        if self.mode == "orth_res_norm":
            assert self.basis_ is not None
            proj = (u @ self.basis_.T) @ self.basis_
            perp = u - proj
            return np.linalg.norm(perp, axis=-1)
        if self.mode == "full_nearest_centroid":
            dists = np.stack([np.linalg.norm(u - c[None, :], axis=-1) for c in self.centroids_.values()], axis=1)
            return dists.min(axis=1)
        if self.mode == "within_std_centroid":
            assert self.within_std_ is not None
            us = u / self.within_std_[None, :]
            dists = np.stack(
                [np.linalg.norm(us - (c / self.within_std_)[None, :], axis=-1) for c in self.centroids_.values()],
                axis=1,
            )
            return dists.min(axis=1)
        raise AssertionError(self.mode)
