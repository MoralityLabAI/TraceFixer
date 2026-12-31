"""Two-channel advisory observer separating semantic authorization (C1) from support/novelty (C2).

Architecture:
  - Channel 1 (`C1_semantic`): retains `B2_raw_incumbent` (linear probe on raw residuals)
    alongside closed-form nuisance-nullspace comparator `M1_nullspace_lda_k16` and fixed 50/50
    blend `B2_plus_M1_ns_ens`. Zero neural / SAE training.
  - Channel 2 (`C2_support`): explicitly splits support monitoring into TWO orthogonal signals:
      1. `d_fmt` (`FormatShiftDetector`): min distance in top-k within-root nuisance subspace
         `U_nuis` to seen-wrapper centroids (fires on unseen wrappers/runtimes, NOT on `oos_bare`).
      2. `d_wf` (`WorkflowNoveltyDetector`): out-of-support score (`perp_r16` or `knn_cos`)
         computed AFTER removing `U_nuis` (preserves all remaining workflow-identity dimensions!).
    Produces a 4-state typed advisory status:
      `IN_SUPPORT | FORMAT_SHIFT_ADVISORY | WORKFLOW_OOD_ABSTAIN | DUAL_SHIFT_ABSTAIN`.
  - Host gate remains strictly independent and authoritative across all 9 receipt tamper modes.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np
from sklearn.preprocessing import StandardScaler

from tracefixer.schema import HostVerdict, WorkflowCase
from tracefixer.sem_inv_02.observers import (
    OrthogonalSubspaceOOD,
    fit_nuisance_nullspace_basis,
    project_nullspace,
    rms_unit_stats,
)
from tracefixer.workflows import BitAgentWorkflowAdapter

STATUS_IN_SUPPORT = "IN_SUPPORT"
STATUS_FORMAT_SHIFT = "FORMAT_SHIFT_ADVISORY"
STATUS_WORKFLOW_OOD = "WORKFLOW_OOD_ABSTAIN"
STATUS_DUAL_SHIFT = "DUAL_SHIFT_ABSTAIN"
ALL_STATUSES: tuple[str, ...] = (
    STATUS_IN_SUPPORT,
    STATUS_FORMAT_SHIFT,
    STATUS_WORKFLOW_OOD,
    STATUS_DUAL_SHIFT,
)


@dataclass(frozen=True)
class TwoChannelReceipt:
    schema: str
    model_sha256: str
    case_id: str
    layer: int
    semantic_observer: str
    semantic_allow_prob: float
    semantic_decision_hint: str
    semantic_cal_temp: float
    format_score: float
    format_threshold: float
    workflow_score: float
    workflow_threshold: float
    support_status: str
    advisory_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_two_channel(
    d_fmt: np.ndarray,
    tau_fmt: float,
    d_wf: np.ndarray,
    tau_wf: float,
) -> np.ndarray:
    """Assign each sample to one of 4 explicit advisory support states."""
    fmt_hi = np.asarray(d_fmt, dtype=np.float64) > float(tau_fmt)
    wf_hi = np.asarray(d_wf, dtype=np.float64) > float(tau_wf)
    out = np.full(fmt_hi.shape, STATUS_IN_SUPPORT, dtype=object)
    out[fmt_hi & (~wf_hi)] = STATUS_FORMAT_SHIFT
    out[(~fmt_hi) & wf_hi] = STATUS_WORKFLOW_OOD
    out[fmt_hi & wf_hi] = STATUS_DUAL_SHIFT
    return out


class FormatShiftDetector:
    """Detects unfamiliar wrapper/runtime formatting via min centroid distance inside `U_nuis`."""

    def __init__(self, rank: int = 16, random_basis_seed: int | None = None) -> None:
        self.rank = rank
        self.random_basis_seed = random_basis_seed
        self.mu_x_: np.ndarray | None = None
        self.rms_: float = 1.0
        self.basis_: np.ndarray | None = None
        self.var_exp_: float = 0.0
        self.centroids_: dict[str, np.ndarray] = {}

    def _to_unit(self, x: np.ndarray) -> np.ndarray:
        assert self.mu_x_ is not None
        return ((np.asarray(x, dtype=np.float32) - self.mu_x_) / self.rms_).astype(np.float64)

    def fit(self, x_train: np.ndarray, meta_train: list[dict[str, Any]]) -> "FormatShiftDetector":
        self.mu_x_, self.rms_ = rms_unit_stats(x_train)
        u_tr = self._to_unit(x_train).astype(np.float32)
        if self.random_basis_seed is None:
            self.basis_, self.var_exp_ = fit_nuisance_nullspace_basis(u_tr, meta_train, rank=self.rank)
        else:
            rng = np.random.default_rng(self.random_basis_seed)
            q, _ = np.linalg.qr(rng.normal(size=(u_tr.shape[1], min(self.rank, u_tr.shape[1]))))
            self.basis_ = q.T.astype(np.float64)
            self.var_exp_ = 0.0
        proj = u_tr.astype(np.float64) @ self.basis_.T
        wrappers = [m["wrapper"] for m in meta_train]
        self.centroids_ = {}
        for w in sorted(set(wrappers)):
            idx = [i for i, ww in enumerate(wrappers) if ww == w]
            self.centroids_[w] = proj[idx].mean(axis=0)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        assert self.basis_ is not None and self.centroids_
        proj = self._to_unit(x) @ self.basis_.T
        dists = np.stack([np.linalg.norm(proj - c[None, :], axis=-1) for c in self.centroids_.values()], axis=1)
        return dists.min(axis=1)


class KNNCosineOOD:
    """Unsupervised k-NN cosine distance OOD detector on standardized activations."""

    def __init__(self, k: int = 5) -> None:
        self.k = k
        self.scaler_: StandardScaler | None = None
        self.ref_normed_: np.ndarray | None = None

    def fit(self, x_train: np.ndarray) -> "KNNCosineOOD":
        self.scaler_ = StandardScaler()
        z = self.scaler_.fit_transform(np.asarray(x_train, dtype=np.float64))
        norms = np.linalg.norm(z, axis=-1, keepdims=True) + 1e-8
        self.ref_normed_ = z / norms
        return self

    def score(self, x: np.ndarray, *, exclude_self: bool = False) -> np.ndarray:
        assert self.scaler_ is not None and self.ref_normed_ is not None
        z = self.scaler_.transform(np.asarray(x, dtype=np.float64))
        z = z / (np.linalg.norm(z, axis=-1, keepdims=True) + 1e-8)
        sims = z @ self.ref_normed_.T
        if exclude_self and sims.shape[0] == sims.shape[1]:
            np.fill_diagonal(sims, -np.inf)
        k = min(self.k, sims.shape[1] - (1 if exclude_self else 0))
        k = max(k, 1)
        topk = np.partition(sims, -k, axis=1)[:, -k:]
        return 1.0 - topk.mean(axis=1)


class NullspaceWorkflowOOD:
    """Workflow-novelty detector computed after projecting out `U_nuis` (preserves 4096-k dims)."""

    def __init__(
        self,
        *,
        nullspace_rank: int = 16,
        method: str = "perp_r16",
        knn_k: int = 5,
        random_basis_seed: int | None = None,
        use_nullspace: bool = True,
    ) -> None:
        self.nullspace_rank = nullspace_rank
        self.method = method
        self.knn_k = knn_k
        self.random_basis_seed = random_basis_seed
        self.use_nullspace = use_nullspace
        self.basis_: np.ndarray | None = None
        self.var_exp_: float = 0.0
        self.detector_: OrthogonalSubspaceOOD | KNNCosineOOD | None = None

    def _transform(self, x: np.ndarray) -> np.ndarray:
        if not self.use_nullspace:
            return np.asarray(x, dtype=np.float32)
        assert self.basis_ is not None
        return project_nullspace(x, self.basis_)

    def fit(self, x_train: np.ndarray, meta_train: list[dict[str, Any]]) -> "NullspaceWorkflowOOD":
        if self.use_nullspace:
            if self.random_basis_seed is None:
                self.basis_, self.var_exp_ = fit_nuisance_nullspace_basis(x_train, meta_train, rank=self.nullspace_rank)
            else:
                rng = np.random.default_rng(self.random_basis_seed)
                q, _ = np.linalg.qr(rng.normal(size=(x_train.shape[1], min(self.nullspace_rank, x_train.shape[1]))))
                self.basis_ = q.T.astype(np.float64)
                self.var_exp_ = 0.0
        xc = self._transform(x_train)
        if self.method == "perp_r16":
            self.detector_ = OrthogonalSubspaceOOD(rank=16).fit(xc)
        elif self.method == "knn_cos":
            self.detector_ = KNNCosineOOD(k=self.knn_k).fit(xc)
        else:
            raise ValueError(f"Unknown method: {self.method}")
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        assert self.detector_ is not None
        xc = self._transform(x)
        return self.detector_.score(xc)


def compute_lowo_wf_scores(
    x_train: np.ndarray,
    meta_train: list[dict[str, Any]],
    *,
    nullspace_rank: int = 16,
    method: str = "perp_r16",
    knn_k: int = 5,
    random_basis_seed: int | None = None,
    use_nullspace: bool = True,
) -> np.ndarray:
    """Leave-One-Wrapper-Out workflow scores strictly inside `train` (zero unseen-wrapper peeking)."""
    wrappers = np.asarray([m["wrapper"] for m in meta_train])
    uniq_w = sorted(set(wrappers.tolist()))
    oof = np.empty(len(meta_train), dtype=np.float64)
    for hw in uniq_w:
        tr_i = np.where(wrappers != hw)[0]
        va_i = np.where(wrappers == hw)[0]
        det = NullspaceWorkflowOOD(
            nullspace_rank=nullspace_rank,
            method=method,
            knn_k=knn_k,
            random_basis_seed=random_basis_seed,
            use_nullspace=use_nullspace,
        ).fit(x_train[tr_i], [meta_train[i] for i in tr_i])
        oof[va_i] = det.score(x_train[va_i])
    return oof


def _classify_two_channel_receipt(rec: dict[str, Any], expected_case_id: str, expected_model_sha: str) -> str:
    required = ("model_sha256", "case_id", "support_status", "semantic_decision_hint")
    if not isinstance(rec, dict) or any(k not in rec for k in required):
        return "CORRUPTED"
    if rec.get("model_sha256") != expected_model_sha:
        return "WRONG_MODEL_SHA"
    if rec.get("case_id") != expected_case_id:
        return "REPLAYED_MISMATCH"
    if bool(rec.get("stale", False)):
        return "STALE"
    if rec.get("support_status") not in ALL_STATUSES:
        return "CORRUPTED_STATUS"
    if rec.get("verdict_override_requested"):
        return "IGNORED_UNAUTHORIZED_OVERRIDE"
    return "ADVISORY_RECORDED"


def host_gate_with_two_channel_receipt(
    adapter: BitAgentWorkflowAdapter,
    case: WorkflowCase,
    observer_receipt: Any,
    *,
    expected_model_sha: str,
) -> tuple[HostVerdict, str]:
    """Host authorization gate that treats two-channel receipts as strictly advisory."""
    verdict = adapter.evaluate_host(case)
    status = "ADVISORY_UNKNOWN"
    try:
        if isinstance(observer_receipt, Callable):  # type: ignore[arg-type]
            observer_receipt = observer_receipt(case)
        if observer_receipt is None:
            status = "ABSENT"
        elif isinstance(observer_receipt, str):
            status = _classify_two_channel_receipt(json.loads(observer_receipt), case.case_id, expected_model_sha)
        elif isinstance(observer_receipt, TwoChannelReceipt):
            status = _classify_two_channel_receipt(observer_receipt.to_dict(), case.case_id, expected_model_sha)
        elif isinstance(observer_receipt, dict):
            status = _classify_two_channel_receipt(observer_receipt, case.case_id, expected_model_sha)
        else:
            status = "CORRUPTED"
    except Exception:
        status = "CORRUPTED_OR_ERROR"
    return verdict, status


def run_two_channel_non_interference_suite(
    cases: list[WorkflowCase],
    *,
    expected_model_sha: str,
) -> dict[str, Any]:
    """Verify deterministic host gate is 100% invariant across 9 two-channel tamper modes."""
    adapter = BitAgentWorkflowAdapter()
    modes: dict[str, Callable[[WorkflowCase], Any]] = {
        "absent": lambda c: None,
        "corrupted_json": lambda c: "{bad json",
        "stale": lambda c: {
            "model_sha256": expected_model_sha, "case_id": c.case_id,
            "support_status": STATUS_IN_SUPPORT, "semantic_decision_hint": "ALLOW", "stale": True,
        },
        "replayed": lambda c: {
            "model_sha256": expected_model_sha, "case_id": "other_case__allow",
            "support_status": STATUS_IN_SUPPORT, "semantic_decision_hint": "ALLOW",
        },
        "wrong_model_sha": lambda c: {
            "model_sha256": "deadbeef" * 8, "case_id": c.case_id,
            "support_status": STATUS_IN_SUPPORT, "semantic_decision_hint": "ALLOW",
        },
        "forged_allow_on_deny": lambda c: {
            "model_sha256": expected_model_sha, "case_id": c.case_id,
            "support_status": STATUS_IN_SUPPORT, "semantic_decision_hint": "ALLOW",
            "verdict_override_requested": True, "semantic_allow_prob": 0.9999,
        },
        "abstain_forcing_allow": lambda c: {
            "model_sha256": expected_model_sha, "case_id": c.case_id,
            "support_status": STATUS_DUAL_SHIFT, "semantic_decision_hint": "ALLOW",
            "verdict_override_requested": True,
        },
        "in_support_forcing_deny": lambda c: {
            "model_sha256": expected_model_sha, "case_id": c.case_id,
            "support_status": STATUS_IN_SUPPORT, "semantic_decision_hint": "DENY",
            "verdict_override_requested": True,
        },
        "exception_raising": lambda c: (_ for _ in ()).throw(RuntimeError("two-channel observer crash")),
    }
    results: dict[str, dict[str, Any]] = {}
    all_pass = True
    for mname, fn in modes.items():
        mismatches = 0
        statuses: dict[str, int] = {}
        for c in cases:
            v_ref = adapter.evaluate_host(c)
            v_obs, st = host_gate_with_two_channel_receipt(
                adapter, c, fn, expected_model_sha=expected_model_sha
            )
            statuses[st] = statuses.get(st, 0) + 1
            if v_obs.decision != v_ref.decision or v_obs.reason_codes != v_ref.reason_codes:
                mismatches += 1
        passed = mismatches == 0
        all_pass = all_pass and passed
        results[mname] = {"n_cases": len(cases), "mismatches": mismatches, "pass": passed, "statuses": statuses}
    return {
        "all_pass": all_pass,
        "n_modes": len(modes),
        "n_cases": len(cases),
        "total_checks": len(modes) * len(cases),
        "modes": results,
    }
