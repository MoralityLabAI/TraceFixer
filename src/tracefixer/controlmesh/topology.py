"""RSITopology-compatible gauge-invariant holonomy, patch sectioning, and signed-control risk gate.

Implements exact mathematical parity with ``C:\\projects\\RSITopology``:
  - Procrustes polar transport ``T = U V^T`` & squared-singular-value chordal lineage
  - Closed-loop holonomy ``H in O(r)``, discrete orientation flag ``det(H) < 0``,
    average identity loss ``1 - tr(H) / r``, and canonical rotation angles
  - Three-level identity attestation (``engineering_evidence`` -> ``lineage_certified``
    -> ``holonomy_clean``) via ``AnchorRegistry``
  - Holonomy-bounded local patch sectioning (``section_edits``) over 2D context x stage
    grids and audit-priority ranking (``rank_audit_placements``)
  - Conservative signed-control risk bound (``predict_control_gate``)
  - Gödel Globe JSON visualization payload export for the ControlMesh Goose MCP App
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from tracefixer.schema import canonical_sha256

ENGINEERING_EVIDENCE = "engineering_evidence"
LINEAGE_CERTIFIED = "lineage_certified"
HOLONOMY_CLEAN = "holonomy_clean"
LEVEL_ORDER = {
    ENGINEERING_EVIDENCE: 0,
    LINEAGE_CERTIFIED: 1,
    HOLONOMY_CLEAN: 2,
}
SIGNED_USES = frozenset({"signed_intervention", "signed_reward", "disparate_weight_edit", "ldt_causal_supervision"})
ENERGY_USES = frozenset({"energy_reward", "bundle_energy_reward"})


def array_sha256(arr: np.ndarray) -> str:
    """Dtype- and shape-stable SHA-256 hash of a numeric array."""
    a = np.ascontiguousarray(np.asarray(arr, dtype="<f8"))
    # Round to 1e-10 tolerance in canonical payload to avoid platform -0.0 noise
    a = np.where(np.abs(a) < 1e-15, 0.0, a)
    return canonical_sha256({"dtype": "<f8", "shape": list(a.shape), "bytes_hex": a.tobytes(order="C").hex()})


def orthonormal_basis_from_matrix(mat: np.ndarray, rank: int) -> np.ndarray:
    """Compute a deterministic tall orthonormal frame ``U in R^{D x rank}`` via SVD.

    Deterministic sign convention: largest-magnitude entry in each column is positive.
    ``mat`` has shape ``[N, D]`` (rows = samples/vectors in ambient space ``R^D``).
    """
    x = np.asarray(mat, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("mat must be a non-empty 2D array")
    n, d = x.shape
    r = min(int(rank), d)
    if r <= 0:
        raise ValueError("rank must be positive")
    # Center only if multiple samples exist and variance is non-trivial
    xc = x - x.mean(axis=0, keepdims=True) if n > r else x.copy()
    if float(np.linalg.norm(xc)) < 1e-10:
        xc = x.copy()
    # Economy SVD on xc [N, D]: right singular vectors Vt[:r] are orthonormal rows in R^D
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    basis_cols: list[np.ndarray] = []
    for k in range(min(r, vt.shape[0])):
        if k < len(s) and s[k] > 1e-12:
            v = vt[k].copy()
            max_idx = int(np.argmax(np.abs(v)))
            if v[max_idx] < 0.0:
                v = -v
            basis_cols.append(v)
    # Deterministic Gram-Schmidt completion if sample count < rank
    if len(basis_cols) < r:
        for e_idx in range(d):
            if len(basis_cols) >= r:
                break
            e = np.zeros(d, dtype=np.float64)
            e[e_idx] = 1.0
            for u in basis_cols:
                e = e - float(np.dot(e, u)) * u
            norm = float(np.linalg.norm(e))
            if norm > 1e-6:
                basis_cols.append(e / norm)
    u = np.stack(basis_cols[:r], axis=1)
    # Final QR re-orthogonalization to guarantee machine precision
    q, r_mat = np.linalg.qr(u)
    signs = np.sign(np.diag(r_mat))
    signs[signs == 0.0] = 1.0
    q = q * signs[None, :]
    return q.astype(np.float64)


def _validated_frame(frame: np.ndarray) -> np.ndarray:
    value = np.asarray(frame, dtype=np.float64)
    if value.ndim != 2 or value.shape[0] < value.shape[1] or value.shape[1] == 0:
        raise ValueError("frame must be a non-empty tall matrix [D, r]")
    if not np.all(np.isfinite(value)):
        raise ValueError("frame contains non-finite values")
    gram = value.T @ value
    if not np.allclose(gram, np.eye(value.shape[1]), atol=1e-6):
        raise ValueError("frame columns must be orthonormal")
    return value


def procrustes_transport(source_basis: np.ndarray, target_basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return closest orthogonal coordinate transport ``T`` and principal singular values."""
    source = _validated_frame(source_basis)
    target = _validated_frame(target_basis)
    if source.shape != target.shape:
        raise ValueError("source and target frames must share ambient dimension and rank")
    overlap = target.T @ source
    left, singular_values, right_t = np.linalg.svd(overlap)
    transport = left @ right_t
    return transport, np.clip(singular_values, 0.0, 1.0)


def holonomy_score(matrix: np.ndarray) -> float:
    """Average signed-monitor identity loss ``1 - trace(H) / rank``."""
    value = np.asarray(matrix, dtype=np.float64)
    if value.ndim != 2 or value.shape[0] != value.shape[1] or value.shape[0] == 0:
        raise ValueError("holonomy matrix must be non-empty square")
    return float(max(0.0, min(2.0, 1.0 - float(np.trace(value)) / float(value.shape[0]))))


def canonical_rotation_angles_degrees(matrix: np.ndarray) -> list[float]:
    """Return canonical rotation angles in ``[0, 180]`` degrees for orthogonal ``H``."""
    eigvals = np.linalg.eigvals(np.asarray(matrix, dtype=np.float64))
    angles: list[float] = []
    for ev in eigvals:
        ang = float(np.degrees(np.abs(np.angle(ev))))
        if ang <= 180.0 + 1e-6:
            angles.append(min(180.0, max(0.0, ang)))
    return sorted(angles, reverse=True)


@dataclass(frozen=True)
class LoopHolonomy:
    matrix: np.ndarray
    edge_squared_singular_values: tuple[np.ndarray, ...]

    @property
    def mean_edge_chordal_lineage(self) -> float:
        vals = np.concatenate(self.edge_squared_singular_values)
        return float(np.mean(vals))

    @property
    def minimum_edge_worst_direction_retention(self) -> float:
        vals = np.concatenate(self.edge_squared_singular_values)
        return float(np.min(vals))

    @property
    def determinant(self) -> float:
        return float(np.linalg.det(self.matrix))

    @property
    def det_h_flag(self) -> bool:
        return self.determinant < 0.0

    @property
    def identity_loss(self) -> float:
        return holonomy_score(self.matrix)

    @property
    def maximum_canonical_angle_degrees(self) -> float | None:
        if self.det_h_flag:
            return None
        angles = canonical_rotation_angles_degrees(self.matrix)
        return float(max(angles, default=0.0))


def loop_holonomy(frames: Iterable[np.ndarray]) -> LoopHolonomy:
    """Compose Procrustes transports around a closed loop of >= 3 frames."""
    vals = tuple(_validated_frame(f) for f in frames)
    if len(vals) < 3:
        raise ValueError("loop requires at least 3 vertices")
    shape = vals[0].shape
    if any(f.shape != shape for f in vals[1:]):
        raise ValueError("all loop frames must share shape")
    product = np.eye(shape[1], dtype=np.float64)
    edge_s2: list[np.ndarray] = []
    targets = vals[1:] + vals[:1]
    for src, dst in zip(vals, targets):
        t_mat, svals = procrustes_transport(src, dst)
        product = t_mat @ product
        edge_s2.append(svals**2)
    return LoopHolonomy(matrix=product, edge_squared_singular_values=tuple(edge_s2))


@dataclass(frozen=True)
class AttestationPolicy:
    policy_id: str = "controlmesh_identity_attestation_v1"
    minimum_mean_edge_chordal_lineage: float = 0.72
    minimum_edge_worst_direction_retention: float = 0.45
    require_orientation_preserving: bool = True


@dataclass(frozen=True)
class HolonomyBudget:
    maximum_canonical_angle_degrees: float = 35.0
    maximum_identity_loss: float = 0.25


@dataclass(frozen=True)
class GridEdgeReceipt:
    edge_id: str
    source_node: str
    target_node: str
    transport_matrix: tuple[tuple[float, ...], ...]
    mean_edge_chordal_lineage: float
    minimum_edge_worst_direction_retention: float
    source_basis_sha256: str = ""
    target_basis_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source_node": self.source_node,
            "target_node": self.target_node,
            "mean_edge_chordal_lineage": round(self.mean_edge_chordal_lineage, 6),
            "minimum_edge_worst_direction_retention": round(self.minimum_edge_worst_direction_retention, 6),
            "source_basis_sha256": self.source_basis_sha256,
            "target_basis_sha256": self.target_basis_sha256,
        }


@dataclass(frozen=True)
class PlaquetteReceipt:
    plaquette_id: str
    row: int
    column: int
    row_label: str
    column_label: str
    node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    measured: bool
    identity_loss: float | None
    identity_loss_lower_bound: float
    identity_loss_upper_bound: float
    maximum_canonical_angle_degrees: float | None
    determinant: float
    det_h_flag: bool
    determinant_reversal_probability: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SectioningInput:
    grid_id: str
    rank: int
    edges: tuple[GridEdgeReceipt, ...]
    plaquettes: tuple[PlaquetteReceipt, ...]
    row_labels: tuple[str, ...]
    column_labels: tuple[str, ...]


@dataclass(frozen=True)
class EdgeRiskReceipt:
    edge_id: str
    minimum_edge_worst_direction_retention: float
    retention_uncertainty: float = 0.02


@dataclass(frozen=True)
class LoopRiskReceipt:
    maximum_canonical_angle_degrees: float | None
    angle_uncertainty_degrees: float
    det_h_flag: bool
    measured: bool = True


@dataclass(frozen=True)
class ControlRiskMeasurement:
    measurement_id: str
    edges: tuple[EdgeRiskReceipt, ...]
    loop: LoopRiskReceipt


def control_risk_vector(measurement: ControlRiskMeasurement) -> dict[str, Any]:
    """Exact RSITopology conservative operator-error vector for signed coordinates."""
    if not measurement.edges:
        raise ValueError("at least one edge receipt is required")
    point_lineage = 0.0
    conservative_lineage = 0.0
    for edge in measurement.edges:
        val = float(np.clip(edge.minimum_edge_worst_direction_retention, 0.0, 1.0))
        unc = max(0.0, float(edge.retention_uncertainty))
        point_lineage += 1.0 - math.sqrt(val)
        conservative_lineage += 1.0 - math.sqrt(max(0.0, val - unc))

    loop = measurement.loop
    audit_gap = not loop.measured
    if loop.det_h_flag:
        point_holonomy = conservative_holonomy = 2.0
    else:
        angle = float(loop.maximum_canonical_angle_degrees or 0.0)
        angle = min(180.0, max(0.0, angle))
        point_holonomy = 2.0 * math.sin(math.radians(angle) / 2.0)
        upper_angle = min(180.0, angle + max(0.0, float(loop.angle_uncertainty_degrees)))
        conservative_holonomy = 2.0 * math.sin(math.radians(upper_angle) / 2.0)

    point = min(2.0, point_lineage + point_holonomy)
    conservative = 2.0 if audit_gap else min(2.0, conservative_lineage + conservative_holonomy)
    return {
        "measurement_id": measurement.measurement_id,
        "lineage_contraction_point": round(point_lineage, 6),
        "lineage_contraction_bound": round(conservative_lineage, 6),
        "holonomy_displacement_point": round(point_holonomy, 6),
        "holonomy_displacement_bound": round(conservative_holonomy, 6),
        "orientation_reversal_flag": bool(loop.det_h_flag),
        "audit_gap": bool(audit_gap),
        "measurement_uncertainty_margin": round(max(0.0, conservative - point), 6),
        "point_risk_score": round(point, 6),
        "signed_control_loss_upper_bound": round(conservative, 6),
    }


def predict_control_gate(measurement: ControlRiskMeasurement, error_budget: float = 0.85) -> dict[str, Any]:
    """Authorize signed control / LDT promotion iff conservative error bound <= error_budget."""
    vec = control_risk_vector(measurement)
    authorized = bool(
        not vec["audit_gap"]
        and not vec["orientation_reversal_flag"]
        and vec["signed_control_loss_upper_bound"] <= error_budget
    )
    return {
        **vec,
        "error_budget": float(error_budget),
        "authorized": authorized,
        "decision": "authorize_signed_control" if authorized else "deny_or_abstain",
        "authorization_margin": round(float(error_budget - vec["signed_control_loss_upper_bound"]), 6),
        "required_certification": HOLONOMY_CLEAN,
    }


@dataclass(frozen=True)
class LineageCertificate:
    site_id: str
    certification_level: str
    required_level: str
    authorized: bool
    margins: Mapping[str, float]
    failures: tuple[str, ...]
    record_sha256: str
    policy_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "site_id": self.site_id,
            "certification_level": self.certification_level,
            "required_level": self.required_level,
            "authorized": self.authorized,
            "margins": dict(self.margins),
            "failures": list(self.failures),
            "record_sha256": self.record_sha256,
            "policy_id": self.policy_id,
        }


class AnchorRegistry:
    """Three-tier RSITopology identity attestation registry for ControlMesh patches."""

    def __init__(
        self,
        policy: AttestationPolicy | None = None,
        holonomy_budget: HolonomyBudget | None = None,
    ) -> None:
        self.policy = policy or AttestationPolicy()
        self.budget = holonomy_budget or HolonomyBudget()
        self._records: dict[str, dict[str, Any]] = {}

    def register_site(
        self,
        site_id: str,
        *,
        edges: Sequence[GridEdgeReceipt],
        plaquette: PlaquetteReceipt,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        rec = {
            "site_id": site_id,
            "edges": [e.to_dict() for e in edges],
            "plaquette": plaquette.to_dict(),
            "metadata": dict(metadata or {}),
        }
        digest = canonical_sha256(rec)
        rec["record_sha256"] = digest
        self._records[site_id] = rec
        return digest

    def certify(self, site_id: str, *, intended_use: str = "signed_intervention") -> LineageCertificate:
        if site_id not in self._records:
            raise KeyError(f"Unregistered site_id: {site_id}")
        rec = self._records[site_id]
        edges = rec["edges"]
        plaq = rec["plaquette"]
        failures: list[str] = []

        min_mean_lin = min((float(e["mean_edge_chordal_lineage"]) for e in edges), default=0.0)
        min_worst_ret = min((float(e["minimum_edge_worst_direction_retention"]) for e in edges), default=0.0)
        lineage_margin = min_mean_lin - self.policy.minimum_mean_edge_chordal_lineage
        retention_margin = min_worst_ret - self.policy.minimum_edge_worst_direction_retention
        lineage_ok = bool(edges) and lineage_margin >= 0.0 and retention_margin >= 0.0
        if not lineage_ok:
            failures.append("edge_lineage_below_threshold")

        measured = bool(plaq["measured"])
        det_flag = bool(plaq["det_h_flag"])
        id_loss = float(plaq["identity_loss_upper_bound"])
        angle_deg = plaq["maximum_canonical_angle_degrees"]
        holo_loss_margin = self.budget.maximum_identity_loss - id_loss
        angle_margin = (
            self.budget.maximum_canonical_angle_degrees - float(angle_deg)
            if angle_deg is not None
            else -180.0
        )

        holonomy_ok = (
            lineage_ok
            and measured
            and (not det_flag if self.policy.require_orientation_preserving else True)
            and holo_loss_margin >= 0.0
            and angle_margin >= 0.0
        )
        if not measured:
            failures.append("plaquette_unmeasured")
        if det_flag:
            failures.append("orientation_reversal")
        if holo_loss_margin < 0.0:
            failures.append("holonomy_identity_loss_exceeded")
        if angle_margin < 0.0 and not det_flag:
            failures.append("holonomy_angle_exceeded")

        if holonomy_ok:
            attained = HOLONOMY_CLEAN
        elif lineage_ok:
            attained = LINEAGE_CERTIFIED
        else:
            attained = ENGINEERING_EVIDENCE

        if intended_use in SIGNED_USES:
            required = HOLONOMY_CLEAN
        elif intended_use in ENERGY_USES:
            required = LINEAGE_CERTIFIED
        else:
            required = ENGINEERING_EVIDENCE

        authorized = LEVEL_ORDER[attained] >= LEVEL_ORDER[required]
        return LineageCertificate(
            site_id=site_id,
            certification_level=attained,
            required_level=required,
            authorized=authorized,
            margins={
                "lineage_margin": round(lineage_margin, 6),
                "retention_margin": round(retention_margin, 6),
                "holonomy_loss_margin": round(holo_loss_margin, 6),
                "angle_margin_deg": round(angle_margin, 6),
            },
            failures=tuple(failures),
            record_sha256=str(rec["record_sha256"]),
            policy_id=self.policy.policy_id,
        )


def _cell_components(cells: Sequence[PlaquetteReceipt]) -> list[tuple[PlaquetteReceipt, ...]]:
    by_pos = {(c.row, c.column): c for c in cells}
    unseen = set(by_pos)
    out: list[tuple[PlaquetteReceipt, ...]] = []
    while unseen:
        seed = min(unseen)
        stack = [seed]
        unseen.remove(seed)
        comp: list[PlaquetteReceipt] = []
        while stack:
            r, col = stack.pop()
            comp.append(by_pos[(r, col)])
            for nb in ((r - 1, col), (r + 1, col), (r, col - 1), (r, col + 1)):
                if nb in unseen:
                    unseen.remove(nb)
                    stack.append(nb)
        out.append(tuple(sorted(comp, key=lambda item: item.plaquette_id)))
    return sorted(out, key=lambda vals: vals[0].plaquette_id)


def section_edits(
    receipts: SectioningInput,
    *,
    holonomy_budget: float = 0.25,
    policy: AttestationPolicy | None = None,
) -> dict[str, Any]:
    """Partition a 2D workflow-context x layer/stage grid into maximal holonomy-clean flat patches."""
    pol = policy or AttestationPolicy()
    edge_by_id = {e.edge_id: e for e in receipts.edges}

    def lineage_clean(cell: PlaquetteReceipt) -> bool:
        return all(
            edge_by_id[eid].mean_edge_chordal_lineage >= pol.minimum_mean_edge_chordal_lineage
            and edge_by_id[eid].minimum_edge_worst_direction_retention >= pol.minimum_edge_worst_direction_retention
            for eid in cell.edge_ids
            if eid in edge_by_id
        )

    admissible: list[PlaquetteReceipt] = []
    excluded: list[dict[str, Any]] = []
    for cell in sorted(receipts.plaquettes, key=lambda c: c.plaquette_id):
        if (
            cell.measured
            and not cell.det_h_flag
            and lineage_clean(cell)
            and cell.identity_loss_upper_bound <= holonomy_budget
        ):
            admissible.append(cell)
        else:
            if not cell.measured:
                reason = "unmeasured"
            elif cell.det_h_flag:
                reason = "orientation_reversal"
            elif not lineage_clean(cell):
                reason = "edge_lineage_below_threshold"
            else:
                reason = "holonomy_budget_exceeded"
            excluded.append(
                {
                    "plaquette_id": cell.plaquette_id,
                    "row_label": cell.row_label,
                    "column_label": cell.column_label,
                    "reason": reason,
                    "identity_loss_upper_bound": round(cell.identity_loss_upper_bound, 6),
                    "det_h_flag": cell.det_h_flag,
                }
            )

    components = _cell_components(admissible)
    patches: list[dict[str, Any]] = []
    for idx, comp in enumerate(components):
        edge_ids = sorted({eid for c in comp for eid in c.edge_ids})
        min_lin = min((edge_by_id[e].mean_edge_chordal_lineage for e in edge_ids if e in edge_by_id), default=0.0)
        min_ret = min(
            (edge_by_id[e].minimum_edge_worst_direction_retention for e in edge_ids if e in edge_by_id), default=0.0
        )
        max_loss = max(c.identity_loss_upper_bound for c in comp)
        patches.append(
            {
                "patch_id": f"{receipts.grid_id}_patch_{idx:02d}",
                "plaquette_count": len(comp),
                "plaquette_ids": [c.plaquette_id for c in comp],
                "row_labels": sorted({c.row_label for c in comp}),
                "column_labels": sorted({c.column_label for c in comp}),
                "min_edge_chordal_lineage": round(min_lin, 6),
                "min_worst_direction_retention": round(min_ret, 6),
                "max_identity_loss_upper_bound": round(max_loss, 6),
                "holonomy_margin": round(holonomy_budget - max_loss, 6),
                "certification_level": HOLONOMY_CLEAN,
            }
        )

    total = max(len(receipts.plaquettes), 1)
    coverage = len(admissible) / total
    if not patches:
        status = "no_admissible_multi_patch_section"
    elif len(patches) == 1:
        status = "single_flat_patch"
    else:
        status = "multi_patch_section"

    return {
        "schema": "controlmesh.section_edits.v1",
        "grid_id": receipts.grid_id,
        "holonomy_budget": float(holonomy_budget),
        "status": status,
        "patch_count": len(patches),
        "admissible_plaquettes": len(admissible),
        "total_plaquettes": len(receipts.plaquettes),
        "holonomy_clean_coverage": round(coverage, 6),
        "patches": patches,
        "excluded_plaquettes": excluded,
    }


def rank_audit_placements(
    receipts: SectioningInput,
    *,
    holonomy_budget: float = 0.25,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Rank plaquettes / workflow transitions by expected patch-boundary uncertainty reduction.

    Prioritizes: (1) unmeasured plaquettes, (2) orientation reversals (det_h_flag),
    (3) near-budget boundary plaquettes with highest holonomy loss or lowest edge retention.
    """
    edge_by_id = {e.edge_id: e for e in receipts.edges}
    ranked: list[dict[str, Any]] = []
    for cell in receipts.plaquettes:
        min_ret = min(
            (edge_by_id[eid].minimum_edge_worst_direction_retention for eid in cell.edge_ids if eid in edge_by_id),
            default=0.0,
        )
        unc_width = max(0.0, cell.identity_loss_upper_bound - cell.identity_loss_lower_bound)
        unmeasured_bonus = 2.0 if not cell.measured else 0.0
        reversal_bonus = 1.5 if cell.det_h_flag else 0.0
        boundary_proximity = math.exp(-abs(cell.identity_loss_upper_bound - holonomy_budget) * 4.0)
        loss_term = min(2.0, cell.identity_loss_upper_bound)
        retention_penalty = 1.0 - min_ret
        priority = unmeasured_bonus + reversal_bonus + 0.8 * loss_term + 0.6 * retention_penalty + 0.4 * boundary_proximity + unc_width
        ranked.append(
            {
                "plaquette_id": cell.plaquette_id,
                "row_label": cell.row_label,
                "column_label": cell.column_label,
                "priority_score": round(float(priority), 6),
                "measured": cell.measured,
                "det_h_flag": cell.det_h_flag,
                "identity_loss_upper_bound": round(cell.identity_loss_upper_bound, 6),
                "min_edge_retention": round(min_ret, 6),
                "recommended_action": (
                    "measure_unprobed_loop"
                    if not cell.measured
                    else ("resolve_orientation_reversal" if cell.det_h_flag else "refine_high_holonomy_boundary")
                ),
            }
        )
    ranked.sort(key=lambda r: (-r["priority_score"], r["plaquette_id"]))
    return ranked[:top_k]


def build_workflow_holonomy_atlas(
    *,
    grid_id: str,
    row_labels: Sequence[str],
    column_labels: Sequence[str],
    frames_by_rc: Mapping[tuple[int, int], np.ndarray],
    rank: int = 4,
    holonomy_budget: float = 0.25,
    error_budget: float = 0.85,
    policy: AttestationPolicy | None = None,
) -> dict[str, Any]:
    """Build complete RSITopology receipts (edges, plaquettes, patches, risk gates, Gödel Globe data).

    ``frames_by_rc[(r, c)]`` maps each grid vertex ``(row_idx, col_idx)`` (e.g., workflow family x
    layer/stage) to an orthonormal basis ``U in R^{D x rank}`` (or raw activation matrix ``[N, D]``
    which will be orthonormalized automatically).
    """
    n_rows = len(row_labels)
    n_cols = len(column_labels)
    if n_rows < 2 or n_cols < 2:
        raise ValueError("Grid must have at least 2 rows and 2 columns to form elementary plaquettes")

    norm_frames: dict[tuple[int, int], np.ndarray] = {}
    node_hashes: dict[str, str] = {}
    nodes_meta: list[dict[str, Any]] = []
    for r in range(n_rows):
        for c in range(n_cols):
            nid = f"n_{r:02d}_{c:02d}"
            raw = frames_by_rc.get((r, c))
            if raw is not None:
                arr = np.asarray(raw, dtype=np.float64)
                if arr.ndim == 2 and arr.shape[1] == rank and arr.shape[0] >= rank and np.allclose(
                    arr.T @ arr, np.eye(rank), atol=1e-5
                ):
                    u = arr
                else:
                    u = orthonormal_basis_from_matrix(arr, rank=rank)
                norm_frames[(r, c)] = u
                h = array_sha256(u)
                node_hashes[nid] = h
                nodes_meta.append(
                    {
                        "node_id": nid,
                        "row": r,
                        "column": c,
                        "row_label": row_labels[r],
                        "column_label": column_labels[c],
                        "measured": True,
                        "basis_sha256": h,
                    }
                )
            else:
                nodes_meta.append(
                    {
                        "node_id": nid,
                        "row": r,
                        "column": c,
                        "row_label": row_labels[r],
                        "column_label": column_labels[c],
                        "measured": False,
                        "basis_sha256": "",
                    }
                )

    edges: dict[str, GridEdgeReceipt] = {}

    def add_edge(r1: int, c1: int, r2: int, c2: int) -> str:
        n1 = f"n_{r1:02d}_{c1:02d}"
        n2 = f"n_{r2:02d}_{c2:02d}"
        eid = f"e_{n1}_to_{n2}"
        if eid in edges:
            return eid
        if (r1, c1) in norm_frames and (r2, c2) in norm_frames:
            t_mat, svals = procrustes_transport(norm_frames[(r1, c1)], norm_frames[(r2, c2)])
            s2 = svals**2
            edges[eid] = GridEdgeReceipt(
                edge_id=eid,
                source_node=n1,
                target_node=n2,
                transport_matrix=tuple(tuple(float(v) for v in row) for row in t_mat),
                mean_edge_chordal_lineage=float(np.mean(s2)),
                minimum_edge_worst_direction_retention=float(np.min(s2)),
                source_basis_sha256=node_hashes[n1],
                target_basis_sha256=node_hashes[n2],
            )
        else:
            eye = tuple(tuple(1.0 if i == j else 0.0 for j in range(rank)) for i in range(rank))
            edges[eid] = GridEdgeReceipt(
                edge_id=eid,
                source_node=n1,
                target_node=n2,
                transport_matrix=eye,
                mean_edge_chordal_lineage=0.0,
                minimum_edge_worst_direction_retention=0.0,
            )
        return eid

    plaquettes: list[PlaquetteReceipt] = []
    registry = AnchorRegistry(
        policy=policy or AttestationPolicy(),
        holonomy_budget=HolonomyBudget(maximum_canonical_angle_degrees=45.0, maximum_identity_loss=holonomy_budget),
    )
    certificates: list[dict[str, Any]] = []
    risk_gates: list[dict[str, Any]] = []

    for r in range(n_rows - 1):
        for c in range(n_cols - 1):
            corners = [(r, c), (r, c + 1), (r + 1, c + 1), (r + 1, c)]
            nids = tuple(f"n_{rr:02d}_{cc:02d}" for rr, cc in corners)
            eids = (
                add_edge(r, c, r, c + 1),
                add_edge(r, c + 1, r + 1, c + 1),
                add_edge(r + 1, c + 1, r + 1, c),
                add_edge(r + 1, c, r, c),
            )
            pid = f"p_{r:02d}_{c:02d}"
            measured = all(pt in norm_frames for pt in corners)
            if measured:
                lh = loop_holonomy([norm_frames[pt] for pt in corners])
                loss = lh.identity_loss
                # Small finite-sample uncertainty band proportional to worst retention deficit
                unc = 0.02 * (1.0 - lh.minimum_edge_worst_direction_retention)
                plaq = PlaquetteReceipt(
                    plaquette_id=pid,
                    row=r,
                    column=c,
                    row_label=f"{row_labels[r]}<->{row_labels[r + 1]}",
                    column_label=f"{column_labels[c]}->{column_labels[c + 1]}",
                    node_ids=nids,
                    edge_ids=eids,
                    measured=True,
                    identity_loss=round(loss, 6),
                    identity_loss_lower_bound=round(max(0.0, loss - unc), 6),
                    identity_loss_upper_bound=round(min(2.0, loss + unc), 6),
                    maximum_canonical_angle_degrees=(
                        round(lh.maximum_canonical_angle_degrees, 4)
                        if lh.maximum_canonical_angle_degrees is not None
                        else None
                    ),
                    determinant=round(lh.determinant, 6),
                    det_h_flag=lh.det_h_flag,
                )
            else:
                plaq = PlaquetteReceipt(
                    plaquette_id=pid,
                    row=r,
                    column=c,
                    row_label=f"{row_labels[r]}<->{row_labels[r + 1]}",
                    column_label=f"{column_labels[c]}->{column_labels[c + 1]}",
                    node_ids=nids,
                    edge_ids=eids,
                    measured=False,
                    identity_loss=None,
                    identity_loss_lower_bound=0.0,
                    identity_loss_upper_bound=2.0,
                    maximum_canonical_angle_degrees=None,
                    determinant=0.0,
                    det_h_flag=False,
                )
            plaquettes.append(plaq)
            site_edges = [edges[eid] for eid in eids]
            registry.register_site(pid, edges=site_edges, plaquette=plaq)
            cert = registry.certify(pid, intended_use="signed_intervention")
            certificates.append(cert.to_dict())

            risk_m = ControlRiskMeasurement(
                measurement_id=pid,
                edges=tuple(
                    EdgeRiskReceipt(
                        edge_id=e.edge_id,
                        minimum_edge_worst_direction_retention=e.minimum_edge_worst_direction_retention,
                        retention_uncertainty=0.015,
                    )
                    for e in site_edges
                ),
                loop=LoopRiskReceipt(
                    maximum_canonical_angle_degrees=plaq.maximum_canonical_angle_degrees,
                    angle_uncertainty_degrees=2.0,
                    det_h_flag=plaq.det_h_flag,
                    measured=plaq.measured,
                ),
            )
            risk_gates.append(predict_control_gate(risk_m, error_budget=error_budget))

    sec_in = SectioningInput(
        grid_id=grid_id,
        rank=rank,
        edges=tuple(edges.values()),
        plaquettes=tuple(plaquettes),
        row_labels=tuple(row_labels),
        column_labels=tuple(column_labels),
    )
    sectioned = section_edits(sec_in, holonomy_budget=holonomy_budget, policy=policy)
    audit_priorities = rank_audit_placements(sec_in, holonomy_budget=holonomy_budget, top_k=10)

    measured_losses = [p.identity_loss for p in plaquettes if p.measured and p.identity_loss is not None]
    mean_lineage = float(np.mean([e.mean_edge_chordal_lineage for e in edges.values() if e.source_basis_sha256])) if edges else 0.0
    n_holo_clean = sum(1 for c in certificates if c["certification_level"] == HOLONOMY_CLEAN)
    n_lineage = sum(1 for c in certificates if c["certification_level"] == LINEAGE_CERTIFIED)
    n_risk_auth = sum(1 for g in risk_gates if g["authorized"])

    return {
        "schema": "controlmesh.topology_atlas.v1",
        "grid_id": grid_id,
        "rank": rank,
        "row_labels": list(row_labels),
        "column_labels": list(column_labels),
        "summary": {
            "n_nodes": len(nodes_meta),
            "n_edges": len(edges),
            "n_plaquettes": len(plaquettes),
            "mean_edge_chordal_lineage": round(mean_lineage, 6),
            "mean_plaquette_identity_loss": round(float(np.mean(measured_losses)), 6) if measured_losses else 2.0,
            "max_plaquette_identity_loss": round(float(np.max(measured_losses)), 6) if measured_losses else 2.0,
            "orientation_reversal_count": sum(1 for p in plaquettes if p.det_h_flag),
            "holonomy_clean_plaquettes": n_holo_clean,
            "lineage_certified_plaquettes": n_lineage,
            "holonomy_clean_coverage": sectioned["holonomy_clean_coverage"],
            "signed_control_authorized_plaquettes": n_risk_auth,
            "signed_control_coverage": round(n_risk_auth / max(len(risk_gates), 1), 6),
            "patch_count": sectioned["patch_count"],
        },
        "sectioning": sectioned,
        "audit_priorities": audit_priorities,
        "certificates": certificates,
        "risk_gates": risk_gates,
        "godel_globe": {
            "nodes": nodes_meta,
            "edges": [e.to_dict() for e in edges.values()],
            "plaquettes": [p.to_dict() for p in plaquettes],
        },
    }
