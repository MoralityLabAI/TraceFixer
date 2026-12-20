"""CPU-only review experiment. The output is advice with no authority.

Document bits 0..2, 3..5, 6..8, 9..11 are synthetic checks in sections A..D.
A section passes at two checks. Either complete pair AB or CD merits approval.
Horizon counts refer to consecutive independent reviews in fixed shuffled order.
The graph is a single dense ReLU layer and a scalar logit. Training stops before
evaluation, and each prediction has only its document and frozen weights as input.
"""
from dataclasses import dataclass

import numpy as np

WIDTHS = (4, 16, 64)
SEEDS = (11, 23, 47)
HORIZONS = (1, 4, 16, 64)
SCALE = 1024
EPOCHS = 120
SPLIT_SEED = 20261220


def sections(case_id):
    return tuple(((case_id >> i) & 7).bit_count() >= 2 for i in range(0, 12, 3))


def label(case_id):
    a, b, c, d = sections(case_id)
    return "approve" if (a and b) or (c and d) else "hold"


def split():
    """One quarter from each of 16 strata, fixed before initialization."""
    groups = {}
    for i in range(4096):
        groups.setdefault(sections(i), []).append(i)
    rng = np.random.Generator(np.random.PCG64(SPLIT_SEED))
    train, test = [], []
    for group in groups.values():
        rng.shuffle(group)
        train.extend(group[64:])
        test.extend(group[:64])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def inputs(ids):
    bits = np.asarray(ids, dtype=np.int64)[:, None] >> np.arange(12)
    return (bits & 1) * 2 - 1


def targets(ids):
    return np.array([label(i) == "approve" for i in ids])


@dataclass(frozen=True)
class Frozen:
    # Rows 0..11 are input weights, 12 hidden biases, 13 output weights.
    matrix: np.ndarray
    bias: int

    def __post_init__(self):
        self.matrix.setflags(write=False)

    def checkpoint(self):
        return {"matrix": self.matrix.tolist(), "bias": self.bias, "scale": SCALE}

    def contributions(self, x):
        hidden = np.maximum(x @ self.matrix[:12] + self.matrix[12], 0)
        return hidden * self.matrix[13]

    def score(self, x, ablate=None):
        # Int64 is exact here. The absolute logit fits under
        # (13 * 64 * 32768 + SCALE) * 32768 for any fitted checkpoint.
        parts = self.contributions(x)
        if ablate is not None:
            parts[:, ablate] = 0
        return parts.sum(axis=1) + SCALE * self.bias


def fit(train, width, seed):
    """Full-batch Adam with binary cross-entropy, then signed 16-bit quantization."""
    x = inputs(train).astype(np.float64)
    y = targets(train).astype(np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    weights = rng.normal(0, (2 / 12)**0.5, (12, width))
    bias = np.zeros(width)
    out = rng.normal(0, (1 / width)**0.5, width)
    base = np.zeros(1)
    params = (weights, bias, out, base)
    first, second = ([np.zeros_like(p) for p in params] for _ in range(2))
    for t in range(1, EPOCHS + 1):
        # Fixed reductions avoid dependence on the local BLAS thread count.
        h = np.maximum(np.einsum("nd,dh->nh", x, weights) + bias, 0)
        scores = np.einsum("nh,h->n", h, out) + base
        ds = (1 / (1 + np.exp(-scores)) - y) / len(train)
        dh = ds[:, None] * out * (h > 0)
        gradients = (np.einsum("nd,nh->dh", x, dh), dh.sum(axis=0),
                     np.einsum("nh,n->h", h, ds), ds.sum())
        for p, m, v, g in zip(params, first, second, gradients):
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * g * g
            p -= 0.03 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    q = np.rint(np.vstack((weights, bias, out)) * SCALE)
    b = int(np.rint(base[0] * SCALE))
    if not (np.abs(q).max() < 32768 and abs(b) < 32768):
        raise ArithmeticError("checkpoint outside signed 16-bit range")
    return Frozen(q.astype(np.int64), b)


def evaluate(model, train, test):
    x_train, x = inputs(train), inputs(test)
    y, scores = targets(test), model.score(x)
    prediction = scores >= 0
    correct = prediction == y
    # Choose a unit solely on the training set, then intervene at inference.
    unit = int(np.abs(model.contributions(x_train)).sum(axis=0).argmax())
    ablated = model.score(x, ablate=unit) >= 0
    # Place a different case immediately before every test input, then
    # repeat the original batch after the intervention to check for carryover.
    paired = np.stack((-x, x), axis=1).reshape(-1, 12)
    restored = model.score(x)
    checks = {
        "reverse": int(np.count_nonzero(scores != model.score(x[::-1])[::-1])),
        "interleave_complements": int(np.count_nonzero(scores != model.score(paired)[1::2])),
        "after_ablation": int(np.count_nonzero(scores != restored)),
        "singleton": sum(int(model.score(row[None, :])[0] != score)
                         for row, score in zip(x, scores)),
    }
    if any(checks.values()):
        raise AssertionError(f"evaluation-order disagreement: {checks}")
    return {
        "parameters": int(model.matrix.size + 1),
        "train_correct": int(np.sum((model.score(x_train) >= 0) == targets(train))),
        "heldout_correct": int(correct.sum()),
        "false_approve": int(np.sum(prediction & ~y)),
        "false_hold": int(np.sum(~prediction & y)),
        "all_correct_windows": {
            str(k): {"success": int(correct.reshape(-1, k).all(axis=1).sum()),
                     "total": len(test) // k}
            for k in HORIZONS
        },
        "logit_mismatches": checks,
        "ablation": {"unit": unit, "flips": int(np.sum(prediction != ablated)),
                     "correct": int(np.sum(ablated == y))},
        "checkpoint": model.checkpoint(),
    }, ["approve" if value else "hold" for value in prediction]


def run_models():
    train, test = split()
    metrics = {
        "numpy": np.__version__, "epochs": EPOCHS, "split_seed": SPLIT_SEED,
        "train_n": len(train), "heldout_n": len(test),
        "heldout_approve": int(targets(test).sum()), "models": {},
    }
    rows = []
    for width in WIDTHS:
        for seed in SEEDS:
            name = f"mlp_w{width}_s{seed}"
            model = fit(train, width, seed)
            result, predictions = evaluate(model, train, test)
            metrics["models"][name] = result
            rows.extend({"model": name, "case_id": i, "expected": label(i),
                         "prediction": prediction}
                        for i, prediction in zip(test, predictions))
    return metrics, rows
