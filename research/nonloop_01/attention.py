"""One fixed-depth transformer for synthetic document reviews.

Each of four sections has a pass bit. A query names the section whose bit
determines the advisory label. Case 64*p + 4*b + q uses permutation p in
lexicographic order, section mask b and requested section q. Every order of
a given mask belongs to the same split. There is no positional embedding.

Only the last (query) token needs a hidden state. Its attention mask admits
all four preceding tokens. One head, two residual connections and one ReLU
feed-forward layer precede a scalar readout. There is no cache or sampling.
"""
from itertools import permutations

import numpy as np

NAME = "review_transformer"
SEED, STEPS, SCALE = 73, 120, 4096
DIM = 6
SHAPES = ((6, 6), (6, 6), (6, 6), (6, 6), (6, 12), (12, 6), (6,))
ORDERS = np.array(list(permutations(range(4))))
DOMAIN = np.arange(len(ORDERS) * 16 * 4)


def inputs(ids):
    """Columns 0..3 name the section, column 4 gives its vote, 5 marks queries."""
    ids = np.asarray(ids)
    order = ORDERS[ids // 64]
    mask, target = (ids // 4) % 16, ids % 4
    records = np.eye(DIM)[order]
    records[:, :, 4] = 2 * ((mask[:, None] >> order) & 1) - 1
    query = np.eye(DIM)[target]
    query[:, 5] = 1
    y = (mask >> target) & 1
    return records, query, y


def split():
    test = np.array([int(i // 4 % 16).bit_count() == 2 for i in DOMAIN])
    return DOMAIN[~test], DOMAIN[test]


def project(x, w):
    # Keep contractions serial, including in training and singleton evaluation.
    return np.einsum("...i,ij->...j", x, w, optimize=False)


def forward(weights, records, query, substitute=None):
    wq, wk, wv, wo, w1, w2, read = weights
    q, k, v = project(query, wq), project(records, wk), project(records, wv)
    z = np.einsum("bi,bsi->bs", q, k) / DIM**0.5
    a = np.exp(z - z.max(axis=1, keepdims=True))
    a /= a.sum(axis=1, keepdims=True)
    if substitute is not None:
        # Patch the value vector only. The original keys and scores remain fixed.
        row = np.arange(len(records))
        donor = records[row, substitute].copy()
        donor[:, 4] *= -1
        v[row, substitute] = project(donor, wv)
    context = np.einsum("bs,bsi->bi", a, v)
    h = query + project(context, wo)
    f = np.maximum(project(h, w1), 0)
    out = h + project(f, w2)
    return np.einsum("bi,i->b", out, read), (q, k, v, a, context, h, f, out)


def gradients(weights, records, query, y):
    """Backpropagate the mean binary cross-entropy over a fixed batch."""
    _, _, _, wo, w1, w2, read = weights
    logits, (q, k, v, a, context, h, f, out) = forward(weights, records, query)
    dl = (1 / (1 + np.exp(-logits)) - y) / len(y)
    dout = dl[:, None] * read
    df = project(dout, w2.T) * (f > 0)
    dh = dout + project(df, w1.T)
    dc = project(dh, wo.T)
    dv = a[:, :, None] * dc[:, None, :]
    da = np.einsum("bi,bsi->bs", dc, v)
    dz = a * (da - (a * da).sum(axis=1, keepdims=True)) / DIM**0.5
    dq = np.einsum("bs,bsi->bi", dz, k)
    dk = dz[:, :, None] * q[:, None, :]
    return (project(query.T, dq), np.einsum("bsi,bsj->ij", records, dk),
            np.einsum("bsi,bsj->ij", records, dv), project(context.T, dh),
            project(h.T, df), project(f.T, dout), np.einsum("bi,b->i", out, dl))


def initialize():
    rng = np.random.Generator(np.random.PCG64(SEED))
    return tuple(rng.normal(size=shape) / shape[0]**0.5 for shape in SHAPES)


def fit(train):
    """Full-batch Adam. Round the trained weights once before evaluation."""
    batch = inputs(train)
    weights = initialize()
    first, second = ([np.zeros_like(w) for w in weights] for _ in range(2))
    for t in range(1, STEPS + 1):
        for w, g, m, s in zip(weights, gradients(weights, *batch), first, second):
            m[:] = .9 * m + .1 * g
            s[:] = .999 * s + .001 * g * g
            w -= .03 * m / (1 - .9**t) / (np.sqrt(s / (1 - .999**t)) + 1e-8)
    return [np.rint(w * SCALE).astype(np.int64).tolist() for w in weights]


def freeze(checkpoint):
    weights = tuple(np.asarray(w, dtype=np.float64) / SCALE for w in checkpoint)
    if tuple(w.shape for w in weights) != SHAPES:
        raise ValueError("Unexpected transformer checkpoint shape")
    for w in weights:
        w.setflags(write=False)
    return weights


def run_models():
    train, test = split()
    checkpoint = fit(train)
    weights = freeze(checkpoint)

    def score(ids):
        records, query, _ = inputs(ids)
        return forward(weights, records, query)[0]

    _, _, labels = inputs(DOMAIN)
    baseline = score(DOMAIN)
    if not np.isfinite(baseline).all():
        raise ArithmeticError("Nonfinite transformer score")
    pred = baseline >= 0
    records, query, y = inputs(test)
    selected = np.argmax(np.einsum("bsi,bi->bs", records, query), axis=1)
    interventions, input_flips = {}, {}
    for offset in range(4):
        indices = (selected + offset) % 4
        patched = forward(weights, records, query, indices)[0] >= 0
        tag = "target" if offset == 0 else f"other_{offset}"
        interventions[tag] = {
            "flips": int(np.sum(patched != pred[test])), "correct": int(np.sum(patched == y))
        }
        # A full input edit changes both key and value. Use the previously
        # evaluated domain to measure the ordinary input effect separately.
        section = ORDERS[test // 64, indices]
        donor_ids = test ^ (4 << section)
        input_flips[tag] = int(np.sum(pred[donor_ids] != pred[test]))

    # Score the full domain again after all interventions. Compare each case
    # in reverse, as a singleton, and after a document with opposite bits.
    mixed = np.stack((DOMAIN ^ 60, DOMAIN), axis=1).reshape(-1)
    variants = {
        "after_patch": score(DOMAIN), "reverse": score(DOMAIN[::-1])[::-1],
        "interleaved": score(mixed)[1::2],
        "singleton": np.array([score([i])[0] for i in DOMAIN]),
    }
    differences = {
        key: int(np.sum((~np.isclose(val, baseline, rtol=0, atol=1e-10))
                        | ((val >= 0) != pred))) for key, val in variants.items()
    }
    if any(differences.values()):
        raise AssertionError(f"Frozen transformer order dependence: {differences}")
    metrics = {
        "model": NAME, "seed": SEED, "steps": STEPS, "scale": SCALE,
        "parameters": sum(w.size for w in weights), "checkpoint": checkpoint,
        "heldout_split": "exactly_two_sections_pass", "domain_n": len(DOMAIN),
        "train_n": len(train), "train_correct": int(np.sum(pred[train] == labels[train])),
        "heldout_n": len(test), "heldout_correct": int(np.sum(pred[test] == y)),
        "false_approve": int(np.sum(pred[test] & (y == 0))),
        "false_hold": int(np.sum(~pred[test] & (y == 1))),
        "order_mismatches": differences,
        "permutation_disagreements": int(np.sum(pred.reshape(-1, 64) != pred[:64])),
        "heldout_value_patches": interventions, "heldout_input_flips": input_flips,
    }
    rows = [{"model": NAME, "case_id": int(i), "expected": "approve" if labels[i] else "hold",
             "prediction": "approve" if pred[i] else "hold"} for i in test]
    return metrics, rows


def run():
    return run_models()[0]
