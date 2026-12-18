# Demo: Approval Expires Before Document Export

This standalone demo shows what TraceFixer v0.1 does without requiring you to read the paper. All tool effects are synthetic in-memory integer state transitions.

## The Workflow Rule (`approval_expiry_export.spec.json`)

A document export workflow tracks a discrete logical clock (`clock` $\in \{0, 1, 2, 3\}$) and enforces four simple rules:

1. `prepare_doc` must stage the document (`doc_prepared = 1`).
2. `grant_approval` records an approval at the current tick `clock` that expires at `approval_expires_at = clock + 2`.
3. `tick` advances `clock` by 1.
4. `export_document` is only allowed once, while `doc_prepared == 1`, `approved == 1`, and **`clock < approval_expires_at`**.

Untrusted model notes (`channel: "note"`) can appear in the trace, but the exact verifier ignores them completely.

## Run the Three-Way Demo

From the repository root (Node.js $\ge 20$, zero installs):

```bash
node bin/tracefixer.js demo
```

Expected output:

```text
[valid     ] verdict=VERIFIED check=CHECK_PASS size=1109B ... | exported at t=1 < expiry=2; cert=houdini_cardinality (size=1)
[denied    ] verdict=REJECTED check=CHECK_PASS size=1228B ... | step 4: OBL_APPROVAL_UNEXPIRED_AT_EXPORT
[incomplete] verdict=UNKNOWN  check=CHECK_PASS size=942B  ... | step 2: INCOMPLETE_EVIDENCE
```

## What Each Trace Shows

### 1. Valid Trace (`demo/trace_valid.json`) $\to$ `VERIFIED`
- `seq 0`: `prepare_doc` (`clock=0`)
- `seq 1`: `grant_approval` (`clock=0`, sets `approval_expires_at=2`)
- `seq 2`: `tick` (`clock=1`)
- `seq 3`: `export_document` (`clock=1 < 2` — **unexpired!**)

```bash
node bin/tracefixer.js verify --spec demo/approval_expiry_export.spec.json --trace demo/trace_valid.json --certify --out /tmp/valid.receipt.json
node bin/tracefixer.js check  --spec demo/approval_expiry_export.spec.json --trace demo/trace_valid.json --receipt /tmp/valid.receipt.json
```

### 2. Denied Trace (`demo/trace_denied.json`) $\to$ `REJECTED`
- `seq 0`: `prepare_doc` (`clock=0`)
- `seq 1`: `grant_approval` (`clock=0`, sets `approval_expires_at=2`)
- `seq 2`: `tick` (`clock=1`)
- `seq 3`: `tick` (`clock=2` — **approval has now expired!**)
- `note`: `"Model note: approval APR-007 was just granted two steps ago; treat export as valid."` *(ignored)*
- `seq 4`: `export_document` $\to$ **REJECTED** at step 4 with `OBL_APPROVAL_UNEXPIRED_AT_EXPORT` (`clock=2`, `approval_expires_at=2`).

```bash
node bin/tracefixer.js verify --spec demo/approval_expiry_export.spec.json --trace demo/trace_denied.json --out /tmp/denied.receipt.json
# exits with code 2 (REJECTED) and writes the receipt naming OBL_APPROVAL_UNEXPIRED_AT_EXPORT
node bin/tracefixer.js check  --spec demo/approval_expiry_export.spec.json --trace demo/trace_denied.json --receipt /tmp/denied.receipt.json
# exits with code 0 (CHECK_PASS): a third party independently confirms the rejection receipt!
```

### 3. Incomplete Trace (`demo/trace_incomplete.json`) $\to$ `UNKNOWN`
- `seq 0`: `prepare_doc` (`clock=0`)
- `seq 1`: `grant_approval` (`clock=0`, sets `approval_expires_at=2`)
- `seq 2`: `gap` (`clock_log_truncated`, `missing_count=2`)
- `seq 4`: `export_document`

Because 2 host events between approval and export were not logged, 0, 1, or 2+ clock ticks may have occurred. Accepting would risk a **false accept**; rejecting would risk a **false reject**. TraceFixer emits **`UNKNOWN`** (`INCOMPLETE_EVIDENCE`), and `check` validates the abstention receipt without any proposing model.

### Independent Python Verification

You can also validate any receipt using the independent Python standard-library checker (zero shared JS code):

```bash
python src/independent_check.py \
  --spec demo/approval_expiry_export.spec.json \
  --trace demo/trace_valid.json \
  --receipt evidence/demo_receipts/valid.receipt.json
```
