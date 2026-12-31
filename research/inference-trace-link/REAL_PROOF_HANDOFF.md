# Real-proof handoff and later Aleph profile pin

This is a follow-up specification for the CPU fixture. It is not included in the original fixture replay archive and has no new run, proof or benchmark claim.

## First real proof: two integer scores

Use the existing public synthetic two-input, two-score model and retain the identical TraceFixer policy and effect fixture. A standard local zkVM such as [RISC Zero](https://dev.risczero.com/api/3.0/zkvm/receipts) is a candidate for the inference proof; PianoKeyNeckTie remains the workflow-proof verifier. No RPC or funded action is needed. Do not treat mock receipts as proofs.

1. Freeze a versioned canonical request encoding and pin the independently built guest image ID in the trusted verifier configuration. Commit the model artifact and execution spec. The guest must compute the scores and greedy token from the actual request inputs, not accept caller-supplied scores or a claimed winner.
2. Have the guest commit a journal containing the protocol version, profile, request commitment, fresh nonce and output token. Build both prover and verifier without development-mode acceptance. A verifier should reject fake/dev receipts, wrong image, schema disagreement, or any journal/host-request mismatch before calling TraceFixer.
3. Carry the verified statement digest into the host's typed proposal and record the exact separately checked workflow receipt. Keep opaque proof and property evidence classes distinct. Until an extended PianoKeyNeckTie relation binds the same public values, label this two verifiers connected by a trusted host, not a composed ZK proof.
4. Run honest execution, wrong guest, wrong model/profile, altered input/output, fake receipt, stale/reused request, missing approval, and revocation tests. Show actual prove/verify commands with honest outcomes and count proof size and local cost.

## Later model target: reported artifact, not an allowlist entry

The [DataGoblin export manifest](https://github.com/MoralityLabAI/DataGoblin/blob/edb65104664add291aadf88472af1c551665d454/papers/posttraining/data/aleph_1b_bpd_meta_gym_20261219/hf_gym_artifacts_manifest.json) records:

- `aleph-s104-gym-armA-control-q8_0.gguf` (Arm A post-trained export, not base shard 104 or Arm B).
- HF revision `e6921b3adafb8f9a1ec87d18d8b8f6b4f7e60dcc`.
- `1,780,307,840` bytes; SHA-256 `fb31c54ed1435707f43a9d5e5f8b7a83d21a02cf54ba3a66ae8bc18df70fc552`.

This checks the public manifest only; no private weights were read or rehashed. Bind effective context window, runtime build and verified decoder/quantization semantics in any later profile. A declared context value was already insufficient in the [published benchmark report](https://github.com/MoralityLabAI/DataGoblin/blob/edb65104664add291aadf88472af1c551665d454/papers/posttraining/2026-12-19_ALEPH_1B_BPD_META_GYM_REPORT.md): the same artifact had different outcomes when the effective context cap was corrected. Treat benchmark properties as separate scoped evidence, not inference-proof claims. Do not promote the profile without verifying the exact executable artifact.
