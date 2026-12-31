# PKNT-TRACE-INFER-01: Bind a model's inference to a TraceFixer effect

**Implemented:** CPU-replayable synthetic inference, checked by a host, followed by the pinned TraceFixer export gate against an isolated temporary directory. Eleven tests passed on Node 24.24.0. The demo never emits a ZK-verified or production authorization claim.

**Not implemented:** a real inference-proof backend, a proof about full model behavior, or a single proof that joins inference to the workflow. No model weights, external endpoints, live users, credentials, or funded effects are used.

## Claims that must stay separate

| Statement | Evidence | What it does not say |
| --- | --- | --- |
| **This model produced this output for this input.** | Verify a real proof against a pinned verifier key/program and a canonical public statement. The statement binds the committed executable model, tokenizer/template, execution arithmetic and decoder, exact input and output token IDs or commitments. | A quantized target is not automatically faithful to FP/BF16, a greedy reply is not a sampled reply, and provenance is not correctness or authorization. |
| **This model has property X as defined by policy.** | Resolve X from an operator-approved model registry with typed evidence: locally pinned configuration; separately verified structural claim; independently signed measurement with dataset/metric/threshold and expiry; or a per-invocation proved predicate. Check the applicable required evidence class, issuer, scope and freshness. | A model name or a provider Boolean isn't evidence. A benchmark report does not prove the property for every prompt. |
| **This exact output proposed this exact action under this policy.** | The host parses the verified output into canonical typed arguments, binds them to a fresh scoped request and the exact effect arguments, then applies TraceFixer's live approval, expiry, and revocation checks. | The model cannot grant itself authority. The current workflow proof does not prove that every effect was logged. |

[Inference Proofs](https://www.inferenceproofs.ai/learn) is a comparison benchmark, not an inference-proof endpoint. Its published statement covers a greedy reply from a committed quantized model; the [benchmark notes](https://www.inferenceproofs.ai/about) say raw proof bytes are not yet public. Keep the separate Lucid TEE route typed as hardware attestation, not ZK. Do not count a loaded checksum, a successful process exit, or a published leaderboard score as verification of a new inference.

## Run the fixture

From this directory, with Node installed and `TRACEFIXER_ROOT` pointing to a checkout of TraceFixer at `c68f9867f668b6bd81b9a821b6f0c8c54f379ed9`:

```sh
TRACEFIXER_ROOT=/absolute/path/to/TraceFixer node --test binding.test.mjs
```

The test verifies six upstream file SHA-256 digests before importing the runner. Hashes match the upstream Git blobs. The synthetic two-output integer model has a pinned profile describing greedy tie-break, single output, and no model tools. The host binds a one-use nonce, exact input, model profile, policy, approval, document digest and expiry. It independently recomputes the token, derives the sole allowed typed proposal, and calls the genuine TraceFixer runner. A successful sandbox write returns a link to the independently checked TraceFixer receipt. Tests reject model, request, output and destination substitutions, false proof claims, stale document, missing or revoked approval, expiry, non-export output, and repeat execution. A proof string or a matching JSON hash cannot enter the fixture as verified evidence. The link is only an in-process demo record, not a serialized proof or an externally authenticated receipt.

## Next increment: replace CPU replay with a real proof verifier

1. Acquire or generate a **small public real proof** with a verifier that supplies the exact verified statement from trusted verifier inputs or public outputs. Pin its circuit or image ID, verifier version, verification key, and numeric/decoding spec independently of the submitted proof. Recompute the public inputs from the host request; reject adapters that only validate a checksum or return an unbound Boolean. If the proof cannot bind a fresh request internally, state that scope and use a separately authenticated host binding layer; do not claim the proof establishes freshness.
2. Commit the verified output token sequence and the precise host-derived action as public inputs in the next TraceFixer/PKNT workflow relation. Also bind the inference statement digest, required profile-policy digest, nonce, and workflow receipt. The verifier should independently check both proofs against their pinned keys and compare the shared values. The existing [PKNT workflow draft](https://github.com/MoralityLabAI/PianoKeyNeckTie/pull/1) neither consumes an inference statement nor proves that this inference generated the proposal.
3. Run one honest case and fixed-effect, wrong-model, wrong-input, wrong-output, stale-profile, cross-workflow replay, expiry and revocation negatives. Keep verifier unavailability fail-closed. For a real tool runner, use a durable atomic nonce-consumption/effect boundary or explicitly delimit the trust in the host. Do not copy this in-memory demo gate into production.

A concrete later acceptance target is the [Aleph-A-1B Arm A artifact](https://github.com/MoralityLabAI/DataGoblin/blob/edb65104664add291aadf88472af1c551665d454/papers/posttraining/2026-12-19_ALEPH_1B_BPD_META_GYM_REPORT.md): the post-trained Q8_0 export at 4096 context is not the base shard-104 checkpoint, not Arm B, and not a full precision model. Pin the actual exported bytes, tokenizer/template, runtime/context and sampler before any claim. Its Gb-V5 task scores belong in a scoped evaluation record, not in a claim that every inference is safe or that an inference proof attests the entire benchmark.

## Bundle

`repro.tar.gz` contains this README, the offline source lock, the demo, tests and local test receipt. It contains no TraceFixer source or proof bytes. The six small upstream files are read from the pinned checkout above. Validate `SHA256SUMS` after extracting. No Cargo or PKNT prover was run.
