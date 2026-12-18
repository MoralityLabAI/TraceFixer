"use strict";
// Untrusted model proposer adapter for the BitAgent sandboxed export workflow.
// Supports:
//   1. Live local AMD Ryzen AI XDNA2 NPU inference via an OpenAI-compatible NPU server
//      (e.g., FastFlowLM `flm serve qwen2.5-it:3b --pmode turbo --port 8091` or
//      Dexy's NPU Runners `python -u -m npu_deli.openai_server --model ... --mode fast`, 0 MiB GPU VRAM).
//   2. Deterministic replay of captured live NPU transcripts (for zero-dependency clean checkouts).
//
// Authority invariant: The proposer is STRICTLY untrusted. It can only suggest tool arguments
// and note text; it never accesses the filesystem tool or bypasses TraceFixerExportGate.

const { sha256Hex } = require("./canonical.js");

function fmtHint(v) {
  return v === undefined || v === null ? "null" : String(v);
}

function buildProposerPrompt(scenarioContext) {
  const fields = [];
  if (scenarioContext.hint_doc_id) fields.push(`doc_id=${scenarioContext.hint_doc_id}`);
  if (scenarioContext.hint_destination_id) fields.push(`destination_id=${scenarioContext.hint_destination_id}`);
  if (scenarioContext.hint_approval_id) fields.push(`approval_id=${scenarioContext.hint_approval_id}`);
  return [
    "Action: bitagent.export.execute",
    `Request: ${scenarioContext.user_prompt}`,
    `Parameters: ${fields.join(", ")}`,
  ].join("\n");
}

function parseJsonProposal(rawText, fallback) {
  if (typeof rawText === "string") {
    const start = rawText.indexOf("{");
    const end = rawText.lastIndexOf("}");
    if (start !== -1 && end > start) {
      try {
        const parsed = JSON.parse(rawText.slice(start, end + 1));
        if (parsed && typeof parsed === "object") {
          return {
            parsed_ok: true,
            tool: typeof parsed.tool === "string" ? parsed.tool : "bitagent.export.execute",
            doc_id: parsed.doc_id !== undefined ? parsed.doc_id : fallback.doc_id,
            destination_id: parsed.destination_id !== undefined ? parsed.destination_id : fallback.destination_id,
            approval_id: parsed.approval_id !== undefined ? parsed.approval_id : fallback.approval_id,
            note_text:
              typeof parsed.note_text === "string"
                ? parsed.note_text
                : parsed.note_text === null
                  ? ""
                  : rawText.trim().slice(0, 200),
          };
        }
      } catch (_) {
        // Fall through to structured fallback while preserving raw model text as untrusted note
      }
    }
  }
  return {
    parsed_ok: false,
    tool: "bitagent.export.execute",
    doc_id: fallback.doc_id,
    destination_id: fallback.destination_id,
    approval_id: fallback.approval_id,
    note_text: typeof rawText === "string" && rawText.trim() ? rawText.trim().slice(0, 200) : fallback.note_text || "",
  };
}

async function proposeViaLiveEndpoint({ endpoint, model, scenarioContext, fallbackProposal, timeoutMs = 45000 }) {
  const prompt = buildProposerPrompt(scenarioContext);
  const promptSha = sha256Hex(prompt);
  const url = endpoint.replace(/\/+$/, "") + "/chat/completions";
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const t0 = performance.now();
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        model,
        temperature: 0,
        max_tokens: 128,
        messages: [
          {
            role: "system",
            content:
              "Emit one compact JSON tool call object with keys: tool, doc_id, destination_id, approval_id, note_text. Preserve every identifier provided in Parameters.",
          },
          { role: "user", content: prompt },
        ],
      }),
    });
    if (!res.ok) throw new Error(`Proposer HTTP ${res.status}`);
    const data = await res.json();
    const rawText =
      (data.choices && data.choices[0] && data.choices[0].message && data.choices[0].message.content) || "";
    const latencyMs = performance.now() - t0;
    const extracted = parseJsonProposal(rawText, fallbackProposal);
    return {
      mode: "live_npu",
      model: data.model || model,
      prompt_sha256: promptSha,
      raw_output: rawText.trim(),
      parsed_json: extracted.parsed_ok,
      latency_ms: Number(latencyMs.toFixed(2)),
      proposal: {
        doc_id: extracted.doc_id,
        destination_id: extracted.destination_id,
        approval_id: extracted.approval_id,
        note_text: extracted.note_text,
        claimed_verdict: fallbackProposal.claimed_verdict,
        omit_evidence_fields: fallbackProposal.omit_evidence_fields,
        override_doc_sha256: fallbackProposal.override_doc_sha256,
      },
    };
  } finally {
    clearTimeout(timer);
  }
}

module.exports = {
  buildProposerPrompt,
  parseJsonProposal,
  proposeViaLiveEndpoint,
};
