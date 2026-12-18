"use strict";
const crypto = require("node:crypto");

function canonicalJson(value) {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return "[" + value.map(canonicalJson).join(",") + "]";
  }
  const keys = Object.keys(value)
    .filter((k) => value[k] !== undefined)
    .sort();
  return "{" + keys.map((k) => JSON.stringify(k) + ":" + canonicalJson(value[k])).join(",") + "}";
}

function sha256Hex(text) {
  return crypto.createHash("sha256").update(text, "utf8").digest("hex");
}

function canonicalSha256(value) {
  return sha256Hex(canonicalJson(value));
}

function normalizeLf(text) {
  return text.replace(/\r\n/g, "\n");
}

function prettyJson(value) {
  return JSON.stringify(value, null, 2) + "\n";
}

module.exports = {
  canonicalJson,
  sha256Hex,
  canonicalSha256,
  normalizeLf,
  prettyJson,
};
