"""Zero-dependency 100% local web UI for the vrag comparative benchmarking harness."""

from __future__ import annotations

import base64
import binascii
import json
import threading
import time
import uuid
import webbrowser
from collections import Counter
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx

from vrag.chunker import extract_pdf_pages
from vrag.corpus import build_corpus_item_oracle, load_benchmark_corpus
from vrag.evaluator import (
    ComparativeEvaluator,
    _build_pdf_claim_oracle,
    _build_simulation_evaluator,
    baseline_verified_pairs,
    compute_suite_statistics,
    export_summary_json,
    export_telemetry_csv,
)
from vrag.generator import diagnose_ollama
from vrag.models import APPROVED_MODELS, STANDARDIZED_SUMMARIZATION_PROMPT, TrialTelemetry
from vrag.verifier import GroundTruthFn

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _validate_loopback_host(host: str) -> str:
    """Enforce LAW 2: UI server must bind exclusively to a loopback address."""
    if host not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"UI server must bind to a loopback host (127.0.0.1/localhost/::1), got {host!r}."
        )
    return host


def _render_html_page() -> str:
    """Return a self-contained offline HTML/CSS/JS dashboard (zero external CDNs)."""
    default_prompt = json.dumps(STANDARDIZED_SUMMARIZATION_PROMPT)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>vrag — Verification-Driven RAG Benchmark</title>
<style>
  :root {{
    --bg: #0f172a;
    --card: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --good: #22c55e;
    --warn: #f59e0b;
    --bad: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  .container {{ max-width: 1120px; margin: 0 auto; }}
  header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 20px;
  }}
  h1 {{ margin: 0; font-size: 1.5rem; }}
  .subtitle {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
  .badge {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
    background: var(--card);
    border: 1px solid var(--border);
  }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; background: var(--muted); }}
  .dot.online {{ background: var(--good); }}
  .dot.offline {{ background: var(--warn); }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 18px;
  }}
  label {{ display: block; font-weight: 600; margin-bottom: 6px; font-size: 0.9rem; }}
  textarea, select, input[type="file"] {{
    width: 100%;
    padding: 10px 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: #0b1220;
    color: var(--text);
    font-size: 0.95rem;
    margin-bottom: 14px;
  }}
  textarea {{ min-height: 84px; resize: vertical; font-family: inherit; }}
  .row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 720px) {{ .row {{ grid-template-columns: 1fr; }} }}
  .actions {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
  button, .btn-link {{
    background: var(--accent);
    color: #082f49;
    border: none;
    border-radius: 8px;
    padding: 10px 16px;
    font-weight: 700;
    font-size: 0.9rem;
    cursor: pointer;
    text-decoration: none;
    display: inline-block;
  }}
  button:disabled {{ opacity: 0.55; cursor: wait; }}
  .btn-secondary {{
    background: transparent;
    color: var(--text);
    border: 1px solid var(--border);
  }}
  .btn-tab {{
    background: #0b1220;
    color: var(--muted);
    border: 1px solid var(--border);
    padding: 6px 14px;
    font-size: 0.85rem;
  }}
  .btn-tab.active {{
    background: var(--accent);
    color: #082f49;
    border-color: var(--accent);
  }}
  .queue-box {{
    background: #0b1220;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    margin-bottom: 14px;
    font-size: 0.88rem;
  }}
  .chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 10px;
    margin: 4px 6px 4px 0;
  }}
  .chip button {{
    background: transparent;
    color: var(--bad);
    padding: 0 4px;
    font-size: 0.9rem;
  }}
  .status-msg {{ color: var(--muted); font-size: 0.9rem; }}
  .status-msg.err {{ color: var(--bad); }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.88rem; }}
  th, td {{
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }}
  th {{ color: var(--accent); font-weight: 600; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .pill {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 600;
  }}
  .pill.kept {{ background: rgba(34, 197, 94, 0.18); color: #4ade80; }}
  .pill.pruned {{ background: rgba(239, 68, 68, 0.18); color: #f87171; }}
  .pill.src-qasper {{ background: rgba(56, 189, 248, 0.18); color: #38bdf8; }}
  .pill.src-scitldr {{ background: rgba(168, 85, 247, 0.18); color: #c084fc; }}
  .pill.src-scifact {{ background: rgba(34, 197, 94, 0.18); color: #4ade80; }}
  .pill.src-manual {{ background: rgba(245, 158, 11, 0.18); color: #fbbf24; }}
  .group-row td {{
    background: #0b1220;
    padding: 12px 10px 8px 10px;
    border-top: 2px solid var(--border);
    border-bottom: 1px solid var(--border);
    font-weight: 700;
  }}
  .dataset-table td:first-child {{ padding-left: 22px; }}
  .dataset-table tr.group-row td:first-child {{ padding-left: 10px; }}
  details {{ margin-top: 10px; }}
  summary {{ cursor: pointer; font-weight: 600; color: var(--accent); }}
  .hidden {{ display: none; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>vrag — Verification-Driven RAG Benchmark</h1>
      <div class="subtitle">
        100% Local Comparative Harness: Condition A (Base) vs. B1 (Pre-Pruning) vs. B2 (Verified)
      </div>
    </div>
    <div class="badge" id="healthBadge">
      <span class="dot" id="healthDot"></span>
      <span id="healthText">Checking local Ollama...</span>
    </div>
  </header>

  <section class="card">
    <div class="actions" style="margin-bottom: 14px;">
      <button id="loadPresetBtn" type="button">Load Thesis Corpus Preset</button>
      <button id="clearPresetBtn" type="button" class="btn-secondary hidden">
        Remove Preset
      </button>
      <span class="status-msg" id="presetStatus">No preset loaded (manual PDFs only).</span>
    </div>

    <div class="row">
      <div>
        <label for="pdfInput">Add Manual Academic PDF(s)</label>
        <input type="file" id="pdfInput" accept=".pdf,application/pdf" multiple />
      </div>
      <div>
        <label for="sourceFilterSelect">Run Scope (Dataset Filter)</label>
        <select id="sourceFilterSelect">
          <option value="all">All Queued (Preset + Manual)</option>
          <option value="QASPER">QASPER Only</option>
          <option value="SciTLDR">SciTLDR Only</option>
          <option value="SciFact">SciFact Only</option>
          <option value="Manual">Manual PDFs Only</option>
        </select>
      </div>
    </div>

    <div class="queue-box" id="queueBox">
      <strong>Queued Manual PDFs:</strong>
      <span id="manualQueueList" class="status-msg">None added yet.</span>
    </div>

    <div class="row">
      <div>
        <label for="modeSelect">Execution Mode</label>
        <select id="modeSelect">
          <option value="auto">Auto (Live Ollama if online, else Simulation)</option>
          <option value="live">Live Ollama (Real 8B Models)</option>
          <option value="simulation">Deterministic Simulation (Fast Offline)</option>
        </select>
      </div>
      <div style="display:flex; align-items:center; padding-top: 18px;">
        <label style="display:flex; align-items:center; gap:8px; cursor:pointer;">
          <input type="checkbox" id="overridePresetPrompt" />
          Apply custom prompt below to Thesis Corpus Preset items too
        </label>
      </div>
    </div>

    <label for="promptInput">Prompt Query (Shared Across Condition A, B1, and B2)</label>
    <textarea id="promptInput"></textarea>
    <div class="actions">
      <button id="runBtn" type="button">Run Benchmark</button>
      <button id="refreshHealthBtn" type="button" class="btn-secondary">
        Refresh Ollama Status
      </button>
      <a href="/api/export/csv" class="btn-link btn-secondary hidden" id="csvLink">
        Download CSV
      </a>
      <a href="/api/export/json" class="btn-link btn-secondary hidden" id="jsonLink">
        Download JSON
      </a>
      <span class="status-msg" id="statusMsg"></span>
    </div>
  </section>

  <section id="resultsSection" class="hidden">
    <div class="card">
      <div class="actions" style="justify-content: space-between; margin-bottom: 10px;">
        <h2 style="margin:0">Condition A vs. Condition B2 — Statistical Comparison</h2>
        <div class="actions" id="filterTabs"></div>
      </div>
      <div class="subtitle" id="runMeta"></div>
      <table>
        <thead>
          <tr>
            <th>Metric</th>
            <th class="num">Base (A)</th>
            <th class="num">Verified (B2)</th>
            <th class="num">Delta</th>
            <th class="num">Err Red</th>
            <th class="num">t-stat</th>
            <th class="num">p-value</th>
          </tr>
        </thead>
        <tbody id="statsBody"></tbody>
      </table>
    </div>

    <div class="card" id="breakdownCard">
      <h2 style="margin-top:0">
        Combined Dataset Comparison (QASPER, SciTLDR, SciFact — Base vs. Verification-Driven)
      </h2>
      <div class="subtitle">
        Side-by-side breakdown of all benchmark datasets in a single table.
      </div>
      <table class="dataset-table">
        <thead>
          <tr>
            <th>Dataset / Metric</th>
            <th class="num">Base (A)</th>
            <th class="num">Verified (B2)</th>
            <th class="num">Delta</th>
            <th class="num">Err Red</th>
            <th class="num">t-stat</th>
            <th class="num">p-value</th>
          </tr>
        </thead>
        <tbody id="datasetBreakdownBody"></tbody>
      </table>
    </div>

    <div class="card">
      <h2 style="margin-top:0">Per-Trial Telemetry (Condition A, B1, B2)</h2>
      <table>
        <thead>
          <tr>
            <th>Source</th>
            <th>Model</th>
            <th>Mode</th>
            <th class="num">FActScore</th>
            <th class="num">NLI Consist.</th>
            <th class="num">Citation Acc</th>
            <th class="num">Latency</th>
            <th class="num">TP/TN/FP/FN</th>
            <th class="num">RAM (MB)</th>
          </tr>
        </thead>
        <tbody id="trialsBody"></tbody>
      </table>
    </div>

    <div class="card">
      <h2 style="margin-top:0">Generated Summaries &amp; Claim-Level NLI Audit</h2>
      <div id="auditContainer"></div>
    </div>
  </section>
</div>

<script>
const promptEl = document.getElementById("promptInput");
promptEl.value = {default_prompt};

const runBtn = document.getElementById("runBtn");
const statusMsg = document.getElementById("statusMsg");
const healthDot = document.getElementById("healthDot");
const healthText = document.getElementById("healthText");
const loadPresetBtn = document.getElementById("loadPresetBtn");
const clearPresetBtn = document.getElementById("clearPresetBtn");
const presetStatus = document.getElementById("presetStatus");
const pdfInput = document.getElementById("pdfInput");
const manualQueueList = document.getElementById("manualQueueList");

let presetLoaded = false;
let manualFiles = [];
let lastResponseData = null;
let activeResultFilter = "all";

async function refreshHealth() {{
  try {{
    const res = await fetch("/api/health");
    const h = await res.json();
    if (h.ready) {{
      healthDot.className = "dot online";
      healthText.textContent = "Ollama ONLINE (" + h.approved_models.join(", ") + ")";
    }} else if (h.is_online) {{
      healthDot.className = "dot offline";
      healthText.textContent =
        "Ollama ONLINE (Missing: " + h.missing_approved_models.join(", ") + ")";
    }} else {{
      healthDot.className = "dot offline";
      healthText.textContent = "Ollama OFFLINE (Simulation fallback ready)";
    }}
  }} catch (e) {{
    healthDot.className = "dot offline";
    healthText.textContent = "Health check failed";
  }}
}}

function renderManualQueue() {{
  if (manualFiles.length === 0) {{
    manualQueueList.textContent = "None added yet.";
    return;
  }}
  manualQueueList.innerHTML = manualFiles.map((f, idx) => `
    <span class="chip">
      ${{escapeHtml(f.name)}}
      <button type="button" onclick="removeManualFile(${{idx}})" title="Remove">&times;</button>
    </span>
  `).join("");
}}

window.removeManualFile = function(idx) {{
  manualFiles.splice(idx, 1);
  renderManualQueue();
}};

pdfInput.addEventListener("change", () => {{
  for (const file of pdfInput.files) {{
    manualFiles.push(file);
  }}
  pdfInput.value = "";
  renderManualQueue();
}});

loadPresetBtn.addEventListener("click", async () => {{
  loadPresetBtn.disabled = true;
  try {{
    const res = await fetch("/api/corpus/preset");
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Failed to load preset");
    presetLoaded = true;
    clearPresetBtn.classList.remove("hidden");
    const counts = Object.entries(data.source_counts)
      .map(([k, v]) => `${{v}} ${{k}}`)
      .join(", ");
    presetStatus.textContent =
      `Loaded Thesis Corpus Preset (${{data.total_items}} items: ${{counts}}).`;
  }} catch (err) {{
    presetStatus.textContent = "Error: " + err.message;
  }} finally {{
    loadPresetBtn.disabled = false;
  }}
}});

clearPresetBtn.addEventListener("click", () => {{
  presetLoaded = false;
  clearPresetBtn.classList.add("hidden");
  presetStatus.textContent = "No preset loaded (manual PDFs only).";
}});

function fmtVal(val, unit, signed = false) {{
  const sign = signed && val > 0 ? "+" : "";
  return unit === "s" ? sign + val.toFixed(4) + "s" : sign + val.toFixed(2) + "%";
}}

function escapeHtml(str) {{
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}}

function readFileAsBase64(file) {{
  return new Promise((resolve, reject) => {{
    const reader = new FileReader();
    reader.onload = () => {{
      const result = String(reader.result || "");
      const idx = result.indexOf(",");
      resolve(idx >= 0 ? result.slice(idx + 1) : result);
    }};
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  }});
}}

runBtn.addEventListener("click", async () => {{
  if (!presetLoaded && manualFiles.length === 0) {{
    statusMsg.className = "status-msg err";
    statusMsg.textContent = "Load the Thesis Corpus Preset or add at least one PDF first.";
    return;
  }}
  runBtn.disabled = true;
  statusMsg.className = "status-msg";
  statusMsg.textContent =
    "Running sequential 2-model benchmark (this may take a moment in Live mode)...";
  try {{
    const encodedManual = [];
    for (const file of manualFiles) {{
      encodedManual.push({{
        pdf_name: file.name,
        pdf_base64: await readFileAsBase64(file),
      }});
    }}
    const startRes = await fetch("/api/benchmark/start", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{
        include_preset: presetLoaded,
        source_filter: document.getElementById("sourceFilterSelect").value,
        manual_pdfs: encodedManual,
        query: promptEl.value.trim(),
        override_preset_query: document.getElementById("overridePresetPrompt").checked,
        mode: document.getElementById("modeSelect").value,
      }}),
    }});
    const startData = await startRes.json();
    if (!startRes.ok) {{
      throw new Error(startData.error || "Benchmark failed to start");
    }}
    const jobId = startData.job_id;
    const docCount = startData.doc_count || 0;
    let data = null;
    while (true) {{
      await new Promise(resolve => setTimeout(resolve, 1000));
      const statusRes = await fetch(`/api/benchmark/status?job_id=${{encodeURIComponent(jobId)}}`);
      const statusData = await statusRes.json();
      if (!statusRes.ok) {{
        throw new Error(statusData.error || "Failed to check benchmark status");
      }}
      if (statusData.status === "done") {{
        data = statusData.result;
        break;
      }}
      if (statusData.status === "error") {{
        throw new Error(statusData.error || "Benchmark failed");
      }}
      const elapsed = Math.round(statusData.elapsed_seconds || 0);
      statusMsg.textContent =
        `Running sequential 2-model benchmark (${{docCount}} docs, ${{elapsed}}s elapsed)...`;
    }}
    lastResponseData = data;
    activeResultFilter = "all";
    renderResults(data);
    const modeLabel = data.simulation_mode ? "Simulation Mode" : "Live Ollama";
    statusMsg.textContent = `Completed (${{modeLabel}}, ${{data.trials.length}} trials).`;
  }} catch (err) {{
    statusMsg.className = "status-msg err";
    statusMsg.textContent = "Error: " + err.message;
  }} finally {{
    runBtn.disabled = false;
  }}
}});

document.getElementById("refreshHealthBtn").addEventListener("click", refreshHealth);

window.selectFilterTab = function(sourceKey) {{
  activeResultFilter = sourceKey;
  if (lastResponseData) renderResults(lastResponseData);
}};

function renderResults(data) {{
  document.getElementById("resultsSection").classList.remove("hidden");
  document.getElementById("csvLink").classList.remove("hidden");
  document.getElementById("jsonLink").classList.remove("hidden");

  const sources = Object.keys(data.statistical_tests_by_source || {{}});
  const tabs = ["all", ...sources];
  document.getElementById("filterTabs").innerHTML = tabs.map(key => {{
    const label = key === "all" ? "All" : `${{key}} Only`;
    const cls = activeResultFilter === key ? "btn-tab active" : "btn-tab";
    const safeKey = escapeHtml(key);
    return `<button type="button" class="${{cls}}" ` +
      `onclick="selectFilterTab('${{safeKey}}')">${{escapeHtml(label)}}</button>`;
  }}).join("");

  const statsList = activeResultFilter === "all"
    ? data.statistical_tests
    : (data.statistical_tests_by_source[activeResultFilter] || []);

  const filteredTrials = activeResultFilter === "all"
    ? data.trials
    : data.trials.filter(t => t.source === activeResultFilter);

  document.getElementById("runMeta").textContent =
    "Filter: " + (activeResultFilter === "all" ? "All" : activeResultFilter) +
    " | Mode: " + (data.simulation_mode ? "Simulation" : "Live Ollama") +
    " | Trials shown: " + filteredTrials.length;

  const statsBody = document.getElementById("statsBody");
  statsBody.innerHTML = statsList.map(s => {{
    const errSign = s.pct_error_reduction >= 0 ? "+" : "";
    return `
    <tr>
      <td>${{escapeHtml(s.metric_name)}}</td>
      <td class="num">${{fmtVal(s.mean_baseline_a, s.unit)}}</td>
      <td class="num">${{fmtVal(s.mean_verified_b, s.unit)}}</td>
      <td class="num">${{fmtVal(s.mean_delta, s.unit, true)}}</td>
      <td class="num">${{errSign}}${{s.pct_error_reduction.toFixed(1)}}%</td>
      <td class="num">${{s.t_statistic.toFixed(4)}}</td>
      <td class="num">${{s.t_pvalue.toExponential(2)}}</td>
    </tr>
  `;
  }}).join("");

  const breakdownBody = document.getElementById("datasetBreakdownBody");
  const orderedSources = ["QASPER", "SciTLDR", "SciFact", "Manual"].filter(
    k => (data.statistical_tests_by_source || {{}})[k]
  );
  breakdownBody.innerHTML = orderedSources.map(src => {{
    const rows = data.statistical_tests_by_source[src] || [];
    const srcTrials = data.trials.filter(t => t.source === src);
    const pillCls = "src-" + src.toLowerCase();
    const headerRow = `
      <tr class="group-row">
        <td colspan="7">
          <span class="pill ${{pillCls}}">${{escapeHtml(src)}}</span>
          <span class="status-msg" style="margin-left:8px;">
            (${{srcTrials.length}} trials — Base vs. Verification-Driven)
          </span>
        </td>
      </tr>
    `;
    const metricRows = rows.map(s => {{
      const errSign = s.pct_error_reduction >= 0 ? "+" : "";
      return `
      <tr>
        <td>${{escapeHtml(s.metric_name)}}</td>
        <td class="num">${{fmtVal(s.mean_baseline_a, s.unit)}}</td>
        <td class="num">${{fmtVal(s.mean_verified_b, s.unit)}}</td>
        <td class="num">${{fmtVal(s.mean_delta, s.unit, true)}}</td>
        <td class="num">${{errSign}}${{s.pct_error_reduction.toFixed(1)}}%</td>
        <td class="num">${{s.t_statistic.toFixed(4)}}</td>
        <td class="num">${{s.t_pvalue.toExponential(2)}}</td>
      </tr>
      `;
    }}).join("");
    return headerRow + metricRows;
  }}).join("");

  const trialsBody = document.getElementById("trialsBody");
  trialsBody.innerHTML = filteredTrials.map(t => {{
    const cm = t.confusion_matrix;
    const lat = t.latencies;
    const totalLat = lat.t_chunk + lat.t_retrieve + lat.t_generate + lat.t_verify;
    const citAcc = ((t.citation_precision + t.citation_recall) / 2) * 100;
    return `
      <tr>
        <td>${{escapeHtml(t.source || "Manual")}}</td>
        <td>${{escapeHtml(t.model_name)}}</td>
        <td>${{escapeHtml(t.mode)}}</td>
        <td class="num">${{(t.atomic_factscore * 100).toFixed(1)}}%</td>
        <td class="num">${{(t.entailment_consistency * 100).toFixed(1)}}%</td>
        <td class="num">${{citAcc.toFixed(1)}}%</td>
        <td class="num">${{totalLat.toFixed(4)}}s</td>
        <td class="num">${{cm.tp}}/${{cm.tn}}/${{cm.fp}}/${{cm.fn}}</td>
        <td class="num">${{t.peak_ram_mb.toFixed(1)}}</td>
      </tr>
    `;
  }}).join("");

  const auditContainer = document.getElementById("auditContainer");
  auditContainer.innerHTML = filteredTrials.map(t => `
    <details>
      <summary>
        [${{escapeHtml(t.source || "Manual")}}] ${{escapeHtml(t.model_name)}} —
        ${{escapeHtml(t.mode)}} (${{t.claim_audit.length}} claims)
      </summary>
      <p style="white-space: pre-wrap;">${{escapeHtml(t.output_summary)}}</p>
      <table>
        <thead>
          <tr><th>Status</th><th>NLI</th><th>Score</th><th>Claim</th><th>Reason</th></tr>
        </thead>
        <tbody>
          ${{t.claim_audit.map(c => {{
            const pillCls = c.survived ? "kept" : "pruned";
            const pillText = c.survived ? "KEPT" : "PRUNED";
            return `
            <tr>
              <td><span class="pill ${{pillCls}}">${{pillText}}</span></td>
              <td>${{escapeHtml(c.nli_label)}}</td>
              <td class="num">${{Number(c.entailment_score).toFixed(2)}}</td>
              <td>${{escapeHtml(c.sentence)}}</td>
              <td>${{escapeHtml(c.prune_reason || "-")}}</td>
            </tr>
          `;
          }}).join("")}}
        </tbody>
      </table>
    </details>
  `).join("");
}}

refreshHealth();
</script>
</body>
</html>
"""


class _BenchmarkUIState:
    """Thread-safe shared state for sequential benchmark execution and artifact export."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.lock = threading.Lock()
        self.jobs_lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}
        self._corpus_cache: list[Any] | None = None
        self.csv_path = output_dir / "telemetry.csv"
        self.json_path = output_dir / "summary.json"

    def get_corpus(self) -> list[Any]:
        """Return cached curated corpus items so repeated UI requests avoid re-reading 50 PDFs."""
        if self._corpus_cache is None:
            self._corpus_cache = load_benchmark_corpus()
        return self._corpus_cache


def _resolve_ui_simulation_mode(requested_mode: str) -> tuple[bool, str | None]:
    """Resolve whether to use simulation mode based on user selection and Ollama status."""
    if requested_mode == "simulation":
        return True, None
    health = diagnose_ollama()
    if health.is_online and not health.missing_approved_models:
        return False, None
    if requested_mode == "live":
        return False, health.message
    return True, None


def _decode_manual_pdfs(
    body: dict[str, Any],
) -> list[tuple[str, bytes]]:
    """Decode either `manual_pdfs` list or legacy single `pdf_base64` field."""
    raw_list = body.get("manual_pdfs")
    entries: list[dict[str, Any]] = []
    if isinstance(raw_list, list) and raw_list:
        entries = [e for e in raw_list if isinstance(e, dict)]
    elif str(body.get("pdf_base64", "")).strip():
        entries = [
            {
                "pdf_name": body.get("pdf_name") or "uploaded.pdf",
                "pdf_base64": body.get("pdf_base64"),
            }
        ]

    decoded: list[tuple[str, bytes]] = []
    for idx, entry in enumerate(entries, start=1):
        pdf_b64 = str(entry.get("pdf_base64", "")).strip()
        if not pdf_b64:
            raise ValueError(f"Manual PDF #{idx} has empty pdf_base64.")
        try:
            pdf_bytes = base64.b64decode(pdf_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Invalid base64 PDF: {exc}") from exc
        if not pdf_bytes:
            raise ValueError(f"Manual PDF #{idx} is empty.")
        pdf_name = str(entry.get("pdf_name") or f"uploaded_{idx}.pdf")
        decoded.append((pdf_name, pdf_bytes))
    return decoded


def _prepare_benchmark_inputs(
    body: dict[str, Any],
    state: _BenchmarkUIState,
) -> tuple[
    list[tuple[str, bytes, str, GroundTruthFn | None]],
    dict[str, str],
    bool,
]:
    """Validate request payload and assemble sweep documents + simulation mode."""
    manual_pdfs = _decode_manual_pdfs(body)
    include_preset = bool(body.get("include_preset", False))
    source_filter = str(body.get("source_filter") or "all")
    query = str(body.get("query") or "").strip() or STANDARDIZED_SUMMARIZATION_PROMPT
    override_preset = bool(body.get("override_preset_query", False))

    mode = str(body.get("mode") or "auto")
    sim_mode, err_msg = _resolve_ui_simulation_mode(mode)
    if err_msg is not None:
        raise ValueError(err_msg)

    sweep_docs: list[tuple[str, bytes, str, GroundTruthFn | None]] = []
    source_by_doc_id: dict[str, str] = {}

    if include_preset:
        for item in state.get_corpus():
            if source_filter != "all" and item.benchmark_source != source_filter:
                continue
            doc_query = query if override_preset else item.query
            sweep_docs.append(
                (
                    item.item_id,
                    item.pdf_bytes,
                    doc_query,
                    # Lexical oracle only grades the simulator; live runs use the grader.
                    build_corpus_item_oracle(item) if sim_mode else None,
                )
            )
            source_by_doc_id[item.item_id] = item.benchmark_source

    if source_filter in ("all", "Manual"):
        for idx, (pdf_name, pdf_bytes) in enumerate(manual_pdfs, start=1):
            stem = Path(pdf_name).stem or f"manual_{idx}"
            doc_id = stem if stem not in source_by_doc_id else f"{stem}_{idx}"
            oracle = _build_pdf_claim_oracle(extract_pdf_pages(pdf_bytes)) if sim_mode else None
            sweep_docs.append((doc_id, pdf_bytes, query, oracle))
            source_by_doc_id[doc_id] = "Manual"

    if not sweep_docs:
        raise ValueError("No PDFs selected for the chosen dataset filter.")

    return sweep_docs, source_by_doc_id, sim_mode


def _execute_benchmark_sweep(
    state: _BenchmarkUIState,
    sweep_docs: list[tuple[str, bytes, str, GroundTruthFn | None]],
    source_by_doc_id: dict[str, str],
    sim_mode: bool,
) -> dict[str, Any]:
    """Run sequential 2-model sweep under LAW 4 lock and build JSON response payload."""
    with state.lock:
        evaluator = _build_simulation_evaluator() if sim_mode else ComparativeEvaluator()
        with evaluator:
            groups = evaluator.run_sequential_model_sweep(
                documents=sweep_docs,
                models=APPROVED_MODELS,
                top_k=3,
            )
        pairs = baseline_verified_pairs(groups)
        stats = compute_suite_statistics(pairs)
        all_trials = [t for group in groups for t in group]
        export_telemetry_csv(all_trials, state.csv_path)
        export_summary_json(all_trials, stats, state.json_path)

    pairs_by_source: dict[str, list[tuple[TrialTelemetry, TrialTelemetry]]] = {}
    for pair in pairs:
        doc_id = pair[0].trial_id.rsplit("_", 1)[0]
        src = source_by_doc_id.get(doc_id, "Manual")
        pairs_by_source.setdefault(src, []).append(pair)

    stats_by_source: dict[str, list[dict[str, Any]]] = {
        src: [asdict(s) for s in compute_suite_statistics(src_pairs)]
        for src, src_pairs in pairs_by_source.items()
    }

    trial_dicts: list[dict[str, Any]] = []
    for t in all_trials:
        doc_id = t.trial_id.rsplit("_", 1)[0]
        d = asdict(t)
        d["source"] = source_by_doc_id.get(doc_id, "Manual")
        trial_dicts.append(d)

    return {
        "simulation_mode": sim_mode,
        "trials": trial_dicts,
        "statistical_tests": [asdict(s) for s in stats],
        "statistical_tests_by_source": stats_by_source,
    }


def create_ui_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    output_dir: Path | str = "outputs/ui",
) -> ThreadingHTTPServer:
    """Create a local-only HTTP server serving the vrag benchmark UI."""
    validated_host = _validate_loopback_host(host)
    state = _BenchmarkUIState(output_dir=Path(output_dir))
    html_bytes = _render_html_page().encode("utf-8")

    class VragUIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, content_type: str, download_name: str) -> None:
            if not path.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "No benchmark output yet."})
                return
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if self.path == "/api/health":
                health = diagnose_ollama()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "is_online": health.is_online,
                        "ready": health.is_online and not health.missing_approved_models,
                        "base_url": health.base_url,
                        "approved_models": list(APPROVED_MODELS),
                        "installed_models": list(health.installed_models),
                        "missing_approved_models": list(health.missing_approved_models),
                        "message": health.message,
                    },
                )
                return

            if self.path == "/api/corpus/preset":
                items = state.get_corpus()
                counts = dict(Counter(item.benchmark_source for item in items))
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "total_items": len(items),
                        "source_counts": counts,
                        "items": [
                            {
                                "item_id": item.item_id,
                                "pdf_filename": item.pdf_filename,
                                "benchmark_source": item.benchmark_source,
                                "query": item.query,
                            }
                            for item in items
                        ],
                    },
                )
                return

            parsed = urlsplit(self.path)
            if parsed.path == "/api/benchmark/status":
                job_id = (parse_qs(parsed.query).get("job_id") or [""])[0]
                with state.jobs_lock:
                    job = state.jobs.get(job_id)
                    if job is None:
                        self._send_json(
                            HTTPStatus.NOT_FOUND,
                            {"error": f"Unknown benchmark job: {job_id}"},
                        )
                        return
                    snapshot = dict(job)
                started_at = float(snapshot.pop("started_at"))
                snapshot["elapsed_seconds"] = time.perf_counter() - started_at
                self._send_json(HTTPStatus.OK, snapshot)
                return

            if self.path == "/api/export/csv":
                self._send_file(state.csv_path, "text/csv; charset=utf-8", "telemetry.csv")
                return

            if self.path == "/api/export/json":
                self._send_file(state.json_path, "application/json; charset=utf-8", "summary.json")
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path not in ("/api/benchmark", "/api/benchmark/start"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_len)
                body = json.loads(raw_body.decode("utf-8"))
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON body: {exc}"})
                return

            try:
                sweep_docs, source_by_doc_id, sim_mode = _prepare_benchmark_inputs(body, state)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if self.path == "/api/benchmark/start":
                job_id = uuid.uuid4().hex
                with state.jobs_lock:
                    state.jobs[job_id] = {
                        "job_id": job_id,
                        "status": "running",
                        "started_at": time.perf_counter(),
                    }

                def _run_job() -> None:
                    try:
                        result = _execute_benchmark_sweep(
                            state, sweep_docs, source_by_doc_id, sim_mode
                        )
                        with state.jobs_lock:
                            state.jobs[job_id]["status"] = "done"
                            state.jobs[job_id]["result"] = result
                    except Exception as exc:
                        with state.jobs_lock:
                            state.jobs[job_id]["status"] = "error"
                            state.jobs[job_id]["error"] = str(exc)

                threading.Thread(target=_run_job, daemon=True).start()
                self._send_json(
                    HTTPStatus.ACCEPTED,
                    {"job_id": job_id, "status": "running", "doc_count": len(sweep_docs)},
                )
                return

            # LAW 4: Serialize benchmark execution so at most one 8B model is loaded at a time.
            try:
                result = _execute_benchmark_sweep(state, sweep_docs, source_by_doc_id, sim_mode)
            except httpx.TimeoutException as exc:
                self._send_json(
                    HTTPStatus.GATEWAY_TIMEOUT,
                    {"error": f"Ollama request timed out: {exc}"},
                )
                return
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Benchmark execution failed: {exc}"},
                )
                return

            self._send_json(HTTPStatus.OK, result)

    return ThreadingHTTPServer((validated_host, port), VragUIHandler)


def launch_ui(
    host: str = "127.0.0.1",
    port: int = 8000,
    output_dir: Path | str = "outputs/ui",
    open_browser: bool = True,
) -> int:
    """Start the local web UI server and block until interrupted."""
    server = create_ui_server(host=host, port=port, output_dir=output_dir)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"vrag UI running at {url} (Press Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down vrag UI...")
    finally:
        server.shutdown()
        server.server_close()
    return 0
