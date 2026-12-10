#!/usr/bin/env python3
"""Murshid804 Dual-Process (System 1 + System 2) Clinical Trial Copilot — CLI & Web UI.

Combines Murshid804's calibrated System 1 multiscale predictions + Kev-4B/Clinical-Kev-4B
5-scale risk attribution with a grounded System 2 natural-language reasoning & Q&A interface.

Usage examples:
  # 1. Single-trial grounded mechanistic report (CLI)
  python scripts/murshid804_copilot.py --nctid NCT02488525

  # 2. Ask a specific question with local Ollama LLM (e.g. qwen2.5:7b)
  python scripts/murshid804_copilot.py --nctid NCT02488525 --backend ollama --model qwen2.5:7b \
      --question "Why did Murshid804 flag this cardiovascular trial as high failure risk?"

  # 3. Interactive terminal chat session
  python scripts/murshid804_copilot.py --nctid NCT02305381 --interactive

  # 4. Launch sleek zero-dependency interactive web interface on http://127.0.0.1:8080
  python scripts/murshid804_copilot.py --serve --port 8080
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from murshid804.reasoning_interface import MurshidReasoningClient, TrialDossierStore


WEB_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Murshid804 — Dual-Process Clinical Trial Copilot</title>
<style>
  :root {
    --bg: #0b1020; --panel: #131b31; --panel2: #1a2442; --border: #26345c;
    --text: #e8eefc; --muted: #9aa8cc; --accent: #4cc9f0; --pass: #2ec4b6;
    --warn: #f4a261; --fail: #e76f51;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--text); display: grid; grid-template-columns: 330px 1fr; height: 100vh; }
  aside { background: var(--panel); border-right: 1px solid var(--border); display: flex; flex-direction: column; overflow: hidden; }
  .brand { padding: 16px; border-bottom: 1px solid var(--border); }
  .brand h1 { margin: 0 0 4px; font-size: 18px; letter-spacing: 0.3px; }
  .brand p { margin: 0; font-size: 12px; color: var(--muted); }
  .search-box { padding: 12px 16px; display: flex; gap: 8px; border-bottom: 1px solid var(--border); }
  input, select, button { font: inherit; border-radius: 8px; border: 1px solid var(--border); background: var(--panel2); color: var(--text); padding: 8px 10px; }
  input { flex: 1; min-width: 0; }
  button { background: #1d4ed8; border-color: #2563eb; cursor: pointer; font-weight: 600; }
  button:hover { background: #2563eb; }
  .trial-list { flex: 1; overflow-y: auto; padding: 8px; }
  .trial-item { padding: 10px 12px; border-radius: 10px; margin-bottom: 6px; cursor: pointer; border: 1px solid transparent; background: rgba(255,255,255,0.02); }
  .trial-item:hover, .trial-item.active { border-color: var(--accent); background: var(--panel2); }
  .row-top { display: flex; justify-content: space-between; align-items: center; font-weight: 600; font-size: 13px; }
  .row-sub { font-size: 11px; color: var(--muted); margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .badge { font-size: 10px; padding: 2px 7px; border-radius: 999px; font-weight: 700; }
  .b-pass { background: rgba(46,196,182,0.2); color: var(--pass); }
  .b-fail { background: rgba(231,111,81,0.2); color: var(--fail); }
  .b-rev  { background: rgba(244,162,97,0.2); color: var(--warn); }
  main { display: flex; flex-direction: column; overflow: hidden; }
  .topbar { padding: 14px 22px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; gap: 12px; background: var(--panel); }
  .content { flex: 1; overflow-y: auto; padding: 20px 24px; display: grid; gap: 16px; grid-template-columns: 1fr 1.15fr; align-content: start; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; }
  .card h2 { margin: 0 0 12px; font-size: 14px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--accent); }
  .metric-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 12px; }
  .metric { background: var(--panel2); border-radius: 10px; padding: 10px; }
  .metric .k { font-size: 11px; color: var(--muted); }
  .metric .v { font-size: 20px; font-weight: 700; margin-top: 2px; }
  .bar-row { margin: 8px 0; }
  .bar-lbl { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px; }
  .bar-track { height: 8px; border-radius: 6px; background: #0e1529; overflow: hidden; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, #4cc9f0, #2ec4b6); }
  .kv { font-size: 13px; line-height: 1.55; color: #d5def5; }
  .kv b { color: #fff; }
  .chat-box { display: flex; flex-direction: column; height: 560px; }
  .chat-log { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; padding-right: 4px; }
  .msg { padding: 12px 14px; border-radius: 12px; font-size: 13px; line-height: 1.55; white-space: pre-wrap; }
  .msg.user { background: #1e3a8a; align-self: flex-end; max-width: 85%; }
  .msg.assistant { background: var(--panel2); border: 1px solid var(--border); }
  .chat-input { display: flex; gap: 8px; margin-top: 12px; }
  .pill-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .pill { font-size: 11px; padding: 4px 9px; border-radius: 999px; background: var(--panel2); border: 1px solid var(--border); cursor: pointer; color: var(--muted); }
  .pill:hover { border-color: var(--accent); color: var(--text); }
  @media (max-width: 1050px) { .content { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<aside>
  <div class="brand">
    <h1>Murshid804 Copilot</h1>
    <p>System 1 Calibrated Predictor + System 2 Grounded LLM</p>
  </div>
  <div class="search-box">
    <input id="q" placeholder="NCT ID, drug, gene (GLP1R, EDNRA)..." />
    <select id="phaseFilter">
      <option value="">All</option>
      <option value="I">Ph I</option>
      <option value="II">Ph II</option>
      <option value="III">Ph III</option>
    </select>
  </div>
  <div id="trialList" class="trial-list"></div>
</aside>
<main>
  <div class="topbar">
    <div id="headerTitle" style="font-weight:700;font-size:15px;">Select a clinical trial to inspect System 1 + System 2 reasoning</div>
    <div style="display:flex;gap:8px;align-items:center;font-size:12px;">
      <span id="backendStatus" style="color:var(--muted);">Backend: auto</span>
    </div>
  </div>
  <div class="content">
    <div class="card">
      <h2>System 1 — Calibrated Prediction &amp; 5-Scale Biology</h2>
      <div id="s1Panel" class="kv">Click any trial on the left (try searching <b>NCT02488525</b> or <b>NCT02305381</b>).</div>
    </div>
    <div class="card chat-box">
      <h2>System 2 — Grounded Mechanistic Reasoning &amp; Q&amp;A</h2>
      <div id="chatLog" class="chat-log"></div>
      <div class="pill-row">
        <span class="pill" onclick="askPreset('Why did Murshid804 assign this pass probability and primary risk scale?')">Why this risk score?</span>
        <span class="pill" onclick="askPreset('What are the main target safety liabilities and genetic evidence signals?')">Safety &amp; genetics</span>
        <span class="pill" onclick="askPreset('How could this protocol be redesigned to reduce clinical attrition risk?')">How to de-risk?</span>
        <span class="pill" onclick="askPreset('Compare the prediction against the actual historical outcome.')">Check outcome</span>
      </div>
      <div class="chat-input">
        <input id="questionInput" placeholder="Ask a follow-up question grounded in this trial's 5-scale biology..." />
        <button onclick="sendQuestion()">Ask</button>
      </div>
    </div>
  </div>
</main>
<script>
let currentNct = null;
let chatHistory = [];

function esc(s) {
  return String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function badgeClass(triage) {
  if (triage === 'AUTO_PASS') return 'b-pass';
  if (triage === 'AUTO_FAIL') return 'b-fail';
  return 'b-rev';
}

async function loadTrials() {
  const q = encodeURIComponent(document.getElementById('q').value || '');
  const ph = encodeURIComponent(document.getElementById('phaseFilter').value || '');
  const res = await fetch(`/api/trials?q=${q}&phase=${ph}&limit=60`);
  const items = await res.json();
  const list = document.getElementById('trialList');
  list.innerHTML = items.map(it => `
    <div class="trial-item ${it.nctid === currentNct ? 'active' : ''}" onclick="selectTrial('${esc(it.nctid)}')">
      <div class="row-top">
        <span>${esc(it.nctid)} · Ph ${esc(it.phase)}</span>
        <span class="badge ${badgeClass(it.triage_decision)}">${(it.pass_probability*100).toFixed(1)}%</span>
      </div>
      <div class="row-sub">${esc(it.therapeutic_area)} · ${esc((it.targets||[]).join(', ') || 'unmapped')}</div>
      <div class="row-sub">${esc((it.drugs||[]).join(', '))} → ${esc((it.diseases||[]).join(', '))}</div>
    </div>
  `).join('');
  if (!currentNct && items.length) selectTrial(items[0].nctid);
}

async function selectTrial(nctid) {
  currentNct = nctid;
  chatHistory = [];
  document.getElementById('chatLog').innerHTML = '<div class="msg assistant">Generating grounded System 2 mechanistic brief...</div>';
  const res = await fetch(`/api/trial/${encodeURIComponent(nctid)}`);
  const d = await res.json();
  const s1 = d.system1_prediction;
  const bio = d.biological_evidence;
  const proto = d.prestart_protocol;
  document.getElementById('headerTitle').textContent = `${d.nctid} — Phase ${d.phase} · ${d.therapeutic_area}`;

  const scales = s1.kev_multiscale_scores || {};
  const scaleBars = Object.entries(scales).map(([k, v]) => `
    <div class="bar-row">
      <div class="bar-lbl"><span>${esc(k)}</span><span>${Number(v).toFixed(2)}</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.max(2, Math.min(100, Number(v)*100))}%"></div></div>
    </div>
  `).join('');

  const tgts = (bio.scale2_targets || []).map(t => `${t.gene_symbol || t.uniprot_id} (${t.mechanism_of_action || 'mapped'})`).join('; ') || 'Unmapped';
  document.getElementById('s1Panel').innerHTML = `
    <div class="metric-grid">
      <div class="metric"><div class="k">Calibrated P(Pass)</div><div class="v">${(s1.pass_probability*100).toFixed(1)}%</div></div>
      <div class="metric"><div class="k">Triage Decision</div><div class="v" style="font-size:14px;margin-top:6px;">${esc(s1.triage_decision)}</div></div>
      <div class="metric"><div class="k">Confidence</div><div class="v">${s1.confidence.toFixed(2)}</div></div>
    </div>
    <p><b>Primary Failure Scale (${esc(s1.kev_model)}):</b> ${esc(s1.kev_primary_risk_label)}</p>
    <p><b>Drugs:</b> ${esc((d.drugs||[]).join(', '))}<br/><b>Diseases:</b> ${esc((d.diseases||[]).join(', '))}</p>
    <p><b>Scale 2 Targets:</b> ${esc(tgts)}</p>
    <p><b>Scale 3 Pathways / PPI:</b> ${esc(bio.scale3_pathway_count)} Reactome pathways · STRING degree ${esc(bio.scale3_ppi_degree)}</p>
    <p><b>Scale 4 Organ Safety:</b> ${esc(bio.scale4_safety_liability_count)} liabilities · gnomAD LoF o/e: ${esc(bio.scale4_gnomad_lof_oe ?? 'N/A')}</p>
    <p><b>Scale 5 Genetics:</b> Match ${Number(bio.scale5_genetic_disease_match||0).toFixed(2)} (${esc(bio.scale5_matched_disease || 'none')})</p>
    <p><b>Scale 5+ Protocol:</b> ${esc(proto.lead_sponsor || 'N/A')} (${esc(proto.sponsor_class || 'N/A')}) · ${esc(proto.allocation || 'N/A')} / ${esc(proto.masking || 'N/A')} · ${esc(proto.num_locations || 0)} sites</p>
    ${scaleBars ? '<div style="margin-top:12px;"><b>Decomposed 5-Scale Scores</b>' + scaleBars + '</div>' : ''}
  `;

  await askQuestion('');
  loadTrials();
}

async function askQuestion(question) {
  if (!currentNct) return;
  const log = document.getElementById('chatLog');
  if (question) {
    log.innerHTML += `<div class="msg user">${esc(question)}</div>`;
    log.scrollTop = log.scrollHeight;
  }
  const res = await fetch('/api/reason', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({nctid: currentNct, question, history: chatHistory})
  });
  const data = await res.json();
  document.getElementById('backendStatus').textContent = `System 2 Backend: ${data.backend_used}`;
  if (!question) log.innerHTML = '';
  log.innerHTML += `<div class="msg assistant">${esc(data.answer)}</div>`;
  log.scrollTop = log.scrollHeight;
  if (question) chatHistory.push({role: 'user', content: question});
  chatHistory.push({role: 'assistant', content: data.answer});
}

function askPreset(text) {
  document.getElementById('questionInput').value = text;
  sendQuestion();
}

function sendQuestion() {
  const inp = document.getElementById('questionInput');
  const q = inp.value.trim();
  if (!q) return;
  inp.value = '';
  askQuestion(q);
}

document.getElementById('q').addEventListener('input', loadTrials);
document.getElementById('phaseFilter').addEventListener('change', loadTrials);
document.getElementById('questionInput').addEventListener('keydown', e => { if (e.key === 'Enter') sendQuestion(); });
loadTrials();
</script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Murshid804 System 1 + System 2 Clinical Trial Copilot.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "vendor" / "hint" / "data")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_DIR / "results")
    parser.add_argument("--nctid", type=str, default=None, help="Clinical trial NCT ID for CLI report/chat.")
    parser.add_argument("--question", type=str, default=None, help="Specific follow-up question for System 2 LLM.")
    parser.add_argument("--interactive", action="store_true", help="Start interactive CLI Q&A loop.")
    parser.add_argument("--serve", action="store_true", help="Launch local web copilot UI.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--backend",
        choices=["auto", "ollama", "openai", "vllm", "deterministic"],
        default="auto",
        help="System 2 LLM backend (auto tries local Ollama -> OpenAI-compat -> deterministic grounded brief).",
    )
    parser.add_argument("--model", type=str, default=None, help="Optional LLM model name (e.g. qwen2.5:7b).")
    parser.add_argument("--base-url", type=str, default=None, help="Optional Ollama or OpenAI-compatible base URL.")
    return parser.parse_args()


def serve_web(store: TrialDossierStore, client: MurshidReasoningClient, host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in {"/", "/index.html"}:
                body = WEB_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/trials":
                qs = parse_qs(parsed.query)
                q = (qs.get("q") or [""])[0]
                ph = (qs.get("phase") or [""])[0]
                lim = int((qs.get("limit") or ["50"])[0])
                self._send_json(store.search(query=q, phase=ph, limit=lim))
                return
            if parsed.path.startswith("/api/trial/"):
                nid = parsed.path.split("/api/trial/", 1)[1]
                dossier = store.get(nid)
                if dossier is None:
                    self._send_json({"error": f"Trial {nid} not found"}, status=404)
                else:
                    self._send_json(dossier)
                return
            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            if self.path != "/api/reason":
                self._send_json({"error": "Not found"}, status=404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body: Dict[str, Any] = json.loads(self.rfile.read(length).decode("utf-8"))
            dossier = store.get(str(body.get("nctid") or ""))
            if dossier is None:
                self._send_json({"error": "Trial not found"}, status=404)
                return
            result = client.reason(
                dossier,
                question=body.get("question") or None,
                history=body.get("history") or [],
            )
            self._send_json(result)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Murshid804 Dual-Process Copilot running at http://{host}:{port} ({len(store.trials):,} trials loaded)")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


def main() -> None:
    args = parse_args()
    store = TrialDossierStore(args.data_dir, args.results_dir)
    client = MurshidReasoningClient(backend=args.backend, model=args.model, base_url=args.base_url)

    if args.serve:
        serve_web(store, client, args.host, args.port)
        return

    if not args.nctid:
        print(f"Loaded {len(store.trials):,} held-out clinical trials.")
        print("Pass --nctid NCT02488525 for a grounded report, or --serve to open the web copilot.")
        return

    dossier = store.get(args.nctid)
    if dossier is None:
        raise SystemExit(f"Trial {args.nctid} not found in loaded TOP test cohorts.")

    res = client.reason(dossier, question=args.question)
    print(f"[Backend: {res['backend_used']}]\n")
    print(res["answer"])

    if args.interactive:
        history = [{"role": "assistant", "content": res["answer"]}]
        print("\n--- Interactive Murshid804 System 2 Q&A (type 'exit' to quit) ---")
        while True:
            try:
                q = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in {"exit", "quit", "q"}:
                break
            ans = client.reason(dossier, question=q, history=history)
            print(f"\nMurshid804 [{ans['backend_used']}]>\n{ans['answer']}")
            history.append({"role": "user", "content": q})
            history.append({"role": "assistant", "content": ans["answer"]})


if __name__ == "__main__":
    main()
