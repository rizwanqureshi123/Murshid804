#!/usr/bin/env python3
"""Experiment 6 (Hour 3-5) — Pre-2014 Training whyStopped Tagging & Blind 50-Trial Spot-Check (Cohen's kappa).

Classifies every non-empty `why_stop` entry in pre-2014 TOP training trials (N = 1,546 across
8,143 training records; 42.8% of training failures) into four mechanism-aligned categories:
  - `toxicity_safety`     -> Scale 1 (PK/ADMET) / Scale 4 (Organ Safety & Essentiality)
  - `efficacy_futility`   -> Scale 2 (Target) / Scale 3 (Pathway) / Scale 5 (Disease Genetics)
  - `operational_accrual` -> Scale 5+ (Protocol / Recruitment / Sponsor / Administrative)
  - `ambiguous`           -> Unclear, non-specific, or unclassifiable stop reason

Supports:
  1. Local OpenAI-compatible vLLM server (e.g., Qwen3-8B at http://127.0.0.1:8000/v1)
  2. Local Ollama endpoint (http://127.0.0.1:11434)
  3. Zero-dependency deterministic rule baseline (`--provider rules`) for instant smoke/cross-check
  4. Automatic generation of a 100% blind 50-trial stratified manual spot-check CSV
     (`spot_check_50_blind.csv`) + key (`spot_check_50_key.json`)
  5. `--score-spot-check <filled_csv>` to compute exact inter-rater agreement, confusion matrix,
     Cohen's kappa with 95% bootstrap CI, Go/No-Go verdict (kappa >= 0.70), and a ready-to-paste
     manuscript sentence.

Usage:
  # Run LLM tagging against local vLLM Qwen3-8B:
  python scripts/exp6_stop_reason_tagging.py \
    --provider openai --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-8B

  # Or score your 50 manually annotated rows:
  python scripts/exp6_stop_reason_tagging.py \
    --score-spot-check results/reviewer_experiments/exp6_stop_reason_tagging/spot_check_50_blind.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_DIR = Path(__file__).resolve().parents[1]
HINT_DIR = PROJECT_DIR / "vendor" / "hint"
sys.path.insert(0, str(PROJECT_DIR / "src"))

VALID_CATEGORIES = (
    "toxicity_safety",
    "efficacy_futility",
    "operational_accrual",
    "ambiguous",
)

CATEGORY_TO_SCALE = {
    "toxicity_safety": "scale1_4_admet_organ_safety",
    "efficacy_futility": "scale2_3_5_target_pathway_genetics",
    "operational_accrual": "scale5p_protocol_recruitment_operational",
    "ambiguous": "unassigned_ambiguous",
}

SYSTEM_PROMPT = """You are a clinical trial biostatistician classifying ClinicalTrials.gov `whyStopped` texts.
Classify the stop reason into EXACTLY ONE of these four labels:
1. "toxicity_safety": stopped due to toxicity, adverse events, side effects, safety concerns, tolerability, DSMB/DMC safety recommendation, or unacceptable risk/benefit driven by safety.
2. "efficacy_futility": stopped due to lack of efficacy, interim futility, failure to meet primary/interim endpoint, inferior effectiveness, or lack of clinical activity/benefit.
3. "operational_accrual": stopped due to slow/poor accrual or enrollment, recruitment difficulties, funding/budget/sponsor/business/strategic decision, drug supply, PI departure, regulatory/administrative logistics, or replaced by another protocol.
4. "ambiguous": unclear, blank, non-specific ("study terminated", "other"), or mixed without a clear primary category.

Return ONLY valid JSON with keys: {"label": "<one of the 4 labels>", "rationale": "<brief <=15 word reason>"}."""


_SAFETY_RE = re.compile(
    r"\b(toxic|toxicity|adverse|safety|tolerab|side effect|dsmb.*safe|dmc.*safe|death|fatal|"
    r"hepatotox|cardiotox|neutropen|myelosuppress|organ|bleeding|hemorrhag|risk.?benefit)\b",
    re.I,
)
_EFFICACY_RE = re.compile(
    r"\b(efficac|futil|ineffect|no benefit|lack of benefit|lack of activity|lack of response|"
    r"no response|interim analysis|did not meet|failed to meet|endpoint|superiority|non.?inferior|"
    r"clinical activity|disease progression|no improvement|insufficient response)\b",
    re.I,
)
_OPERATIONAL_RE = re.compile(
    r"\b(accrual|enroll|recruit|funding|fund|budget|sponsor|business|strategic|commercial|"
    r"portfolio|administrat|logistic|supply|manufactur|shortage|investigator|pi left|relocat|"
    r"covid|pandemic|feasible|feasibility|slow|low number|insufficient patient|lack of patient|"
    r"subject|competing|standard of care|replaced|superseded|regulatory|fda hold|withdrawn prior)\b",
    re.I,
)


def classify_stop_reason_rules(text: str) -> Tuple[str, str]:
    """Deterministic keyword baseline for stop-reason classification."""
    t = (text or "").strip()
    if not t or t.lower() in {"none", "nan", "n/a", "null"}:
        return "ambiguous", "empty stop reason"
    has_saf = bool(_SAFETY_RE.search(t))
    has_eff = bool(_EFFICACY_RE.search(t))
    has_ops = bool(_OPERATIONAL_RE.search(t))
    hits = int(has_saf) + int(has_eff) + int(has_ops)
    if hits == 0:
        return "ambiguous", "no clear mechanism keyword"
    if hits == 1:
        if has_saf:
            return "toxicity_safety", "matched safety/toxicity keyword"
        if has_eff:
            return "efficacy_futility", "matched efficacy/futility keyword"
        return "operational_accrual", "matched accrual/operational/sponsor keyword"
    # Tie-break priority when multiple cues appear: explicit safety > efficacy > operational
    if has_saf and not has_eff:
        return "toxicity_safety", "safety cue alongside operational note"
    if has_eff and not has_saf:
        return "efficacy_futility", "efficacy/futility cue alongside operational note"
    return "ambiguous", "mixed safety and efficacy cues"


def parse_llm_json(raw_text: str) -> Tuple[str, str]:
    """Extract label & rationale from LLM output (handles Qwen3 <think>...</think> tags cleanly)."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.S | re.I).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            lbl = str(obj.get("label", "")).strip().lower()
            rat = str(obj.get("rationale", "")).strip()
            if lbl in VALID_CATEGORIES:
                return lbl, rat
        except Exception:
            pass
    low = cleaned.lower()
    for cat in VALID_CATEGORIES:
        if cat in low:
            return cat, cleaned[:120]
    return "ambiguous", f"unparsed_output: {cleaned[:100]}"


def query_llm_tag(
    why_stop: str,
    provider: str,
    base_url: str,
    model: str,
    api_key: str = "EMPTY",
    timeout: float = 45.0,
) -> Tuple[str, str]:
    user_msg = f"ClinicalTrials.gov whyStopped text:\n{why_stop}\n\nClassify as JSON."
    if provider == "openai":
        url = base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 128,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            # Disable Qwen3 verbose thinking if supported by vLLM/SGLang
            "chat_template_kwargs": {"enable_thinking": False},
        }
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        return parse_llm_json(content)

    if provider == "ollama":
        url = base_url.rstrip("/") + "/api/chat"
        payload = {
            "model": model,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 128},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = (data.get("message") or {}).get("content", "")
        return parse_llm_json(content)

    return classify_stop_reason_rules(why_stop)


def compute_cohens_kappa(y_a: Sequence[str], y_b: Sequence[str], labels: Sequence[str] = VALID_CATEGORIES) -> float:
    """Exact unweighted multi-class Cohen's kappa."""
    n = len(y_a)
    if n == 0:
        return 0.0
    p_o = sum(1 for a, b in zip(y_a, y_b) if a == b) / n
    ca = Counter(y_a)
    cb = Counter(y_b)
    p_e = sum((ca[c] / n) * (cb[c] / n) for c in labels)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def bootstrap_kappa_ci(
    y_a: Sequence[str],
    y_b: Sequence[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(y_a)
    if n < 2:
        k = compute_cohens_kappa(y_a, y_b)
        return k, k
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        vals.append(compute_cohens_kappa([y_a[i] for i in idx], [y_b[i] for i in idx]))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]


def score_spot_check(filled_csv: Path, key_json: Path, output_dir: Path) -> None:
    if not filled_csv.exists():
        raise FileNotFoundError(f"Spot-check CSV not found: {filled_csv}")
    if not key_json.exists():
        raise FileNotFoundError(f"Spot-check key JSON not found: {key_json}")

    key_map = json.loads(key_json.read_text(encoding="utf-8"))
    y_human: List[str] = []
    y_model: List[str] = []
    y_rules: List[str] = []
    disagreements: List[Dict[str, str]] = []

    with filled_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            sid = str(row.get("sample_id", "")).strip()
            h_lbl = str(row.get("human_label", "")).strip().lower()
            if not h_lbl:
                continue
            if h_lbl not in VALID_CATEGORIES:
                raise ValueError(f"Invalid human_label '{h_lbl}' on sample_id={sid}; expected one of {VALID_CATEGORIES}")
            entry = key_map[sid]
            m_lbl = entry["model_label"]
            r_lbl = entry["rule_label"]
            y_human.append(h_lbl)
            y_model.append(m_lbl)
            y_rules.append(r_lbl)
            if h_lbl != m_lbl:
                disagreements.append({
                    "sample_id": sid,
                    "nctid": entry["nctid"],
                    "human_label": h_lbl,
                    "model_label": m_lbl,
                    "why_stop": entry["why_stop"],
                })

    if not y_human:
        raise ValueError("No filled `human_label` rows found in CSV yet.")

    acc = sum(1 for a, b in zip(y_human, y_model) if a == b) / len(y_human)
    kappa = compute_cohens_kappa(y_human, y_model)
    k_lo, k_hi = bootstrap_kappa_ci(y_human, y_model)
    rule_kappa = compute_cohens_kappa(y_human, y_rules)

    # Confusion matrix
    cm = {h: {m: 0 for m in VALID_CATEGORIES} for h in VALID_CATEGORIES}
    for h, m in zip(y_human, y_model):
        cm[h][m] += 1

    # Load full coverage stats if available
    summary_path = output_dir / "exp6_stop_reason_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    cov_pct = summary.get("pct_of_all_pre2014_train", 19.0)
    fail_pct = summary.get("pct_of_pre2014_train_failures", 42.8)
    n_tot = summary.get("total_nonempty_records", 1546)

    verdict = "PASS_ADD_1_SENTENCE_TO_DISCUSSION" if kappa >= 0.70 else "BELOW_0_70_KEEP_V1_AS_IS"
    manuscript_sentence = (
        f"In a preliminary audit of pre-2014 TOP training records, structured stop-reason labels "
        f"(toxicity/safety, efficacy/futility, operational/accrual or ambiguous) were available for "
        f"{cov_pct:.1f}% of training records ({fail_pct:.1f}% of training failures; n = {n_tot:,}), "
        f"with blinded inter-rater agreement against manual review on a stratified 50-trial sample of "
        f"{100.0 * acc:.1f}% (Cohen's kappa = {kappa:.2f}, 95% CI {k_lo:.2f}–{k_hi:.2f})."
    )

    report = {
        "n_annotated": len(y_human),
        "agreement_accuracy": round(acc, 4),
        "cohens_kappa": round(kappa, 4),
        "kappa_bootstrap_95_ci": [round(k_lo, 4), round(k_hi, 4)],
        "rule_baseline_kappa_vs_human": round(rule_kappa, 4),
        "confusion_matrix_human_rows_model_cols": cm,
        "verdict": verdict,
        "ready_manuscript_sentence": manuscript_sentence,
        "disagreements": disagreements,
    }
    out_json = output_dir / "spot_check_kappa_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== Spot-Check Inter-Rater Validation (n={len(y_human)}) ===")
    print(f"Agreement: {100.0 * acc:.1f}% | Cohen's kappa = {kappa:.4f} [95% CI: {k_lo:.4f}, {k_hi:.4f}]")
    print(f"Rule baseline kappa vs human: {rule_kappa:.4f}")
    print(f"Verdict: {verdict}")
    print(f"\nReady-to-paste manuscript sentence:\n  {manuscript_sentence}")
    print(f"\nSaved full report: {out_json}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp 6: Pre-2014 why_stop LLM tagging + 50-sample spot-check.")
    parser.add_argument("--data-dir", type=Path, default=HINT_DIR / "data")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "results" / "reviewer_experiments" / "exp6_stop_reason_tagging",
    )
    parser.add_argument("--provider", choices=["openai", "ollama", "rules"], default="openai")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--spot-check-n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--score-spot-check",
        type=Path,
        default=None,
        help="Path to filled spot_check_50_blind.csv to compute Cohen's kappa and verdict.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.score_spot_check is not None:
        score_spot_check(
            filled_csv=args.score_spot_check,
            key_json=args.output_dir / "spot_check_50_key.json",
            output_dir=args.output_dir,
        )
        return

    # 1. Collect all pre-2014 training records with non-empty why_stop
    all_records: List[Dict[str, Any]] = []
    total_train_rows = 0
    total_train_failures = 0
    unique_texts: Dict[str, str] = {}

    for ph in ("I", "II", "III"):
        with (args.data_dir / f"phase_{ph}_train.csv").open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if str(row.get("label", "")).strip() not in {"0", "1"}:
                    continue
                total_train_rows += 1
                lbl = int(row["label"])
                if lbl == 0:
                    total_train_failures += 1
                ws = (row.get("why_stop") or "").strip()
                if ws and ws.lower() not in {"none", "nan", "n/a", "null"}:
                    nid = row["nctid"]
                    all_records.append({"phase": ph, "nctid": nid, "label": lbl, "why_stop": ws})
                    unique_texts[nid] = ws

    # 2. Load resumable cache
    cache_path = args.output_dir / f"why_stop_tags_{args.provider}.jsonl"
    cached: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                cached[rec["nctid"]] = rec
            except Exception:
                pass

    todo = [(nid, txt) for nid, txt in unique_texts.items() if nid not in cached]
    print(
        f"Pre-2014 why_stop inventory: {len(all_records):,} records ({len(unique_texts):,} unique NCT IDs) "
        f"| cached={len(cached):,}, remaining={len(todo):,} | provider={args.provider} ({args.model})"
    )

    with cache_path.open("a", encoding="utf-8") as out_fh:
        for i, (nid, txt) in enumerate(todo, 1):
            rule_lbl, rule_rat = classify_stop_reason_rules(txt)
            if args.provider == "rules":
                m_lbl, m_rat = rule_lbl, rule_rat
            else:
                try:
                    m_lbl, m_rat = query_llm_tag(txt, args.provider, args.base_url, args.model, api_key=args.api_key)
                except Exception as exc:
                    print(f"  [WARN] {nid} LLM call failed ({exc}); falling back to ambiguous.")
                    m_lbl, m_rat = "ambiguous", f"error: {exc}"
            rec = {
                "nctid": nid,
                "why_stop": txt,
                "model_label": m_lbl,
                "model_rationale": m_rat,
                "mapped_scale": CATEGORY_TO_SCALE[m_lbl],
                "rule_label": rule_lbl,
                "rule_rationale": rule_rat,
            }
            cached[nid] = rec
            out_fh.write(json.dumps(rec) + "\n")
            if i % 100 == 0 or i == len(todo):
                out_fh.flush()
                print(f"  Tagged {i}/{len(todo)} unique stop reasons...")

    # 3. Aggregate distribution & LLM-vs-Rule agreement
    by_phase_counts: Dict[str, Dict[str, int]] = {ph: Counter() for ph in ("I", "II", "III")}
    all_model_lbls, all_rule_lbls = [], []
    enriched_rows = []
    for r in all_records:
        c = cached[r["nctid"]]
        by_phase_counts[r["phase"]][c["model_label"]] += 1
        all_model_lbls.append(c["model_label"])
        all_rule_lbls.append(c["rule_label"])
        enriched_rows.append({**r, **c})

    llm_rule_kappa = compute_cohens_kappa(all_model_lbls, all_rule_lbls)
    llm_rule_acc = sum(1 for a, b in zip(all_model_lbls, all_rule_lbls) if a == b) / max(1, len(all_model_lbls))

    # 4. Generate stratified 50-trial blind manual spot-check CSV
    rng = random.Random(args.seed)
    unique_enriched = []
    seen = set()
    for r in enriched_rows:
        if r["nctid"] not in seen:
            seen.add(r["nctid"])
            unique_enriched.append(r)

    by_cat: Dict[str, List[Dict[str, Any]]] = {cat: [] for cat in VALID_CATEGORIES}
    for r in unique_enriched:
        by_cat[r["model_label"]].append(r)
    for cat in VALID_CATEGORIES:
        rng.shuffle(by_cat[cat])

    # Stratified target allocation across categories (~12-14 each, filling remainder proportionally)
    spot_rows: List[Dict[str, Any]] = []
    target_per_cat = max(1, args.spot_check_n // len(VALID_CATEGORIES))
    used_ncts = set()
    for cat in VALID_CATEGORIES:
        take = by_cat[cat][:target_per_cat]
        for item in take:
            spot_rows.append(item)
            used_ncts.add(item["nctid"])
    leftover = [r for r in unique_enriched if r["nctid"] not in used_ncts]
    rng.shuffle(leftover)
    spot_rows.extend(leftover[: max(0, args.spot_check_n - len(spot_rows))])
    rng.shuffle(spot_rows)

    blind_csv = args.output_dir / "spot_check_50_blind.csv"
    key_json = args.output_dir / "spot_check_50_key.json"
    key_payload: Dict[str, Dict[str, Any]] = {}
    with blind_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sample_id", "nctid", "phase", "why_stop", "human_label", "notes"])
        writer.writeheader()
        for idx, item in enumerate(spot_rows, 1):
            sid = f"SC{idx:03d}"
            writer.writerow({
                "sample_id": sid,
                "nctid": item["nctid"],
                "phase": item["phase"],
                "why_stop": item["why_stop"],
                "human_label": "",
                "notes": "",
            })
            key_payload[sid] = {
                "nctid": item["nctid"],
                "phase": item["phase"],
                "why_stop": item["why_stop"],
                "model_label": item["model_label"],
                "rule_label": item["rule_label"],
            }
    key_json.write_text(json.dumps(key_payload, indent=2), encoding="utf-8")

    summary = {
        "provider": args.provider,
        "model": args.model,
        "total_pre2014_train_records": total_train_rows,
        "total_pre2014_train_failures": total_train_failures,
        "total_nonempty_records": len(all_records),
        "unique_nctids_tagged": len(unique_texts),
        "pct_of_all_pre2014_train": round(100.0 * len(all_records) / max(1, total_train_rows), 2),
        "pct_of_pre2014_train_failures": round(100.0 * sum(1 for r in all_records if r["label"] == 0) / max(1, total_train_failures), 2),
        "overall_category_counts": dict(Counter(all_model_lbls)),
        "by_phase_category_counts": {ph: dict(c) for ph, c in by_phase_counts.items()},
        "llm_vs_rules_agreement": round(llm_rule_acc, 4),
        "llm_vs_rules_cohens_kappa": round(llm_rule_kappa, 4),
        "spot_check_blind_csv": str(blind_csv),
        "spot_check_n": len(spot_rows),
    }
    (args.output_dir / "exp6_stop_reason_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Experiment 6: Pre-2014 Training Stop-Reason Tagging Summary",
        "",
        f"- **Provider / Model:** `{args.provider}` (`{args.model}`)",
        f"- **Coverage:** `{len(all_records):,} / {total_train_rows:,}` pre-2014 training records (**`{summary['pct_of_all_pre2014_train']:.1f}%`** of all train; **`{summary['pct_of_pre2014_train_failures']:.1f}%`** of training failures; `{len(unique_texts):,}` unique NCT IDs).",
        f"- **LLM vs. Deterministic Rules Agreement:** `{100.0 * llm_rule_acc:.1f}%` (Cohen's $\\kappa = {llm_rule_kappa:.4f}$).",
        "",
        "| Category | Mapped Biological Scale | Phase I | Phase II | Phase III | Total |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for cat in VALID_CATEGORIES:
        c1, c2, c3 = by_phase_counts["I"][cat], by_phase_counts["II"][cat], by_phase_counts["III"][cat]
        md.append(f"| `{cat}` | `{CATEGORY_TO_SCALE[cat]}` | {c1} | {c2} | {c3} | **{c1 + c2 + c3}** |")
    md.extend([
        "",
        f"## Next Step: Blind 50-Trial Manual Spot-Check",
        f"Fill the `human_label` column (`toxicity_safety`, `efficacy_futility`, `operational_accrual`, or `ambiguous`) in `{blind_csv}` and run:",
        "```bash",
        f"python scripts/exp6_stop_reason_tagging.py --score-spot-check {blind_csv}",
        "```",
    ])
    (args.output_dir / "exp6_stop_reason_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
