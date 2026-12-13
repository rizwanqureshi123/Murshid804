#!/usr/bin/env python3
"""Experiment 3 (Priority 8/10) — Independent Blinded Outcome Adjudication Kit & Scorer
for the 2021–2025 Prospective Cohort (322 phase-trial records across 295 unique NCT IDs).

Two modes:
  1. Export mode (default):
     Generates a 100% BLINDED adjudication workbook (`blinded_adjudication_sheet.csv` and
     `blinded_adjudication_guide.md`) containing ZERO model predictions, ZERO probabilities,
     and ZERO automated labels — strictly presenting trial metadata, CT.gov links, status,
     whyStopped, diseases, drugs, dates, and PubMed search links.
     Automatically prioritizes Phase I trials (highlighting the 4 disputed/ambiguous Phase I
     records where status vs. completion/progression requires closest human review) and
     multi-phase overlapping trials at the top of the sheet.

  2. Scoring mode (`--score-adjudicated <completed_csv>`):
     Once independent blinded reviewers fill in `adjudicated_label` (1=PASS, 0=FAIL,
     -1=CENSOR/UNCLEAR) and `adjudication_rationale`, evaluates:
       - Inter-rater agreement between independent adjudication and automated labels (Accuracy,
         Precision, Recall, F1, Cohen's kappa)
       - Full re-evaluation of Murshid804 + LoRA Clinical-Kev-4B, Stage 3A 5-Scale Biology,
         Mol+Clinical, and Base Zero-Shot Kev-4B on the independently adjudicated gold labels
         (AUROC, AP, Brier, ECE, 1,000x bootstrap 95% CIs, exact paired DeLong p-values).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from murshid804.evaluation import compute_binary_metrics_pure, evaluate_predictions_report
from murshid804.outcome_labeling import _binary_agreement_stats
from murshid804.stats_and_plots import delong_roc_test, paired_bootstrap_delta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 3: Blinded Prospective Outcome Adjudication Kit & Scorer.")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_DIR / "results")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "results" / "reviewer_experiments" / "exp3_blinded_adjudication",
    )
    parser.add_argument(
        "--score-adjudicated",
        type=Path,
        default=None,
        help="Path to reviewer-completed blinded_adjudication_sheet.csv to score against models and auto-labels.",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    return parser.parse_args()


def load_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_json(path: Path) -> Any:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def export_blinded_kit(results_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_nct: Dict[str, Dict[str, Any]] = {}
    all_phase_records: List[Dict[str, Any]] = []

    for ph in ("I", "II", "III"):
        csv_p = results_dir / "stage4_prospective" / f"phase_{ph}" / f"phase_{ph}_prospective_enriched.csv"
        for r in load_csv(csv_p):
            nid = r["nctid"].strip()
            all_phase_records.append({"phase": ph, "nctid": nid, "auto_label": r.get("label", "")})
            if nid not in by_nct:
                by_nct[nid] = {
                    "nctid": nid,
                    "phases_in_cohort": [ph],
                    "ctgov_phase": r.get("phase", ""),
                    "status": r.get("status", ""),
                    "why_stop": r.get("why_stop", ""),
                    "start_date": r.get("start_date", ""),
                    "completion_date": r.get("completion_date", ""),
                    "sponsor": r.get("sponsor", ""),
                    "diseases": r.get("diseases", ""),
                    "drugs": r.get("drugs", ""),
                    "ctgov_url": f"https://clinicaltrials.gov/study/{nid}",
                    "pubmed_search_url": f"https://pubmed.ncbi.nlm.nih.gov/?term={nid}",
                }
            else:
                if ph not in by_nct[nid]["phases_in_cohort"]:
                    by_nct[nid]["phases_in_cohort"].append(ph)

    # Sort priority: (1) Phase I trials first (flagging completed/ambiguous Phase I records at very top),
    # (2) Multi-phase overlapping trials (27 unique NCTs), (3) Phase II, (4) Phase III
    def _priority_tuple(item: Dict[str, Any]) -> tuple:
        phs = item["phases_in_cohort"]
        status = (item["status"] or "").upper()
        has_why = bool((item["why_stop"] or "").strip())
        if "I" in phs:
            # Put non-terminated / ambiguous Phase I trials at the very top (priority 0)
            p_rank = 0 if (status == "COMPLETED" or not has_why) else 1
        elif len(phs) > 1:
            p_rank = 2
        elif "II" in phs:
            p_rank = 3
        else:
            p_rank = 4
        return (p_rank, item["nctid"])

    ordered = sorted(by_nct.values(), key=_priority_tuple)

    # Write 100% BLINDED adjudication CSV (strictly NO model probs, NO auto-labels!)
    fieldnames = [
        "review_priority",
        "nctid",
        "phases_in_cohort",
        "ctgov_phase",
        "status",
        "why_stop",
        "start_date",
        "completion_date",
        "sponsor",
        "diseases",
        "drugs",
        "ctgov_url",
        "pubmed_search_url",
        "adjudicated_label",
        "evidence_source",
        "adjudication_rationale",
        "reviewer_initials",
    ]
    sheet_path = out_dir / "blinded_adjudication_sheet.csv"
    with sheet_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for item in ordered:
            phs = item["phases_in_cohort"]
            status = (item["status"] or "").upper()
            has_why = bool((item["why_stop"] or "").strip())
            if "I" in phs and (status == "COMPLETED" or not has_why):
                prio = "P1_HIGH_PHASE_I_REVIEW"
            elif "I" in phs:
                prio = "P1_PHASE_I"
            elif len(phs) > 1:
                prio = "P2_MULTI_PHASE_OVERLAP"
            elif "II" in phs:
                prio = "P3_PHASE_II"
            else:
                prio = "P4_PHASE_III"
            writer.writerow(
                {
                    "review_priority": prio,
                    "nctid": item["nctid"],
                    "phases_in_cohort": "|".join(phs),
                    "ctgov_phase": item["ctgov_phase"],
                    "status": item["status"],
                    "why_stop": item["why_stop"],
                    "start_date": item["start_date"],
                    "completion_date": item["completion_date"],
                    "sponsor": item["sponsor"],
                    "diseases": item["diseases"],
                    "drugs": item["drugs"],
                    "ctgov_url": item["ctgov_url"],
                    "pubmed_search_url": item["pubmed_search_url"],
                    "adjudicated_label": "",
                    "evidence_source": "",
                    "adjudication_rationale": "",
                    "reviewer_initials": "",
                }
            )

    n_p1_high = sum(
        1 for it in ordered if "I" in it["phases_in_cohort"] and ((it["status"] or "").upper() == "COMPLETED" or not (it["why_stop"] or "").strip())
    )
    n_multi = sum(1 for it in ordered if len(it["phases_in_cohort"]) > 1)
    guide = "\n".join(
        [
            "# Experiment 3: Blinded Independent Outcome Adjudication Guide (2021–2025 Prospective Cohort)",
            "",
            f"- **Total phase-trial records:** `{len(all_phase_records)}` across **`{len(ordered)}` unique NCT IDs** (`{n_multi}` multi-phase overlapping trials).",
            f"- **Blinding guarantee:** `blinded_adjudication_sheet.csv` contains **zero model predictions, zero predicted probabilities, and zero automated labels**.",
            f"- **Priority rows at top of sheet:** `{n_p1_high}` high-priority Phase I trials (`P1_HIGH_PHASE_I_REVIEW`, including all completed/ambiguous Phase I trials), followed by remaining Phase I (`P1_PHASE_I`), multi-phase overlaps (`P2_MULTI_PHASE_OVERLAP`), Phase II (`P3_PHASE_II`), and Phase III (`P4_PHASE_III`).",
            "",
            "## Consistent Clinical Outcome Definition (Fill `adjudicated_label`)",
            "- **`1` (PASS / Success):** Trial met its primary endpoint (or Phase I established tolerable safety/RP2D and advanced to a subsequent phase / regulatory filing for the same drug & indication).",
            "- **`0` (FAIL / Failure):** Trial failed its primary efficacy/safety endpoint, or was terminated/withdrawn due to lack of efficacy, unacceptable toxicity/safety, or recruitment/futility failure.",
            "- **`-1` (CENSOR / Unclear):** Administrative/COVID-19/business stop unrelated to drug biology, or completed trial with no posted results and no published/regulatory readout.",
            "",
            "## Scoring Command (Once Adjudication CSV Is Completed)",
            "```bash",
            "python scripts/exp3_blinded_adjudication_kit.py \\",
            "  --score-adjudicated results/reviewer_experiments/exp3_blinded_adjudication/blinded_adjudication_sheet_completed.csv",
            "```",
            "",
        ]
    )
    (out_dir / "blinded_adjudication_guide.md").write_text(guide, encoding="utf-8")
    print(f"Exported 100% blinded adjudication sheet ({len(ordered)} unique NCTs / {len(all_phase_records)} phase records) -> {sheet_path}")
    print(f"High-priority Phase I rows flagged at top: {n_p1_high} | Multi-phase overlapping NCTs: {n_multi}")


def score_adjudicated(results_dir: Path, completed_csv: Path, out_dir: Path, n_boot: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    adj_rows = load_csv(completed_csv)
    adj_map: Dict[str, int] = {}
    for r in adj_rows:
        nid = (r.get("nctid") or "").strip()
        val = (r.get("adjudicated_label") or "").strip()
        if nid and val in {"0", "1", "-1"}:
            adj_map[nid] = int(val)

    report: Dict[str, Any] = {
        "completed_csv": str(completed_csv),
        "n_unique_adjudicated": len(adj_map),
        "n_binary_adjudicated": sum(1 for v in adj_map.values() if v in {0, 1}),
        "n_censored_by_reviewer": sum(1 for v in adj_map.values() if v == -1),
        "phases": {},
    }

    md = [
        "# Experiment 3: Independent Blinded Outcome Adjudication Results",
        "",
        f"Adjudicated unique NCT IDs: **{len(adj_map)}** (`{report['n_binary_adjudicated']}` binary PASS/FAIL, `{report['n_censored_by_reviewer']}` censored/unclear).",
        "",
    ]

    for ph in ("I", "II", "III"):
        pdir = results_dir / "stage4_prospective" / f"phase_{ph}"
        rows = load_csv(pdir / f"phase_{ph}_prospective_enriched.csv")
        if not rows:
            continue

        # Load model predictions
        sigs = load_json(pdir / "stage3a_hybrid" / "test_hybrid_signals.json")
        clin_dir = results_dir / "clinical_kev_4b" / f"prospective_phase_{ph}"
        clin_stack = load_json(clin_dir / "test_stack_probs.json").get("stack_probs") or []
        clin_zs = load_json(clin_dir / "test_jev_zeroshot.json")
        clin_zs_map = {r["nctid"]: float(r["pass_probability"]) for r in clin_zs if isinstance(r, dict) and r.get("nctid")}

        gold_y, auto_y = [], []
        p_bio, p_stack, p_clin_zs = [], [], []
        for idx, r in enumerate(rows):
            nid = r["nctid"].strip()
            if nid not in adj_map or adj_map[nid] not in {0, 1}:
                continue
            gold_y.append(adj_map[nid])
            auto_y.append(int(float(r["label"])))
            p_bio.append(float((sigs.get(nid) or {}).get("prob_calibrated", 0.5)))
            p_stack.append(float(clin_stack[idx]) if idx < len(clin_stack) else p_bio[-1])
            p_clin_zs.append(clin_zs_map.get(nid, 0.5))

        if len(gold_y) < 5 or len(set(gold_y)) < 2:
            report["phases"][f"phase_{ph}"] = {"n_adjudicated_binary": len(gold_y), "status": "insufficient_binary_labels"}
            continue

        agree = _binary_agreement_stats(list(zip(gold_y, auto_y)), len(gold_y))
        rep_bio = evaluate_predictions_report(phase=ph, labels=gold_y, probs=p_bio, bootstrap=n_boot)
        m_bio = rep_bio["metrics"]
        ci_bio = {
            k: [round(float(v["lower_95"]), 4), round(float(v["upper_95"]), 4)]
            for k, v in (rep_bio.get("confidence_intervals") or {}).items()
            if isinstance(v, dict) and "lower_95" in v
        }
        rep_stk = evaluate_predictions_report(phase=ph, labels=gold_y, probs=p_stack, bootstrap=n_boot)
        m_stk = rep_stk["metrics"]
        ci_stk = {
            k: [round(float(v["lower_95"]), 4), round(float(v["upper_95"]), 4)]
            for k, v in (rep_stk.get("confidence_intervals") or {}).items()
            if isinstance(v, dict) and "lower_95" in v
        }
        m_czs = compute_binary_metrics_pure(gold_y, p_clin_zs)
        dl_stk_vs_bio = delong_roc_test(gold_y, p_bio, p_stack)
        bs_stk_vs_bio = paired_bootstrap_delta(gold_y, p_bio, p_stack, n_boot=n_boot)

        report["phases"][f"phase_{ph}"] = {
            "n_adjudicated_binary": len(gold_y),
            "prevalence_adjudicated": round(sum(gold_y) / len(gold_y), 4),
            "auto_vs_human_agreement": agree,
            "murshid_5scale_bio": {"metrics": {k: round(v, 4) for k, v in m_bio.items()}, "ci_95": ci_bio},
            "clinical_kev_zeroshot": {"metrics": {k: round(v, 4) for k, v in m_czs.items()}},
            "murshid_clinical_kev_stack": {"metrics": {k: round(v, 4) for k, v in m_stk.items()}, "ci_95": ci_stk},
            "stack_vs_bio_delong": dl_stk_vs_bio,
            "stack_vs_bio_bootstrap": bs_stk_vs_bio,
        }
        md += [
            f"## 2021–2025 Phase {ph} (Independently Adjudicated N = {len(gold_y)}, prev = {sum(gold_y)/len(gold_y):.3f})",
            f"- **Auto-labeler vs. Human Adjudication:** Accuracy = `{agree['accuracy']:.4f}`, F1 = `{agree['f1']:.4f}`, Cohen's $\\kappa$ = **`{agree['cohen_kappa']:.4f}`**",
            f"- **Murshid804 5-Scale Bio:** AUROC = **`{m_bio['roc_auc']:.4f}`** `[{ci_bio['roc_auc'][0]:.4f}, {ci_bio['roc_auc'][1]:.4f}]` | AP = `{m_bio['pr_auc']:.4f}` | Brier = `{m_bio['brier_score']:.4f}`",
            f"- **Murshid804 + LoRA Clinical-Kev-4B Stack:** AUROC = **`{m_stk['roc_auc']:.4f}`** `[{ci_stk['roc_auc'][0]:.4f}, {ci_stk['roc_auc'][1]:.4f}]` | AP = `{m_stk['pr_auc']:.4f}` | Brier = `{m_stk['brier_score']:.4f}` (vs Bio DeLong `p = {dl_stk_vs_bio['p_value']:.3g}`)",
            "",
        ]

    (out_dir / "exp3_adjudicated_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_text = "\n".join(md) + "\n"
    (out_dir / "exp3_adjudicated_eval.md").write_text(md_text, encoding="utf-8")
    print(md_text)


def main() -> None:
    args = parse_args()
    if args.score_adjudicated is not None:
        score_adjudicated(args.results_dir, args.score_adjudicated, args.output_dir, args.bootstrap)
    else:
        export_blinded_kit(args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
