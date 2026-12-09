#!/usr/bin/env python3
"""Run TypeSafe AI Jev (System One) clinical trial pass/fail decision classifier.

Evaluates up to four decision pipelines on the same temporal split:
  1. Protein-HINT (GNN alone, from exported signals)
  2. Jev Zero-Shot (trial protocol + drug + mapped protein targets only)
  3. Jev Hybrid Direct (Jev conditioned on trial context + Protein-HINT signals)
  4. Protein-HINT + Jev Calibrated Fusion (blend weight fitted strictly on valid split)

Also produces a confidence-gated triage curve (auto-deciding high-confidence PASS/FAIL
and deferring BORDERLINE_REVIEW trials).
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

from murshid804.evaluation import evaluate_predictions_report
from murshid804.jev_classifier import (
    DEFAULT_JEV_MODEL,
    JevDecisionResult,
    JevTrialClassifier,
    apply_convex_fusion,
    fit_convex_fusion_weight,
)


def load_csv_rows(path: Path, limit: int = 0) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return rows[:limit] if limit > 0 else rows


def load_optional_json(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Jev clinical trial decision classifier.")
    parser.add_argument("--phase", choices=["I", "II", "III"], default="I")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "vendor" / "hint" / "data")
    parser.add_argument(
        "--protein-metadata",
        type=Path,
        default=None,
        help="Path to phase_<PHASE>_protein_metadata.json from build_protein_embeddings.py",
    )
    parser.add_argument(
        "--valid-signals",
        type=Path,
        default=None,
        help="Path to Protein-HINT valid_signals JSON for hybrid mode & fusion fitting.",
    )
    parser.add_argument(
        "--test-signals",
        type=Path,
        default=None,
        help="Path to Protein-HINT test_signals JSON for hybrid mode & fusion evaluation.",
    )
    parser.add_argument(
        "--multiscale-features",
        type=Path,
        default=None,
        help="Optional phase_<PHASE>_multiscale.json from build_multiscale_features.py (auto-detected if present).",
    )
    parser.add_argument("--provider", choices=["typesafe", "openrouter", "local"], default="typesafe")
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Custom endpoint URL (e.g., http://127.0.0.1:8000 for local open-source Kev/Clef).",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_JEV_MODEL)
    parser.add_argument("--modes", nargs="+", choices=["zeroshot", "hybrid"], default=["zeroshot", "hybrid"])
    parser.add_argument("--fusion-objective", choices=["brier", "logloss"], default="brier")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "results" / "jev" / "phase_I")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=0, help="Optional row limit for smoke tests.")
    parser.add_argument("--dry-run", action="store_true", help="Run deterministic offline simulator (no API calls).")
    return parser.parse_args()


def run_split(
    classifier: JevTrialClassifier,
    rows: List[Dict[str, str]],
    protein_meta: Dict[str, Any],
    multiscale_data: Dict[str, Any],
    signals: Dict[str, Any],
    mode: str,
) -> List[JevDecisionResult]:
    results: List[JevDecisionResult] = []
    try:
        from tqdm import tqdm

        iterator = tqdm(rows, desc=f"Jev/Kev ({mode})")
    except ImportError:
        iterator = rows

    for row in iterator:
        nctid = row["nctid"]
        ms_dossier = (multiscale_data.get(nctid) or {}).get("dossier")
        res = classifier.classify_trial(
            trial_row=row,
            protein_meta=protein_meta.get(nctid),
            hint_signal=signals.get(nctid),
            multiscale_dossier=ms_dossier,
            mode=mode,
        )
        results.append(res)
    return results


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    valid_rows = load_csv_rows(args.data_dir / f"phase_{args.phase}_valid.csv", limit=args.limit)
    test_rows = load_csv_rows(args.data_dir / f"phase_{args.phase}_test.csv", limit=args.limit)

    meta_path = args.protein_metadata or (
        PROJECT_DIR / "results" / "protein_cache" / f"phase_{args.phase}_protein_metadata.json"
    )
    ms_path = args.multiscale_features or (
        PROJECT_DIR / "results" / "multiscale_cache" / f"phase_{args.phase}_multiscale.json"
    )
    protein_meta = load_optional_json(meta_path)
    multiscale_data = load_optional_json(ms_path)
    valid_signals = load_optional_json(args.valid_signals)
    test_signals = load_optional_json(args.test_signals)

    classifier = JevTrialClassifier(
        model=args.model,
        provider=args.provider,
        base_url=args.base_url,
        cache_path=args.output_dir / "jev_responses_cache.jsonl",
        dry_run=args.dry_run,
    )

    test_labels = [int(r["label"]) for r in test_rows]
    valid_labels = [int(r["label"]) for r in valid_rows]
    summary_reports: Dict[str, Dict[str, Any]] = {}

    try:
        # 1. Protein-HINT standalone baseline (if signals provided)
        if test_signals:
            test_p_hint = [
                float(test_signals.get(r["nctid"], {}).get("prob_calibrated", 0.5)) for r in test_rows
            ]
            summary_reports["Protein-HINT"] = evaluate_predictions_report(
                phase=args.phase,
                labels=test_labels,
                probs=test_p_hint,
                bootstrap=args.bootstrap,
            )

        # 2. Jev/Kev Zero-Shot (Multiscale)
        if "zeroshot" in args.modes:
            zs_test = run_split(classifier, test_rows, protein_meta, multiscale_data, {}, mode="zeroshot")
            summary_reports["Jev Zero-Shot"] = evaluate_predictions_report(
                phase=args.phase,
                labels=test_labels,
                probs=[r.pass_probability for r in zs_test],
                confidences=[r.decision_confidence for r in zs_test],
                bootstrap=args.bootstrap,
            )
            (args.output_dir / "test_jev_zeroshot.json").write_text(
                json.dumps([r.to_dict() for r in zs_test], indent=2), encoding="utf-8"
            )

        # 3. Jev/Kev Hybrid + Validation-Fitted Calibrated Fusion
        if "hybrid" in args.modes:
            if not test_signals:
                print("Warning: --test-signals not provided; hybrid mode will run without Protein-HINT inputs.")
            hyb_val = run_split(classifier, valid_rows, protein_meta, multiscale_data, valid_signals, mode="hybrid")
            hyb_test = run_split(classifier, test_rows, protein_meta, multiscale_data, test_signals, mode="hybrid")

            summary_reports["Jev Hybrid Direct"] = evaluate_predictions_report(
                phase=args.phase,
                labels=test_labels,
                probs=[r.pass_probability for r in hyb_test],
                confidences=[r.decision_confidence for r in hyb_test],
                bootstrap=args.bootstrap,
            )
            (args.output_dir / "test_jev_hybrid.json").write_text(
                json.dumps([r.to_dict() for r in hyb_test], indent=2), encoding="utf-8"
            )

            if valid_signals and test_signals:
                val_p_hint = [
                    float(valid_signals.get(r["nctid"], {}).get("prob_calibrated", 0.5)) for r in valid_rows
                ]
                val_p_jev = [r.pass_probability for r in hyb_val]
                best_w, val_obj = fit_convex_fusion_weight(
                    valid_labels, val_p_hint, val_p_jev, objective=args.fusion_objective
                )

                test_p_hint = [
                    float(test_signals.get(r["nctid"], {}).get("prob_calibrated", 0.5)) for r in test_rows
                ]
                test_p_jev = [r.pass_probability for r in hyb_test]
                fused_probs = apply_convex_fusion(test_p_hint, test_p_jev, weight_hint=best_w)
                fused_confs = [abs(p - 0.5) * 2.0 for p in fused_probs]

                fused_report = evaluate_predictions_report(
                    phase=args.phase,
                    labels=test_labels,
                    probs=fused_probs,
                    confidences=fused_confs,
                    bootstrap=args.bootstrap,
                )
                fused_report["fusion_weight_protein_hint"] = round(best_w, 4)
                fused_report["fusion_weight_jev"] = round(1.0 - best_w, 4)
                fused_report["validation_objective"] = args.fusion_objective
                fused_report["validation_objective_score"] = round(val_obj, 6)
                summary_reports["Protein-HINT + Jev Fusion"] = fused_report
    finally:
        classifier.close()

    # Write JSON + Markdown comparison table
    report_json = args.output_dir / "jev_comparison_report.json"
    report_json.write_text(json.dumps(summary_reports, indent=2), encoding="utf-8")

    lines = [
        f"# Phase {args.phase} Decision Layer Comparison (Murshid804)",
        "",
        "| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, rep in summary_reports.items():
        m = rep["metrics"]
        lines.append(
            f"| {name} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | "
            f"{m['f1_at_0_5']:.4f} | {m['brier_score']:.4f} | {m['ece']:.4f} |"
        )
    table_md = "\n".join(lines) + "\n"
    (args.output_dir / "jev_comparison_table.md").write_text(table_md, encoding="utf-8")
    print("\n" + table_md)


if __name__ == "__main__":
    main()
