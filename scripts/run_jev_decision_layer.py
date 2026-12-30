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
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=None,
        help="Optional external held-out test CSV (e.g. Stage 4 prospective labeled CSV).",
    )
    parser.add_argument(
        "--seed-cache",
        type=Path,
        default=None,
        help="Optional existing jev_responses_cache.jsonl to pre-seed cache.",
    )
    parser.add_argument(
        "--include-protocol",
        action="store_true",
        help="Include strictly pre-start CT.gov v2 protocol summary in Kev/Jev state (matches Clinical-Kev-4B LoRA training).",
    )
    parser.add_argument(
        "--protocol-mode",
        choices=["full", "immutable", "none"],
        default="full",
        help="Protocol text mode when --include-protocol is set: full (default), immutable (exclude mutable sites/arms/summary), or none.",
    )
    parser.add_argument(
        "--omit-nctid",
        action="store_true",
        help="Omit explicit NCT identifier from Kev/Jev state JSON (Experiment 2 Configs C/D).",
    )
    parser.add_argument(
        "--deidentify",
        action="store_true",
        help="Mask NCT ID, drug names, sponsor name, trial title, and brief summary in Kev/Jev dossiers (Experiment 8 / Config E).",
    )
    parser.add_argument(
        "--mask-targets",
        action="store_true",
        help="When combined with --deidentify, also mask target UniProt/gene/protein names to [TARGET_k] (Config E2).",
    )
    parser.add_argument(
        "--exclude-cross-phase-train",
        action="store_true",
        help="Exclude any validation NCT ID appearing in another phase's pre-2014 training CSV when fitting calibration/stacking (Experiment 1).",
    )
    parser.add_argument(
        "--protocol-cache",
        type=Path,
        default=None,
        help="Optional ctgov_v2_protocol_cache.json path (defaults to results/protocol_cache/ctgov_v2_protocol_cache.json).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run deterministic offline simulator (no API calls).")
    return parser.parse_args()


def run_split(
    classifier: JevTrialClassifier,
    rows: List[Dict[str, str]],
    protein_meta: Dict[str, Any],
    multiscale_data: Dict[str, Any],
    signals: Dict[str, Any],
    mode: str,
    protocol_cache: Optional[Dict[str, Any]] = None,
    protocol_mode: str = "full",
    omit_nctid: bool = False,
    deidentify: bool = False,
    mask_targets: bool = False,
) -> List[JevDecisionResult]:
    from murshid804.protocol_enrichment import build_prestart_protocol_text

    results: List[JevDecisionResult] = []
    try:
        from tqdm import tqdm

        iterator = tqdm(rows, desc=f"Jev/Kev ({mode})")
    except ImportError:
        iterator = rows

    for row in iterator:
        nctid = row["nctid"]
        ms_dossier = (multiscale_data.get(nctid) or {}).get("dossier")
        proto_text = None
        prec = (protocol_cache or {}).get(nctid)
        sponsor_name = str((prec or {}).get("lead_sponsor") or row.get("sponsor") or "")
        if protocol_cache and protocol_mode != "none" and prec:
            proto_text = build_prestart_protocol_text(
                prec,
                strict_immutable_only=(protocol_mode == "immutable"),
                deidentify=deidentify,
            ) or None
        res = classifier.classify_trial(
            trial_row=row,
            protein_meta=protein_meta.get(nctid),
            hint_signal=signals.get(nctid),
            multiscale_dossier=ms_dossier,
            mode=mode,
            protocol_text=proto_text,
            omit_nctid=omit_nctid,
            deidentify=deidentify,
            mask_targets=mask_targets,
            sponsor_name=sponsor_name,
        )
        results.append(res)
    return results


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    valid_rows = [
        r
        for r in load_csv_rows(args.data_dir / f"phase_{args.phase}_valid.csv", limit=args.limit)
        if str(r.get("label", "")).strip() in {"0", "1"}
    ]
    if args.exclude_cross_phase_train:
        all_train_ncts = set()
        for ph_tr in ("I", "II", "III"):
            tr_p = args.data_dir / f"phase_{ph_tr}_train.csv"
            if tr_p.exists():
                all_train_ncts.update(r["nctid"] for r in load_csv_rows(tr_p))
        n_before = len(valid_rows)
        valid_rows = [r for r in valid_rows if r["nctid"] not in all_train_ncts]
        print(
            f"Strict cross-phase validation filter: {n_before} -> {len(valid_rows)} clean valid trials "
            f"({n_before - len(valid_rows)} cross-phase exposed IDs excluded)."
        )

    test_csv_path = args.test_csv or (args.data_dir / f"phase_{args.phase}_test.csv")
    test_rows = [
        r
        for r in load_csv_rows(test_csv_path, limit=args.limit)
        if str(r.get("label", "")).strip() in {"0", "1"}
    ]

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

    protocol_cache: Dict[str, Any] = {}
    if (args.include_protocol or args.protocol_cache is not None) and args.protocol_mode != "none":
        pcache_path = args.protocol_cache or (
            PROJECT_DIR / "results" / "protocol_cache" / "ctgov_v2_protocol_cache.json"
        )
        protocol_cache = load_optional_json(pcache_path)
        if protocol_cache:
            print(f"Loaded pre-start protocol context ({args.protocol_mode}) for Kev/Jev states: {len(protocol_cache):,} trials")

    cache_path = args.output_dir / "jev_responses_cache.jsonl"
    if args.seed_cache and args.seed_cache.exists() and not cache_path.exists():
        cache_path.write_text(args.seed_cache.read_text(encoding="utf-8"), encoding="utf-8")

    classifier = JevTrialClassifier(
        model=args.model,
        provider=args.provider,
        base_url=args.base_url,
        cache_path=cache_path,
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
            zs_test = run_split(
                classifier,
                test_rows,
                protein_meta,
                multiscale_data,
                {},
                mode="zeroshot",
                protocol_cache=protocol_cache,
                protocol_mode=args.protocol_mode,
                omit_nctid=args.omit_nctid,
                deidentify=args.deidentify,
                mask_targets=args.mask_targets,
            )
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
            hyb_val = run_split(
                classifier,
                valid_rows,
                protein_meta,
                multiscale_data,
                valid_signals,
                mode="hybrid",
                protocol_cache=protocol_cache,
                protocol_mode=args.protocol_mode,
                omit_nctid=args.omit_nctid,
                deidentify=args.deidentify,
                mask_targets=args.mask_targets,
            )
            hyb_test = run_split(
                classifier,
                test_rows,
                protein_meta,
                multiscale_data,
                test_signals,
                mode="hybrid",
                protocol_cache=protocol_cache,
                protocol_mode=args.protocol_mode,
                omit_nctid=args.omit_nctid,
                deidentify=args.deidentify,
                mask_targets=args.mask_targets,
            )

            summary_reports["Jev Hybrid Direct"] = evaluate_predictions_report(
                phase=args.phase,
                labels=test_labels,
                probs=[r.pass_probability for r in hyb_test],
                confidences=[r.decision_confidence for r in hyb_test],
                bootstrap=args.bootstrap,
            )
            (args.output_dir / "val_jev_hybrid.json").write_text(
                json.dumps([r.to_dict() for r in hyb_val], indent=2), encoding="utf-8"
            )
            (args.output_dir / "test_jev_hybrid.json").write_text(
                json.dumps([r.to_dict() for r in hyb_test], indent=2), encoding="utf-8"
            )

            if valid_signals and test_signals:
                val_p_hint = [
                    float(valid_signals.get(r["nctid"], {}).get("prob_calibrated", 0.5)) for r in valid_rows
                ]
                val_p_jev = [r.pass_probability for r in hyb_val]
                test_p_hint = [
                    float(test_signals.get(r["nctid"], {}).get("prob_calibrated", 0.5)) for r in test_rows
                ]
                test_p_jev = [r.pass_probability for r in hyb_test]

                # Step A: Platt-calibrate Jev/Kev on validation split before fusion (prevents raw Brier bias from zeroing Kev weight)
                val_p_jev_cal = val_p_jev
                test_p_jev_cal = test_p_jev
                try:
                    import numpy as np
                    from sklearn.linear_model import LogisticRegression

                    if len(set(valid_labels)) > 1:
                        platt = LogisticRegression(C=0.5, max_iter=500)
                        platt.fit(np.array(val_p_jev).reshape(-1, 1), np.array(valid_labels))
                        val_p_jev_cal = platt.predict_proba(np.array(val_p_jev).reshape(-1, 1))[:, 1].tolist()
                        test_p_jev_cal = platt.predict_proba(np.array(test_p_jev).reshape(-1, 1))[:, 1].tolist()

                        cal_rep = evaluate_predictions_report(
                            phase=args.phase,
                            labels=test_labels,
                            probs=test_p_jev_cal,
                            confidences=[abs(p - 0.5) * 2.0 for p in test_p_jev_cal],
                            bootstrap=args.bootstrap,
                        )
                        summary_reports["Jev/Kev Hybrid (Platt-Calibrated)"] = cal_rep
                except ImportError:
                    pass

                best_w, val_obj = fit_convex_fusion_weight(
                    valid_labels, val_p_hint, val_p_jev_cal, objective=args.fusion_objective
                )
                fused_probs = apply_convex_fusion(test_p_hint, test_p_jev_cal, weight_hint=best_w)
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
                summary_reports["Murshid804 + Calibrated Kev Fusion"] = fused_report

                # Step B: Multiscale Meta-Stacker (p_hint + p_kev_cal + 5 biological scale scores, fitted strictly on valid)
                try:
                    import numpy as np
                    from sklearn.linear_model import LogisticRegression
                    from sklearn.pipeline import make_pipeline
                    from sklearn.preprocessing import StandardScaler

                    scale_keys = (
                        "scale1_molecular_pk",
                        "scale2_target_protein",
                        "scale3_pathway_network",
                        "scale4_organ_safety",
                        "scale5_clinical_genetics",
                    )

                    def _meta_rows(p_h, p_k, res_list):
                        mat = []
                        for ph, pk, res in zip(p_h, p_k, res_list):
                            sc = res.multiscale_scores or {}
                            mat.append([ph, pk, res.feasibility_score] + [float(sc.get(k, 0.5)) for k in scale_keys])
                        return np.array(mat, dtype=float)

                    if len(set(valid_labels)) > 1:
                        X_va_m = _meta_rows(val_p_hint, val_p_jev_cal, hyb_val)
                        X_te_m = _meta_rows(test_p_hint, test_p_jev_cal, hyb_test)
                        meta_clf = make_pipeline(
                            StandardScaler(),
                            LogisticRegression(C=0.1, max_iter=1000),
                        )
                        meta_clf.fit(X_va_m, np.array(valid_labels))
                        meta_probs = meta_clf.predict_proba(X_te_m)[:, 1].tolist()
                        meta_confs = [abs(p - 0.5) * 2.0 for p in meta_probs]
                        summary_reports["Murshid804 + 5-Scale Kev Stack"] = evaluate_predictions_report(
                            phase=args.phase,
                            labels=test_labels,
                            probs=meta_probs,
                            confidences=meta_confs,
                            bootstrap=args.bootstrap,
                        )
                        (args.output_dir / "test_stack_probs.json").write_text(
                            json.dumps(
                                {
                                    "nctids": [r["nctid"] for r in test_rows],
                                    "labels": test_labels,
                                    "murshid_probs": [round(float(x), 6) for x in test_p_hint],
                                    "kev_hybrid_probs": [round(float(x), 6) for x in test_p_jev_cal],
                                    "stack_probs": [round(float(x), 6) for x in meta_probs],
                                },
                                indent=2,
                            ),
                            encoding="utf-8",
                        )
                except ImportError:
                    pass
    finally:
        classifier.close()

    # Write JSON + Markdown comparison table (+ triage & primary failure scale summary)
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

    # Append fusion weights & triage curve if present
    fused_rep = summary_reports.get("Murshid804 + Calibrated Kev Fusion")
    if fused_rep:
        lines.extend(
            [
                "",
                f"Validation-fitted fusion weights: `Murshid804={fused_rep['fusion_weight_protein_hint']:.2f}`, "
                f"`Calibrated Kev={fused_rep['fusion_weight_jev']:.2f}`",
                "",
                "## Confidence-Gated Triage Curve (Auto-Decide vs. Defer Borderline Trials)",
                "",
                "| Conf >= tau | Coverage | Auto-Decided | Deferred | Accuracy | F1 | Brier |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in fused_rep.get("triage_curve") or []:
            acc = "—" if row["accuracy"] is None else f"{row['accuracy']:.4f}"
            f1v = "—" if row["f1"] is None else f"{row['f1']:.4f}"
            br = "—" if row["brier_score"] is None else f"{row['brier_score']:.4f}"
            lines.append(
                f"| {row['confidence_threshold']:.1f} | {row['coverage']*100:.1f}% | "
                f"{row['auto_decided_trials']} | {row['deferred_trials']} | {acc} | {f1v} | {br} |"
            )

    # Append primary biological risk scale distribution from hybrid Kev outputs
    hyb_path = args.output_dir / "test_jev_hybrid.json"
    if hyb_path.exists():
        hyb_items = json.loads(hyb_path.read_text(encoding="utf-8"))
        from collections import Counter

        dec_counts = Counter(item["decision"] for item in hyb_items)
        risk_counts = Counter(item["primary_risk"] for item in hyb_items)
        lines.extend(["", "## Kev Decision & Primary Biological Failure-Scale Attribution", ""])
        lines.append("- Decisions: " + ", ".join(f"`{k}`: {v}" for k, v in dec_counts.most_common()))
        lines.append("- Primary Risk Scales: " + ", ".join(f"`{k}`: {v}" for k, v in risk_counts.most_common()))

    table_md = "\n".join(lines) + "\n"
    (args.output_dir / "jev_comparison_table.md").write_text(table_md, encoding="utf-8")
    print("\n" + table_md)


if __name__ == "__main__":
    main()
