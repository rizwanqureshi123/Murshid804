#!/usr/bin/env python3
"""Experiment 1 (Priority 10/10) — Corrected Calibration & Stacking Excluding 106 Cross-Phase Exposed Validation IDs.

Because LoRA Clinical-Kev-4B was trained on the pooled pre-2014 training sets across
Phases I, II, and III (8,143 rows), 106 multi-phase validation trials (42 in Phase I,
51 in Phase II, 13 in Phase III) appeared in *another* phase's LoRA training split
(while test overlap remains strictly 0 across all 3,427 test trials).

This script:
  1. Identifies the exact 106 cross-phase-exposed validation NCT IDs.
  2. Recovers per-trial validation predictions & 5 decomposed LLM scale scores directly
     from the existing Clinical-Kev-4B cache (`jev_responses_cache.jsonl`) and Stage 3A
     `valid_hybrid_signals.json` (zero GPU inference required).
  3. Excludes the 106 exposed validation trial IDs and refits Platt calibration, convex
     fusion, and the 5-scale L2 meta-stacker strictly on the remaining clean validation
     records (75 Ph I, 395 Ph II, 331 Ph III).
  4. Evaluates both Original and Corrected pipelines on the unchanged held-out test sets,
     reporting AUROC, Average Precision (PR-AUC), Brier score, 10-bin ECE, 1,000x
     bootstrap 95% CIs, and exact paired DeLong p-values.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from murshid804.evaluation import (
    compute_triage_curve,
    evaluate_predictions_report,
)
from murshid804.jev_classifier import (
    apply_convex_fusion,
    build_trial_state,
    compute_state_hash,
    fit_convex_fusion_weight,
)
from murshid804.protocol_enrichment import build_prestart_protocol_text
from murshid804.stats_and_plots import delong_roc_test, paired_bootstrap_delta

SCALE_KEYS = (
    "scale1_molecular_pk",
    "scale2_target_protein",
    "scale3_pathway_network",
    "scale4_organ_safety",
    "scale5_clinical_genetics",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 1: Corrected Calibration & Stacking.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "vendor" / "hint" / "data")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_DIR / "results")
    parser.add_argument(
        "--kev-subdir",
        type=str,
        default="clinical_kev_4b",
        help="Subdirectory under results/ containing phase_<P>/jev_responses_cache.jsonl and test_jev_hybrid.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "results" / "reviewer_experiments" / "exp1_corrected_calibration_stacking",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    return parser.parse_args()


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_json(path: Path) -> Any:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_cache_records(cache_path: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Load jev_responses_cache.jsonl indexed both by exact (nctid, mode, state_hash) and latest (nctid, mode)."""
    by_exact: Dict[str, Dict[str, Any]] = {}
    by_nct_mode: Dict[str, Dict[str, Any]] = {}
    if not cache_path.exists():
        return by_exact, by_nct_mode
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            nid = str(rec.get("nctid", ""))
            mode = str(rec.get("mode", ""))
            sh = str(rec.get("state_hash", ""))
            if nid and mode:
                by_exact[f"{nid}::{mode}::{sh}"] = rec
                by_nct_mode[f"{nid}::{mode}"] = rec
    return by_exact, by_nct_mode


def recover_validation_kev_records(
    valid_rows: List[Dict[str, str]],
    valid_signals: Dict[str, Any],
    protein_meta: Dict[str, Any],
    multiscale_data: Dict[str, Any],
    protocol_cache: Dict[str, Any],
    kev_dir: Path,
) -> Tuple[List[Optional[Dict[str, Any]]], Dict[str, int]]:
    """Recover per-trial validation Clinical-Kev-4B hybrid outputs from cache or val_jev_hybrid.json."""
    val_json = kev_dir / "val_jev_hybrid.json"
    if val_json.exists():
        items = load_json(val_json)
        mp = {r["nctid"]: r for r in items if isinstance(r, dict) and r.get("nctid")}
        recs = [mp.get(r["nctid"]) for r in valid_rows]
        return recs, {"source": 1, "exact_hash": sum(x is not None for x in recs), "fallback_nct": 0, "missing": sum(x is None for x in recs)}

    by_exact, by_nct_mode = load_cache_records(kev_dir / "jev_responses_cache.jsonl")
    recs: List[Optional[Dict[str, Any]]] = []
    n_exact, n_fallback, n_missing = 0, 0, 0

    for row in valid_rows:
        nid = row["nctid"]
        ms_dos = (multiscale_data.get(nid) or {}).get("dossier")
        prec = protocol_cache.get(nid) if protocol_cache else None
        proto_txt = build_prestart_protocol_text(prec) if prec else None
        state = build_trial_state(
            trial_row=row,
            protein_meta=protein_meta.get(nid),
            hint_signal=valid_signals.get(nid),
            multiscale_dossier=ms_dos,
            protocol_text=proto_txt or None,
        )
        sh = compute_state_hash(state)
        rec = by_exact.get(f"{nid}::hybrid::{sh}")
        if rec is not None:
            n_exact += 1
            recs.append(rec)
        else:
            rec_fb = by_nct_mode.get(f"{nid}::hybrid")
            if rec_fb is not None:
                n_fallback += 1
                recs.append(rec_fb)
            else:
                n_missing += 1
                recs.append(None)

    return recs, {"exact_hash": n_exact, "fallback_nct": n_fallback, "missing": n_missing}


def fit_and_eval_stack(
    val_labels: List[int],
    val_p_hint: List[float],
    val_kev_recs: List[Dict[str, Any]],
    test_labels: List[int],
    test_p_hint: List[float],
    test_kev_recs: List[Dict[str, Any]],
    c_reg: float = 0.1,
    n_boot: int = 1000,
) -> Dict[str, Any]:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    val_p_kev = [float(r["pass_probability"]) for r in val_kev_recs]
    test_p_kev = [float(r["pass_probability"]) for r in test_kev_recs]

    # Step A: Platt calibration strictly on provided validation subset
    platt = LogisticRegression(C=0.5, max_iter=500)
    platt.fit(np.array(val_p_kev).reshape(-1, 1), np.array(val_labels))
    val_p_kev_cal = platt.predict_proba(np.array(val_p_kev).reshape(-1, 1))[:, 1].tolist()
    test_p_kev_cal = platt.predict_proba(np.array(test_p_kev).reshape(-1, 1))[:, 1].tolist()

    # Step B: Convex fusion strictly on provided validation subset
    best_w, val_obj = fit_convex_fusion_weight(val_labels, val_p_hint, val_p_kev_cal, objective="brier")
    fused_probs = apply_convex_fusion(test_p_hint, test_p_kev_cal, weight_hint=best_w)

    # Step C: 5-Scale L2 logistic meta-stacker strictly on provided validation subset
    def _meta_rows(p_h: List[float], p_k: List[float], recs: List[Dict[str, Any]]) -> Any:
        mat = []
        for ph, pk, r in zip(p_h, p_k, recs):
            sc = r.get("multiscale_scores") or {}
            mat.append([ph, pk, float(r.get("feasibility_score", 0.5))] + [float(sc.get(k, 0.5)) for k in SCALE_KEYS])
        return np.array(mat, dtype=float)

    X_va = _meta_rows(val_p_hint, val_p_kev_cal, val_kev_recs)
    X_te = _meta_rows(test_p_hint, test_p_kev_cal, test_kev_recs)

    meta = make_pipeline(StandardScaler(), LogisticRegression(C=c_reg, max_iter=1000))
    meta.fit(X_va, np.array(val_labels))
    stack_probs = meta.predict_proba(X_te)[:, 1].tolist()
    stack_confs = [abs(p - 0.5) * 2.0 for p in stack_probs]

    # Metrics + 1,000x bootstrap 95% CIs (including AUROC, AP, Brier, ECE)
    def _pack(probs: List[float]) -> Dict[str, Any]:
        rep = evaluate_predictions_report(phase="X", labels=test_labels, probs=probs, bootstrap=n_boot)
        raw_ci = rep.get("confidence_intervals") or {}
        ci = {
            k: [round(float(v["lower_95"]), 4), round(float(v["upper_95"]), 4)]
            for k, v in raw_ci.items()
            if isinstance(v, dict) and "lower_95" in v
        }
        return {
            "metrics": {k: round(float(v), 4) for k, v in rep["metrics"].items()},
            "bootstrap_ci_95": ci,
        }

    return {
        "n_valid_used": len(val_labels),
        "c_reg": c_reg,
        "platt_coef": round(float(platt.coef_[0][0]), 4),
        "platt_intercept": round(float(platt.intercept_[0]), 4),
        "fusion_weight_hint": round(float(best_w), 4),
        "fusion_weight_kev": round(float(1.0 - best_w), 4),
        "stack_feature_coefs": {
            name: round(float(val), 4)
            for name, val in zip(
                ["p_hint", "p_kev_cal", "feasibility"] + list(SCALE_KEYS),
                meta.named_steps["logisticregression"].coef_[0].tolist(),
            )
        },
        "platt_calibrated_kev": _pack(test_p_kev_cal),
        "convex_fusion": _pack(fused_probs),
        "stack_5scale": _pack(stack_probs),
        "triage_curve": compute_triage_curve(test_labels, stack_probs, stack_confs),
        "stack_probs": [round(float(x), 6) for x in stack_probs],
        "platt_probs": [round(float(x), 6) for x in test_p_kev_cal],
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build exact union of pre-2014 LoRA training NCT IDs across all 3 phases
    train_by_phase: Dict[str, set[str]] = {}
    for ph in ("I", "II", "III"):
        train_by_phase[ph] = {r["nctid"] for r in load_csv(args.data_dir / f"phase_{ph}_train.csv")}
    all_train_ncts = train_by_phase["I"] | train_by_phase["II"] | train_by_phase["III"]

    protocol_cache = load_json(args.results_dir / "protocol_cache" / "ctgov_v2_protocol_cache.json")
    exposed_manifest: Dict[str, List[str]] = {}
    full_report: Dict[str, Any] = {
        "experiment": "Experiment 1 — Corrected Calibration & Stacking (Excluding 106 Cross-Phase Exposed Validation IDs)",
        "bootstrap_resamples": args.bootstrap,
        "phases": {},
    }

    md_lines: List[str] = [
        "# Experiment 1: Corrected Calibration & Stacking (Excluding 106 Cross-Phase Exposed Validation IDs)",
        "",
        "Refits Platt calibration, convex fusion, and the 5-scale L2 meta-stacker strictly on validation trials with **zero overlap** against *any* phase's pre-2014 LoRA training set, then evaluates on the unchanged held-out test cohorts (`N = 3,427`, `0` test overlap).",
        "",
    ]

    for ph in ("I", "II", "III"):
        valid_rows = [
            r for r in load_csv(args.data_dir / f"phase_{ph}_valid.csv") if str(r.get("label", "")).strip() in {"0", "1"}
        ]
        test_rows = [
            r for r in load_csv(args.data_dir / f"phase_{ph}_test.csv") if str(r.get("label", "")).strip() in {"0", "1"}
        ]
        exposed_ids = sorted([r["nctid"] for r in valid_rows if r["nctid"] in all_train_ncts])
        test_overlap = sorted([r["nctid"] for r in test_rows if r["nctid"] in all_train_ncts])
        exposed_manifest[f"phase_{ph}"] = exposed_ids

        hyb_dir = args.results_dir / "multiscale_hybrid" / f"phase_{ph}"
        kev_dir = args.results_dir / args.kev_subdir / f"phase_{ph}"
        base_dir = args.results_dir / "kev_local" / f"phase_{ph}"

        valid_signals = load_json(hyb_dir / "valid_hybrid_signals.json")
        test_signals = load_json(hyb_dir / "test_hybrid_signals.json")
        protein_meta = load_json(args.results_dir / "protein_cache" / f"phase_{ph}_protein_metadata.json")
        ms_data = load_json(args.results_dir / "multiscale_cache" / f"phase_{ph}_multiscale.json")

        test_kev_list = load_json(kev_dir / "test_jev_hybrid.json")
        test_kev_map = {r["nctid"]: r for r in test_kev_list if isinstance(r, dict) and r.get("nctid")}
        base_zs_list = load_json(base_dir / "test_jev_zeroshot.json")
        base_zs_map = {r["nctid"]: float(r["pass_probability"]) for r in base_zs_list if isinstance(r, dict) and r.get("nctid")}

        val_kev_recs, recovery_stats = recover_validation_kev_records(
            valid_rows, valid_signals, protein_meta, ms_data, protocol_cache, kev_dir
        )

        if recovery_stats["missing"] > 0 or not valid_signals:
            print(
                f"[Phase {ph}] Missing data for refit: valid_signals={bool(valid_signals)}, "
                f"val_kev_recovery={recovery_stats}. Run this script on Pop!_OS where "
                f"valid_hybrid_signals.json and jev_responses_cache.jsonl live."
            )
            full_report["phases"][f"phase_{ph}"] = {
                "status": "missing_validation_cache",
                "n_valid_total": len(valid_rows),
                "n_valid_exposed": len(exposed_ids),
                "n_valid_clean": len(valid_rows) - len(exposed_ids),
                "n_test_overlap": len(test_overlap),
                "recovery_stats": recovery_stats,
            }
            continue

        test_labels = [int(r["label"]) for r in test_rows]
        test_p_hint = [float(test_signals[r["nctid"]]["prob_calibrated"]) for r in test_rows]
        test_kev_recs = [test_kev_map[r["nctid"]] for r in test_rows]
        base_zs_probs = [base_zs_map.get(r["nctid"], 0.5) for r in test_rows]

        # Build Original (all valid) vs Corrected (clean valid excluding exposed_ids)
        exposed_set = set(exposed_ids)
        orig_idx = list(range(len(valid_rows)))
        clean_idx = [i for i, r in enumerate(valid_rows) if r["nctid"] not in exposed_set]

        def _subset(idxs: List[int]) -> Tuple[List[int], List[float], List[Dict[str, Any]]]:
            ys = [int(valid_rows[i]["label"]) for i in idxs]
            ph_p = [float(valid_signals[valid_rows[i]["nctid"]]["prob_calibrated"]) for i in idxs]
            kr = [val_kev_recs[i] for i in idxs]
            return ys, ph_p, kr

        va_y_orig, va_h_orig, va_k_orig = _subset(orig_idx)
        va_y_clean, va_h_clean, va_k_clean = _subset(clean_idx)

        res_orig = fit_and_eval_stack(
            va_y_orig, va_h_orig, va_k_orig, test_labels, test_p_hint, test_kev_recs, c_reg=0.1, n_boot=args.bootstrap
        )
        res_clean = fit_and_eval_stack(
            va_y_clean, va_h_clean, va_k_clean, test_labels, test_p_hint, test_kev_recs, c_reg=0.1, n_boot=args.bootstrap
        )

        # C-regularization sensitivity on clean valid
        c_sweep = {}
        for c_val in (0.01, 0.05, 0.1, 0.5, 1.0):
            rc = fit_and_eval_stack(
                va_y_clean, va_h_clean, va_k_clean, test_labels, test_p_hint, test_kev_recs, c_reg=c_val, n_boot=200
            )
            c_sweep[str(c_val)] = rc["stack_5scale"]["metrics"]

        # Exact paired DeLong comparisons on unchanged test set
        p_orig = res_orig["stack_probs"]
        p_clean = res_clean["stack_probs"]
        delong_clean_vs_orig = delong_roc_test(test_labels, p_orig, p_clean)
        boot_clean_vs_orig = paired_bootstrap_delta(test_labels, p_orig, p_clean, n_boot=args.bootstrap)
        delong_clean_vs_hybrid = delong_roc_test(test_labels, test_p_hint, p_clean)
        boot_clean_vs_hybrid = paired_bootstrap_delta(test_labels, test_p_hint, p_clean, n_boot=args.bootstrap)
        delong_clean_vs_base = delong_roc_test(test_labels, base_zs_probs, p_clean)
        boot_clean_vs_base = paired_bootstrap_delta(test_labels, base_zs_probs, p_clean, n_boot=args.bootstrap)

        # Save corrected per-trial stack probabilities for downstream reuse
        (args.output_dir / f"phase_{ph}_corrected_stack_probs.json").write_text(
            json.dumps(
                {
                    "phase": ph,
                    "n_valid_total": len(valid_rows),
                    "n_valid_excluded_cross_phase": len(exposed_ids),
                    "n_valid_clean": len(clean_idx),
                    "n_test_overlap": len(test_overlap),
                    "nctids": [r["nctid"] for r in test_rows],
                    "labels": test_labels,
                    "murshid_hybrid_probs": [round(x, 6) for x in test_p_hint],
                    "original_stack_probs": p_orig,
                    "corrected_stack_probs": p_clean,
                    "corrected_platt_kev_probs": res_clean["platt_probs"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        phase_payload = {
            "status": "ok",
            "n_test": len(test_rows),
            "n_valid_total": len(valid_rows),
            "n_valid_excluded_cross_phase": len(exposed_ids),
            "n_valid_clean": len(clean_idx),
            "n_test_overlap": len(test_overlap),
            "recovery_stats": recovery_stats,
            "original_all_valid": {k: v for k, v in res_orig.items() if not k.endswith("_probs")},
            "corrected_clean_valid": {k: v for k, v in res_clean.items() if not k.endswith("_probs")},
            "c_regularization_sweep_clean": c_sweep,
            "paired_comparisons": {
                "corrected_vs_original_stack": {"delong": delong_clean_vs_orig, "bootstrap": boot_clean_vs_orig},
                "corrected_stack_vs_stage3a_hybrid": {"delong": delong_clean_vs_hybrid, "bootstrap": boot_clean_vs_hybrid},
                "corrected_stack_vs_base_zeroshot_llm": {"delong": delong_clean_vs_base, "bootstrap": boot_clean_vs_base},
            },
        }
        full_report["phases"][f"phase_{ph}"] = phase_payload

        def _fmt_ci(pack: Dict[str, Any], key: str) -> str:
            val = pack["metrics"][key]
            lo, hi = pack["bootstrap_ci_95"][key]
            return f"{val:.4f} [{lo:.4f}, {hi:.4f}]"

        md_lines += [
            f"## Phase {ph} (Test N = {len(test_rows):,}; Valid: {len(valid_rows)} total → **{len(clean_idx)} clean**, {len(exposed_ids)} excluded; Test overlap = {len(test_overlap)})",
            "",
            "| Model / Fit | AUROC [95% CI] | AP / PR-AUC [95% CI] | Brier [95% CI] | ECE [95% CI] |",
            "|---|---:|---:|---:|---:|",
            f"| Original 5-Scale Stack (all {len(valid_rows)} val) | {_fmt_ci(res_orig['stack_5scale'], 'roc_auc')} | {_fmt_ci(res_orig['stack_5scale'], 'pr_auc')} | {_fmt_ci(res_orig['stack_5scale'], 'brier_score')} | {_fmt_ci(res_orig['stack_5scale'], 'ece')} |",
            f"| **Corrected 5-Scale Stack ({len(clean_idx)} clean val)** | **{_fmt_ci(res_clean['stack_5scale'], 'roc_auc')}** | **{_fmt_ci(res_clean['stack_5scale'], 'pr_auc')}** | **{_fmt_ci(res_clean['stack_5scale'], 'brier_score')}** | **{_fmt_ci(res_clean['stack_5scale'], 'ece')}** |",
            f"| Corrected Platt-Calibrated Kev ({len(clean_idx)} clean val) | {_fmt_ci(res_clean['platt_calibrated_kev'], 'roc_auc')} | {_fmt_ci(res_clean['platt_calibrated_kev'], 'pr_auc')} | {_fmt_ci(res_clean['platt_calibrated_kev'], 'brier_score')} | {_fmt_ci(res_clean['platt_calibrated_kev'], 'ece')} |",
            f"| Corrected Convex Fusion ({len(clean_idx)} clean val, w_hint={res_clean['fusion_weight_hint']:.2f}) | {_fmt_ci(res_clean['convex_fusion'], 'roc_auc')} | {_fmt_ci(res_clean['convex_fusion'], 'pr_auc')} | {_fmt_ci(res_clean['convex_fusion'], 'brier_score')} | {_fmt_ci(res_clean['convex_fusion'], 'ece')} |",
            "",
            f"- **Corrected vs. Original Stack:** $\\Delta$AUROC = `{delong_clean_vs_orig['delta_auc']:+.4f}` (`p = {delong_clean_vs_orig['p_value']:.3g}`, `{delong_clean_vs_orig['significance']}`), $\\Delta$Brier = `{boot_clean_vs_orig['brier_score']['delta']:+.4f}`",
            f"- **Corrected Stack vs. Stage 3A Hybrid:** $\\Delta$AUROC = `{delong_clean_vs_hybrid['delta_auc']:+.4f}` (`p = {delong_clean_vs_hybrid['p_value']:.3g}`, `{delong_clean_vs_hybrid['significance']}`), $\\Delta$AP = `{boot_clean_vs_hybrid['pr_auc']['delta']:+.4f}`",
            f"- **Corrected Stack vs. Base Zero-Shot LLM:** $\\Delta$AUROC = `{delong_clean_vs_base['delta_auc']:+.4f}` (`p = {delong_clean_vs_base['p_value']:.3g}`, `{delong_clean_vs_base['significance']}`)",
            "",
        ]

    (args.output_dir / "exposed_validation_nctids.json").write_text(
        json.dumps(
            {
                "total_exposed": sum(len(v) for v in exposed_manifest.values()),
                "by_phase": exposed_manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (args.output_dir / "exp1_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    md_text = "\n".join(md_lines) + "\n"
    (args.output_dir / "exp1_report.md").write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
