#!/usr/bin/env python3
"""Generate Nature / npj Digital Medicine statistical significance tables, subgroup audits,
clinical case studies, and 4 publication-ready vector figures (PDF + 300 DPI PNG).

Auto-discovers completed Pop!_OS artifacts under `results/`:
  - `results/multiscale_hybrid/phase_{I,II,III}/`
  - `results/kev_local/phase_{I,II,III}/` (and `results/clinical_kev_4b/phase_{I,II,III}/` if run)
  - `results/stage4_prospective/phase_{I,II,III}/`
  - `results/labeler_audit/phase_I_test_v2/`
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from murshid804.evaluation import compute_binary_metrics_pure, compute_triage_curve
from murshid804.stats_and_plots import (
    delong_roc_test,
    evaluate_therapeutic_area_subgroups,
    extract_clinical_case_studies,
    paired_bootstrap_delta,
    prevalence_normalized_pr_auc,
)

# Published HINT (Fu et al., Patterns 2022) & Reproduced Stock HINT (Pop!_OS) references
PUBLISHED_HINT_ROC = {"I": 0.576, "II": 0.645, "III": 0.723}
REPRO_STOCK_HINT_ROC = {"I": 0.5813, "II": 0.6231, "III": 0.6877}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Murshid804 publication statistics & figures.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "vendor" / "hint" / "data")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_DIR / "results")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "results" / "publication_package")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def load_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as stream:
        return [r for r in csv.DictReader(stream) if str(r.get("label", "")).strip() in {"0", "1"}]


def _get_kev_probs_by_nctid(kev_dir: Path) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, Dict[str, Any]]]:
    """Extract zero-shot, hybrid, and full record maps from a Kev output directory."""
    zs_map: Dict[str, float] = {}
    hyb_map: Dict[str, float] = {}
    rec_map: Dict[str, Dict[str, Any]] = {}
    zs_path = kev_dir / "test_jev_zeroshot.json"
    hyb_path = kev_dir / "test_jev_hybrid.json"
    if zs_path.exists():
        for rec in json.loads(zs_path.read_text(encoding="utf-8")):
            zs_map[rec["nctid"]] = float(rec["pass_probability"])
    if hyb_path.exists():
        for rec in json.loads(hyb_path.read_text(encoding="utf-8")):
            hyb_map[rec["nctid"]] = float(rec["pass_probability"])
            rec_map[rec["nctid"]] = rec
    return zs_map, hyb_map, rec_map


def _calibration_bins(y_true: List[int], probs: List[float], n_bins: int = 8) -> Tuple[List[float], List[float]]:
    pred_means, obs_rates = [], []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == hi)]
        if len(idxs) < 5:
            continue
        pred_means.append(sum(probs[i] for i in idxs) / len(idxs))
        obs_rates.append(sum(y_true[i] for i in idxs) / len(idxs))
    return pred_means, obs_rates


def generate_figures(
    out_dir: Path,
    phase_summaries: Dict[str, Dict[str, Any]],
    prospective_summaries: Dict[str, Dict[str, Any]],
    labeler_audit: Dict[str, Any],
) -> List[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed; skipping figure rendering.")
        return []

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.dpi": 300,
        }
    )

    # Nature colorblind-safe Okabe-Ito palette
    C_GREY = "#7F7F7F"
    C_BLUE = "#0072B2"
    C_TEAL = "#009E73"
    C_ORANGE = "#E69F00"
    C_RED = "#D55E00"
    C_PURPLE = "#CC79A7"

    saved: List[str] = []

    def _save(fig, stem: str) -> None:
        for ext in ("png", "pdf"):
            p = out_dir / f"{stem}.{ext}"
            fig.savefig(p, bbox_inches="tight", dpi=300)
            saved.append(str(p))
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 1: Cross-Phase Performance Progression (Phases I, II, III)
    # ------------------------------------------------------------------
    phases = [p for p in ("I", "II", "III") if p in phase_summaries]
    if phases:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
        x = np.arange(len(phases))
        w = 0.16

        stock_roc = [REPRO_STOCK_HINT_ROC[p] for p in phases]
        pub_roc = [PUBLISHED_HINT_ROC[p] for p in phases]
        v2_roc = [phase_summaries[p].get("v2_roc", 0.0) for p in phases]
        hyb_roc = [phase_summaries[p].get("hybrid_roc", 0.0) for p in phases]
        stk_roc = [phase_summaries[p].get("best_stack_roc", phase_summaries[p].get("hybrid_roc", 0.0)) for p in phases]

        ax1.bar(x - 2 * w, stock_roc, w, label="Stock HINT (Repro)", color=C_GREY, alpha=0.7)
        ax1.bar(x - w, pub_roc, w, label="Published HINT (2022)", color="#A6CEE3")
        ax1.bar(x, v2_roc, w, label="Protein-HINT v2 (ESM-2)", color=C_BLUE)
        ax1.bar(x + w, hyb_roc, w, label="Murshid804 5-Scale Hybrid", color=C_TEAL)
        bars_stk = ax1.bar(x + 2 * w, stk_roc, w, label="Murshid804 + 5-Scale Kev Stack", color=C_RED)
        for rect, val in zip(bars_stk, stk_roc):
            ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels([f"Phase {p}" for p in phases])
        ax1.set_ylim(0.50, 0.82)
        ax1.set_ylabel("Test ROC-AUC")
        ax1.set_title("a | Cross-Phase Discrimination (TOP Benchmark)")
        ax1.legend(loc="upper left", fontsize=8)

        # Panel B: Prevalence-Normalized PR-AUC
        mol_npr = [phase_summaries[p].get("mol_clin_npr", 0.0) for p in phases]
        hyb_npr = [phase_summaries[p].get("hybrid_npr", 0.0) for p in phases]
        stk_npr = [phase_summaries[p].get("best_stack_npr", phase_summaries[p].get("hybrid_npr", 0.0)) for p in phases]

        w2 = 0.24
        ax2.bar(x - w2, mol_npr, w2, label="Mol + Clinical (Scale 1+5)", color=C_GREY)
        ax2.bar(x, hyb_npr, w2, label="Murshid804 5-Scale Hybrid", color=C_TEAL)
        bars_n = ax2.bar(x + w2, stk_npr, w2, label="Murshid804 + 5-Scale Kev Stack", color=C_RED)
        for rect, val in zip(bars_n, stk_npr):
            ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"Phase {p}" for p in phases])
        ax2.set_ylim(0.0, 0.65)
        ax2.set_ylabel("Prevalence-Normalized PR-AUC")
        ax2.set_title("b | Prevalence-Adjusted Gain Over Base Rate")
        ax2.legend(loc="upper left", fontsize=8)

        fig.tight_layout()
        _save(fig, "fig1_cross_phase_progression")

    # ------------------------------------------------------------------
    # Figure 2: Multiscale Biological Ablation + Risk-Scale Attribution
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    if "II" in phase_summaries and phase_summaries["II"].get("scale_ablation_pr"):
        ab_items = phase_summaries["II"]["scale_ablation_pr"]
        labels_ab = [k for k, _ in ab_items]
        vals_ab = [v for _, v in ab_items]
        y_pos = np.arange(len(labels_ab))
        colors_ab = [C_GREY, C_BLUE, "#56B4E9", C_ORANGE, C_TEAL, C_PURPLE, C_RED][: len(labels_ab)]
        ax1.barh(y_pos, vals_ab, color=colors_ab)
        for yp, v in zip(y_pos, vals_ab):
            ax1.text(v + 0.0008, yp, f"{v:.4f}", va="center", fontsize=8.5)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(labels_ab, fontsize=8.5)
        ax1.invert_yaxis()
        ax1.set_xlim(min(vals_ab) - 0.01, max(vals_ab) + 0.015)
        ax1.set_xlabel("Phase II Test PR-AUC")
        ax1.set_title("a | Phase II Multiscale Biological Ablation Ladder")
    else:
        ax1.text(0.5, 0.5, "Phase II ablation data unavailable", ha="center", va="center")

    # Panel B: Cross-phase Kev Primary Risk-Scale Attribution (%)
    risk_phases = [p for p in ("I", "II", "III") if phase_summaries.get(p, {}).get("risk_scale_counts")]
    if risk_phases:
        cats = [
            ("low_risk", "Low Biological Risk", C_TEAL),
            ("scale2_target_engagement", "Scale 2: Target Engagement", C_RED),
            ("scale5_clinical_genetics_recruitment", "Scale 5: Genetics / Protocol", C_ORANGE),
            ("scale4_organ_safety_essentiality", "Scale 4: Organ Safety / LoF", C_PURPLE),
        ]
        xp = np.arange(len(risk_phases))
        bottom = np.zeros(len(risk_phases))
        for key, lbl, col in cats:
            fracs = []
            for p in risk_phases:
                cnts = phase_summaries[p]["risk_scale_counts"]
                tot = max(sum(cnts.values()), 1)
                fracs.append(100.0 * cnts.get(key, 0) / tot)
            ax2.bar(xp, fracs, 0.52, bottom=bottom, label=lbl, color=col)
            bottom += np.array(fracs)
        ax2.set_xticks(xp)
        ax2.set_xticklabels([f"Phase {p}" for p in risk_phases])
        ax2.set_ylim(0, 108)
        ax2.set_ylabel("Share of Held-Out Trials (%)")
        ax2.set_title("b | Kev-4B Primary Biological Failure-Scale Attribution")
        ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    _save(fig, "fig2_multiscale_biology_and_risk_scales")

    # ------------------------------------------------------------------
    # Figure 3: Calibration Curves + Confidence-Gated Clinical Triage
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    phase_colors = {"I": C_BLUE, "II": C_TEAL, "III": C_RED}
    ax1.plot([0, 1], [0, 1], "--", color=C_GREY, lw=1.2, label="Perfect calibration")
    for p in ("I", "II", "III"):
        ps = phase_summaries.get(p) or {}
        if ps.get("cal_pred") and ps.get("cal_obs"):
            ax1.plot(ps["cal_pred"], ps["cal_obs"], "o-", color=phase_colors[p], lw=2, label=f"Phase {p} (ECE={ps.get('best_ece', 0):.3f})")
    ax1.set_xlabel("Mean Predicted Pass Probability")
    ax1.set_ylabel("Observed Trial Success Rate")
    ax1.set_title("a | Calibration (Reliability Diagram)")
    ax1.legend(loc="upper left", fontsize=8.5)

    for p in ("I", "II", "III"):
        ps = phase_summaries.get(p) or {}
        curve = ps.get("triage_curve") or []
        pts = [(c["coverage"] * 100.0, c["accuracy"] * 100.0) for c in curve if c.get("accuracy") is not None and c["coverage"] > 0]
        if pts:
            covs, accs = zip(*pts)
            ax2.plot(covs, accs, "s-", color=phase_colors[p], lw=2, label=f"Phase {p}")
    ax2.set_xlabel("Auto-Decided Trial Coverage (%)")
    ax2.set_ylabel("Accuracy on Auto-Decided Trials (%)")
    ax2.set_title("b | Confidence-Gated Clinical Triage Curve")
    ax2.invert_xaxis()
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    _save(fig, "fig3_calibration_and_triage")

    # ------------------------------------------------------------------
    # Figure 4: Temporal Generalization (2021-2025) & Blind Labeler Audit
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    prosp_phases = [p for p in ("I", "II", "III") if p in prospective_summaries]
    if prosp_phases:
        xp = np.arange(len(prosp_phases))
        w = 0.24
        llm_roc = [prospective_summaries[p].get("zeroshot_kev_roc", 0.0) for p in prosp_phases]
        mol_roc = [prospective_summaries[p].get("mol_clin_roc", 0.0) for p in prosp_phases]
        bio_roc = [prospective_summaries[p].get("all_5scale_roc", 0.0) for p in prosp_phases]
        ax1.axhline(0.50, color=C_GREY, ls="--", lw=1.0, label="Random chance (0.50)")
        ax1.bar(xp - w, llm_roc, w, label="Zero-Shot LLM (Kev-4B)", color=C_ORANGE)
        ax1.bar(xp, mol_roc, w, label="Mol + Clinical (Scale 1+5)", color=C_BLUE)
        b_bio = ax1.bar(xp + w, bio_roc, w, label="Murshid804 All 5 Scales", color=C_TEAL)
        for rect, val in zip(b_bio, bio_roc):
            ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax1.set_xticks(xp)
        ax1.set_xticklabels([f"2021–2025 Phase {p}\n(n={prospective_summaries[p].get('n', 0)})" for p in prosp_phases])
        ax1.set_ylim(0.35, 0.80)
        ax1.set_ylabel("Prospective Test ROC-AUC")
        ax1.set_title("a | Uncontaminated 2021–2025 Prospective Generalization")
        ax1.legend(loc="upper left", fontsize=8)

    val_gold = (labeler_audit.get("validation_against_gold") or {}).get("by_tier") or {}
    if val_gold:
        tiers = ["tier1_verified", "tier2_kev_adjudicated", "combined_labeled"]
        t_labels = ["Tier 1\n(CT.gov Rules)", "Tier 2\n(Kev-4B PubMed)", "Combined\n(Stage 4 Labeler)"]
        accs = [100.0 * (val_gold.get(t, {}).get("accuracy") or 0.0) for t in tiers]
        kappas = [100.0 * (val_gold.get(t, {}).get("cohen_kappa") or 0.0) for t in tiers]
        xt = np.arange(len(tiers))
        w = 0.34
        b1 = ax2.bar(xt - w / 2, accs, w, label="Accuracy (%)", color=C_TEAL)
        b2 = ax2.bar(xt + w / 2, kappas, w, label="Cohen's kappa × 100", color=C_BLUE)
        for rect, val in zip(b1, accs):
            ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)
        for rect, val in zip(b2, kappas):
            ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.2, f"{val/100:.2f}", ha="center", va="bottom", fontsize=8)
        ax2.axhline(81.0, color=C_GREY, ls="--", lw=1.0, label="Almost-Perfect kappa (0.81)")
        ax2.set_xticks(xt)
        ax2.set_xticklabels(t_labels)
        ax2.set_ylim(0, 112)
        ax2.set_ylabel("Agreement vs. Human IQVIA Labels")
        ax2.set_title("b | Blind Automated Labeler Audit (N = 627 Held-Out)")
        ax2.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    _save(fig, "fig4_temporal_generalization_and_labeler")

    return saved


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    full_report: Dict[str, Any] = {
        "top_phases": {},
        "prospective_2021_2025": {},
        "labeler_audit": {},
        "therapeutic_area_subgroups": {},
        "clinical_case_studies": {},
    }
    md_lines: List[str] = [
        "# Murshid804 Publication Statistical & Subgroup Package",
        "",
        "Generated automatically with exact paired DeLong ROC-AUC tests, 1,000x paired bootstrap 95% CIs, "
        "prevalence-normalized PR-AUC, Therapeutic-Area stratification, and biological case studies.",
        "",
    ]

    phase_plot_data: Dict[str, Dict[str, Any]] = {}

    for phase in ("I", "II", "III"):
        hyb_dir = args.results_dir / "multiscale_hybrid" / f"phase_{phase}"
        kev_dir = args.results_dir / "kev_local" / f"phase_{phase}"
        clin_kev_dir = args.results_dir / "clinical_kev_4b" / f"phase_{phase}"
        test_csv = args.data_dir / f"phase_{phase}_test.csv"

        test_rows = load_csv(test_csv)
        if not test_rows:
            continue
        y_true = [int(r["label"]) for r in test_rows]
        nctids = [r["nctid"] for r in test_rows]
        prev = sum(y_true) / len(y_true)

        hyb_rep = load_json(hyb_dir / "multiscale_hybrid_report.json")
        hyb_probs_json = load_json(hyb_dir / "ablation_test_probs.json")
        hyb_sigs = load_json(hyb_dir / "test_hybrid_signals.json")
        kev_rep = load_json(kev_dir / "jev_comparison_report.json")
        kev_stack_probs = load_json(kev_dir / "test_stack_probs.json")
        clin_kev_rep = load_json(clin_kev_dir / "jev_comparison_report.json")
        clin_kev_stack = load_json(clin_kev_dir / "test_stack_probs.json")

        zs_map, hyb_kev_map, kev_rec_map = _get_kev_probs_by_nctid(kev_dir)

        # Best available per-trial probabilities for TA subgroup, calibration, and DeLong
        hyb_probs = [float(hyb_sigs.get(nid, {}).get("prob_calibrated", 0.5)) for nid in nctids] if hyb_sigs else []
        stack_probs = kev_stack_probs.get("stack_probs") or []
        clin_stack_probs = clin_kev_stack.get("stack_probs") or []

        best_probs = clin_stack_probs or stack_probs or hyb_probs
        best_name = (
            "Murshid804 + Clinical-Kev-4B Stack"
            if clin_stack_probs
            else ("Murshid804 + 5-Scale Kev-4B Stack" if stack_probs else "Murshid804 Hybrid")
        )

        # Pairwise statistical tests (DeLong + paired bootstrap)
        stat_tests: Dict[str, Any] = {}
        ab_probs = hyb_probs_json.get("probs") or {}
        mol_probs = ab_probs.get("GBDT Scale 1+5 (Mol + Clinical)")
        all5_probs = ab_probs.get("GBDT Scales 1-5 (All Biology)")
        proto_probs = ab_probs.get("GBDT Scales 1-5 + Protocol Design (Scale 5+)")

        if mol_probs and all5_probs and len(mol_probs) == len(y_true):
            stat_tests["All_5_Scales_vs_Mol_Clinical"] = {
                "delong": delong_roc_test(y_true, mol_probs, all5_probs),
                "bootstrap": paired_bootstrap_delta(y_true, mol_probs, all5_probs, n_boot=args.bootstrap),
            }
        if all5_probs and proto_probs and len(proto_probs) == len(y_true):
            stat_tests["Protocol_Scale5p_vs_All_5_Scales"] = {
                "delong": delong_roc_test(y_true, all5_probs, proto_probs),
                "bootstrap": paired_bootstrap_delta(y_true, all5_probs, proto_probs, n_boot=args.bootstrap),
            }
        if hyb_probs and stack_probs and len(stack_probs) == len(y_true):
            stat_tests["5Scale_Kev_Stack_vs_Hybrid"] = {
                "delong": delong_roc_test(y_true, hyb_probs, stack_probs),
                "bootstrap": paired_bootstrap_delta(y_true, hyb_probs, stack_probs, n_boot=args.bootstrap),
            }
        if zs_map and hyb_probs and len(zs_map) == len(y_true):
            zs_probs = [zs_map[nid] for nid in nctids]
            stat_tests["Best_Murshid804_vs_ZeroShot_Kev"] = {
                "delong": delong_roc_test(y_true, zs_probs, best_probs),
                "bootstrap": paired_bootstrap_delta(y_true, zs_probs, best_probs, n_boot=args.bootstrap),
            }

        # Therapeutic Area subgroup evaluation
        ta_sub = evaluate_therapeutic_area_subgroups(test_rows, best_probs) if best_probs else {}
        full_report["therapeutic_area_subgroups"][f"phase_{phase}"] = ta_sub

        # Clinical case studies
        prot_meta = load_json(args.results_dir / "protein_cache" / f"phase_{phase}_protein_metadata.json")
        ms_data = load_json(args.results_dir / "multiscale_cache" / f"phase_{phase}_multiscale.json")
        if best_probs and prot_meta and ms_data:
            full_report["clinical_case_studies"][f"phase_{phase}"] = extract_clinical_case_studies(
                test_rows, best_probs, prot_meta, ms_data, kev_rec_map, top_k=5
            )

        # Summary metrics & plot payload
        reps = hyb_rep.get("reports") or {}
        v2_key = next((k for k in reps if k.startswith("Protein-HINT v2")), "")
        mol_m = (reps.get("GBDT Scale 1+5 (Mol + Clinical)") or {}).get("metrics") or {}
        hyb_m = (reps.get("Murshid804 Hybrid (v2 + 5-Scale GBDT)") or {}).get("metrics") or {}
        v2_m = (reps.get(v2_key) or {}).get("metrics") or {}
        stk_m = (kev_rep.get("Murshid804 + 5-Scale Kev Stack") or {}).get("metrics") or {}
        if clin_kev_rep.get("Murshid804 + 5-Scale Kev Stack"):
            stk_m = clin_kev_rep["Murshid804 + 5-Scale Kev Stack"]["metrics"]

        cal_pred, cal_obs = _calibration_bins(y_true, best_probs) if best_probs else ([], [])
        triage = compute_triage_curve(y_true, best_probs, [abs(p - 0.5) * 2.0 for p in best_probs]) if best_probs else []
        risk_counts = Counter(r.get("primary_risk", "") for r in kev_rec_map.values() if r.get("primary_risk"))

        ab_pr_list = [
            (k.replace("GBDT ", ""), reps[k]["metrics"]["pr_auc"])
            for k in reps
            if k.startswith("GBDT") and reps[k].get("metrics")
        ]
        if hyb_m.get("pr_auc"):
            ab_pr_list.append(("Murshid804 Hybrid", hyb_m["pr_auc"]))
        if stk_m.get("pr_auc"):
            ab_pr_list.append(("+ 5-Scale Kev Stack", stk_m["pr_auc"]))

        best_m = compute_binary_metrics_pure(y_true, best_probs) if best_probs else {}
        phase_plot_data[phase] = {
            "n": len(y_true),
            "prevalence": round(prev, 4),
            "v2_roc": v2_m.get("roc_auc", 0.0),
            "hybrid_roc": hyb_m.get("roc_auc", 0.0),
            "best_stack_roc": stk_m.get("roc_auc", hyb_m.get("roc_auc", 0.0)),
            "mol_clin_npr": prevalence_normalized_pr_auc(mol_m.get("pr_auc", prev), prev),
            "hybrid_npr": prevalence_normalized_pr_auc(hyb_m.get("pr_auc", prev), prev),
            "best_stack_npr": prevalence_normalized_pr_auc(stk_m.get("pr_auc", hyb_m.get("pr_auc", prev)), prev),
            "best_ece": best_m.get("ece", 0.0),
            "cal_pred": cal_pred,
            "cal_obs": cal_obs,
            "triage_curve": triage,
            "risk_scale_counts": dict(risk_counts),
            "scale_ablation_pr": ab_pr_list,
        }
        full_report["top_phases"][f"phase_{phase}"] = {
            "best_model": best_name,
            "prevalence": round(prev, 4),
            "best_metrics": best_m,
            "best_npr_auc": round(prevalence_normalized_pr_auc(best_m.get("pr_auc", prev), prev), 4) if best_m else None,
            "statistical_tests": stat_tests,
        }

        md_lines.append(f"## Phase {phase} (N = {len(y_true):,}, prevalence = {prev:.3f})")
        md_lines.append("")
        if stat_tests:
            md_lines.append("### Paired Statistical Significance (DeLong ROC-AUC + 1,000x Bootstrap)")
            md_lines.append("")
            md_lines.append("| Comparison | Delta ROC-AUC (95% CI) | DeLong p | Sig | Delta PR-AUC (95% CI) | Delta Brier (95% CI) |")
            md_lines.append("|---|---:|---:|:---:|---:|---:|")
            for cmp_name, res in stat_tests.items():
                dl = res["delong"]
                bs = res["bootstrap"]
                pr_s = f"{bs['pr_auc']['delta']:+.4f} [{bs['pr_auc']['ci_95'][0]:+.4f}, {bs['pr_auc']['ci_95'][1]:+.4f}]" if "pr_auc" in bs else "—"
                br_s = f"{bs['brier_score']['delta']:+.4f} [{bs['brier_score']['ci_95'][0]:+.4f}, {bs['brier_score']['ci_95'][1]:+.4f}]" if "brier_score" in bs else "—"
                md_lines.append(
                    f"| `{cmp_name}` | {dl['delta_auc']:+.4f} [{dl['ci_95'][0]:+.4f}, {dl['ci_95'][1]:+.4f}] | "
                    f"{dl['p_value']:.4g} | **{dl['significance']}** | {pr_s} | {br_s} |"
                )
            md_lines.append("")

        if ta_sub:
            md_lines.append(f"### Therapeutic-Area Subgroup Performance ({best_name})")
            md_lines.append("")
            md_lines.append("| Therapeutic Area | N | Prev. | PR-AUC | nPR-AUC | ROC-AUC | Brier |")
            md_lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for ta, tm in ta_sub.items():
                md_lines.append(
                    f"| {ta} | {tm['n']} | {tm['prevalence']:.3f} | {tm['pr_auc']:.4f} | "
                    f"{tm['npr_auc']:.4f} | {tm['roc_auc']:.4f} | {tm['brier_score']:.4f} |"
                )
            md_lines.append("")

    # Stage 4 Prospective 2021-2025 Summaries & DeLong vs Zero-Shot LLM
    prosp_plot_data: Dict[str, Dict[str, Any]] = {}
    md_lines.append("## Stage 4: Uncontaminated 2021–2025 Prospective Generalization")
    md_lines.append("")
    for phase in ("I", "II", "III"):
        pdir = args.results_dir / "stage4_prospective" / f"phase_{phase}"
        hyb_rep = load_json(pdir / "stage3a_hybrid" / "multiscale_hybrid_report.json")
        kev_rep = load_json(pdir / "stage3b_kev_stack" / "jev_comparison_report.json")
        if not hyb_rep:
            continue
        reps = hyb_rep.get("reports") or {}
        mol_m = (reps.get("GBDT Scale 1+5 (Mol + Clinical)") or {}).get("metrics") or {}
        all5_m = (reps.get("GBDT Scales 1-5 (All Biology)") or {}).get("metrics") or {}
        zs_m = (kev_rep.get("Jev Zero-Shot") or {}).get("metrics") or {}
        stk_m = (kev_rep.get("Murshid804 + 5-Scale Kev Stack") or {}).get("metrics") or {}
        n_prosp = (reps.get("GBDT Scales 1-5 (All Biology)") or {}).get("n_samples", 0)

        # DeLong: Grounded 5-Scale Biology vs Zero-Shot LLM on 2021-2025!
        p_csv = pdir / f"phase_{phase}_prospective_enriched.csv"
        p_rows = load_csv(p_csv)
        p_sigs = load_json(pdir / "stage3a_hybrid" / "test_hybrid_signals.json")
        zs_map, _, _ = _get_kev_probs_by_nctid(pdir / "stage3b_kev_stack")
        dl_vs_llm = {}
        if p_rows and p_sigs and zs_map:
            py = [int(r["label"]) for r in p_rows]
            p_bio = [float(p_sigs[r["nctid"]]["prob_calibrated"]) for r in p_rows if r["nctid"] in p_sigs]
            p_zs = [float(zs_map[r["nctid"]]) for r in p_rows if r["nctid"] in zs_map]
            if len(p_bio) == len(py) and len(p_zs) == len(py):
                dl_vs_llm = delong_roc_test(py, p_zs, p_bio)

        prosp_plot_data[phase] = {
            "n": n_prosp,
            "zeroshot_kev_roc": zs_m.get("roc_auc", 0.0),
            "mol_clin_roc": mol_m.get("roc_auc", 0.0),
            "all_5scale_roc": all5_m.get("roc_auc", 0.0),
            "all_5scale_pr": all5_m.get("pr_auc", 0.0),
            "stack_brier": stk_m.get("brier_score", 0.0),
            "delong_5scale_vs_zeroshot_llm": dl_vs_llm,
        }
        full_report["prospective_2021_2025"][f"phase_{phase}"] = prosp_plot_data[phase]
        p_str = f"DeLong p = {dl_vs_llm['p_value']:.4g} (**{dl_vs_llm['significance']}**)" if dl_vs_llm else ""
        md_lines.append(
            f"- **2021–2025 Phase {phase} (`N = {n_prosp}`):** Zero-Shot LLM ROC-AUC `{zs_m.get('roc_auc', 0):.4f}` vs. "
            f"Mol+Clinical `{mol_m.get('roc_auc', 0):.4f}` vs. **Murshid804 All 5 Scales `{all5_m.get('roc_auc', 0):.4f}`** "
            f"(PR-AUC `{all5_m.get('pr_auc', 0):.4f}`) {p_str}"
        )

    labeler_audit = load_json(args.results_dir / "labeler_audit" / "phase_I_test_v2" / "labeling_summary.json")
    full_report["labeler_audit"] = labeler_audit

    # Save report JSON & Markdown
    (args.output_dir / "publication_stats_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    md_text = "\n".join(md_lines) + "\n"
    (args.output_dir / "publication_stats_report.md").write_text(md_text, encoding="utf-8")
    print(md_text)

    if not args.skip_plots:
        figs = generate_figures(args.output_dir, phase_plot_data, prosp_plot_data, labeler_audit)
        print(f"Saved {len(figs)} publication figure files under {args.output_dir}")


if __name__ == "__main__":
    main()
