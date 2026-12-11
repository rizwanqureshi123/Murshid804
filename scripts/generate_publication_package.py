#!/usr/bin/env python3
"""Generate Nature / npj Digital Medicine statistical significance tables, LaTeX tables,
therapeutic-area subgroup audits, clinical case studies, and 5 publication-ready vector
figures (PDF + 300 DPI PNG, Okabe-Ito colorblind-safe palette).

Auto-discovers completed Pop!_OS artifacts under `results/`:
  - `results/multiscale_hybrid/phase_{I,II,III}/`
  - `results/kev_local/phase_{I,II,III}/`
  - `results/clinical_kev_4b/phase_{I,II,III}/` & `prospective_phase_{I,II,III}/` (if trained)
  - `results/stage4_prospective/phase_{I,II,III}/`
  - `results/labeler_audit/phase_I_test_v2/`
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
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

PUBLISHED_HINT_ROC = {"I": 0.576, "II": 0.645, "III": 0.723}
REPRO_STOCK_HINT_ROC = {"I": 0.5813, "II": 0.6231, "III": 0.6877}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Murshid804 Nature/npj publication package.")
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
    ta_subgroups: Dict[str, Dict[str, Dict[str, Any]]],
    labeler_audit: Dict[str, Any],
) -> List[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.patches as patches
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed; skipping figure rendering.")
        return []

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.dpi": 300,
            "pdf.fonttype": 42,
        }
    )

    # Nature colorblind-safe Okabe-Ito palette
    C_GREY = "#7F7F7F"
    C_SKY = "#56B4E9"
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
    # Figure 1: End-to-End 5-Scale Biological & Dual-Process Architecture
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12.6, 5.4))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec="#222222", title_col="#111111", title_pad=0.14, body_shift=-0.16):
        box = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.07,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.15,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - title_pad, title, ha="center", va="top", fontsize=8.6, fontweight="bold", color=title_col)
        ax.text(x + w / 2, y + h / 2 + body_shift, body, ha="center", va="center", fontsize=7.4, color="#222222", linespacing=1.28)

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color="#444444", lw=1.2),
        )

    ax.text(0.2, 5.12, "Murshid804: Multiscale Biological Reasoning & Dual-Process Clinical Trial Decision Architecture",
            fontsize=11.4, fontweight="bold", color="#111111")

    # Left column: 5 Biological Scales + Pre-Start Protocol
    scales = [
        (0.2, 4.08, "Scale 1: Molecular & ADMET", "Drug SMILES -> MPNN, RDKit\nQED/Lipinski, Morgan SVD", "#E8F4FA", C_BLUE, 0.78),
        (0.2, 3.14, "Scale 2: Target Protein", "ChEMBL + UniProt -> ESM-2\n(480d->32d SVD) + LOO Priors", "#E6F7F2", C_TEAL, 0.78),
        (0.2, 2.20, "Scale 3: Pathways & Network", "Open Targets Reactome Pathways\n+ STRING DB PPI Hubness", "#FFF4E0", C_ORANGE, 0.78),
        (0.2, 1.26, "Scale 4: Organ Safety & LoF", "Open Targets Safety Liabilities\n+ gnomAD LoF Constraint", "#F9EBF3", C_PURPLE, 0.78),
        (0.2, 0.22, "Scale 5 / 5+: Genetics & Protocol", "Target-Disease Genetics + ICD-10\n+ Pre-Start CT.gov v2 + PubMedBERT", "#FDECE4", C_RED, 0.88),
    ]
    for sx, sy, st, sb, sfc, sec, h_box in scales:
        draw_box(sx, sy, 3.25, h_box, st, sb, sfc, ec=sec, title_pad=0.11, body_shift=-0.14)

    # Middle column: Dual Encoders (Residual GNN + Multiscale Tabular)
    draw_box(
        4.15, 3.05, 2.60, 1.65,
        "Protein-HINT v2 (GNN)",
        "13-node HINT backbone\n+ Train-only SVD ESM-2\n+ Zero-init gated DTI residual\n+ 1D temp scaling (5 seeds)",
        "#EDF6FC", ec=C_BLUE, title_pad=0.18, body_shift=-0.14,
    )
    draw_box(
        4.15, 0.65, 2.60, 1.85,
        "Stage 3A: 5-Scale Hybrid",
        "HistGBDT + ExtraTrees + L2-LR\nacross Scales 1-5 + Scale 5+\nExact LOO train priors (0 leak)\n& val-fitted convex blend",
        "#EAF7F2", ec=C_TEAL, title_pad=0.18, body_shift=-0.14,
    )

    # Right-middle: System One Decision Layer
    draw_box(
        7.45, 1.40, 2.30, 2.65,
        "Stage 3B: System One\n(LoRA Clinical-Kev-4B)",
        "Prefill-only Qwen3.5-4B LoRA\nTrained strictly pre-2014 (0 overlap)\n\nOutputs 5 decomposed scale\nscores + primary risk scale\n(Platt-calibrated meta-stack)",
        "#FFF6E5", ec=C_ORANGE, title_pad=0.20, body_shift=-0.24,
    )

    # Far right: Clinical Decision & Prospective Validation
    draw_box(
        10.35, 2.75, 2.10, 1.95,
        "Actionable Outputs",
        "1. Calibrated P(Success)\n2. PASS / FAIL / REVIEW\n3. Confidence Triage\n   (93.4% acc @ 25% cov)\n4. Failure-Scale Audit\n5. System Two Copilot",
        "#FDECE4", ec=C_RED, title_pad=0.16, body_shift=-0.16,
    )
    draw_box(
        10.35, 0.50, 2.10, 1.85,
        "Stage 4: Prospective\n(2021-2025 Cohort)",
        "0% overlap with TOP\nBlind audit (kappa=0.85)\nCT.gov v2 + PubMed NCT\n+ Kev-4B adjudication\n& right-censoring",
        "#F3EEF8", ec=C_PURPLE, title_pad=0.16, body_shift=-0.22,
    )

    # Arrows
    for y_src in (4.47, 3.53, 0.66):
        draw_arrow(3.52, y_src, 4.10, 3.85 if y_src > 2 else 3.35)
    for y_src in (4.35, 3.45, 2.59, 1.65, 0.66):
        draw_arrow(3.52, y_src, 4.10, 1.55)
    draw_arrow(5.45, 3.00, 5.45, 2.56)
    draw_arrow(6.80, 3.70, 7.40, 3.20)
    draw_arrow(6.80, 1.55, 7.40, 2.30)
    draw_arrow(9.80, 3.25, 10.30, 3.65)
    draw_arrow(9.80, 2.10, 10.30, 1.45)

    _save(fig, "fig1_architecture_overview")

    # ------------------------------------------------------------------
    # Figure 2: Cross-Phase Performance Progression (Phases I, II, III)
    # ------------------------------------------------------------------
    phases = [p for p in ("I", "II", "III") if p in phase_summaries]
    if phases:
        has_clin = any(phase_summaries[p].get("clinical_kev_roc", 0.0) > 0 for p in phases)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
        x = np.arange(len(phases))
        n_bars = 6 if has_clin else 5
        w = 0.80 / n_bars

        series = [
            ("Stock HINT (Repro)", [REPRO_STOCK_HINT_ROC[p] for p in phases], C_GREY),
            ("Published HINT (2022)", [PUBLISHED_HINT_ROC[p] for p in phases], C_SKY),
            ("Protein-HINT v2 (ESM-2)", [phase_summaries[p].get("v2_roc", 0.0) for p in phases], C_BLUE),
            ("Murshid804 (5-Scale + Proto)", [phase_summaries[p].get("hybrid_roc", 0.0) for p in phases], C_TEAL),
            ("+ Base Kev-4B 5-Scale Stack", [phase_summaries[p].get("base_stack_roc", phase_summaries[p].get("hybrid_roc", 0.0)) for p in phases], C_ORANGE),
        ]
        if has_clin:
            series.append(
                ("+ LoRA Clinical-Kev-4B Stack", [phase_summaries[p].get("clinical_kev_roc", 0.0) for p in phases], C_RED)
            )

        offsets = np.linspace(-0.40 + w / 2, 0.40 - w / 2, n_bars)
        for idx_s, (lbl, vals, col) in enumerate(series):
            bars = ax1.bar(x + offsets[idx_s], vals, w * 0.94, label=lbl, color=col)
            if idx_s == len(series) - 1:
                for rect, val in zip(bars, vals):
                    ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels([f"Phase {p}\n(n={phase_summaries[p]['n']:,})" for p in phases])
        ax1.set_ylim(0.50, 0.88)
        ax1.set_ylabel("Held-Out Test ROC-AUC")
        ax1.set_title("a | Cross-Phase Discrimination Progression (TOP Benchmark)", pad=10)
        ax1.legend(loc="upper left", fontsize=7.6)

        # Panel B: Prevalence-Normalized PR-AUC
        mol_npr = [phase_summaries[p].get("mol_clin_npr", 0.0) for p in phases]
        hyb_npr = [phase_summaries[p].get("hybrid_npr", 0.0) for p in phases]
        stk_npr = [phase_summaries[p].get("best_stack_npr", phase_summaries[p].get("hybrid_npr", 0.0)) for p in phases]

        w2 = 0.24
        ax2.bar(x - w2, mol_npr, w2, label="Mol + Clinical (Scale 1+5)", color=C_GREY)
        ax2.bar(x, hyb_npr, w2, label="Murshid804 (5-Scale + Proto)", color=C_TEAL)
        bars_n = ax2.bar(x + w2, stk_npr, w2, label="Murshid804 + Clinical-Kev Stack", color=C_RED)
        for rect, val in zip(bars_n, stk_npr):
            ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"Phase {p}\n(prev={phase_summaries[p]['prevalence']:.2f})" for p in phases])
        ax2.set_ylim(0.0, 0.78)
        ax2.set_ylabel("Prevalence-Normalized PR-AUC")
        ax2.set_title("b | Prevalence-Adjusted Precision-Recall Gain", pad=10)
        ax2.legend(loc="upper left", fontsize=8)

        fig.tight_layout()
        _save(fig, "fig2_cross_phase_progression")

    # ------------------------------------------------------------------
    # Figure 3: Multiscale Biological Ablation + Risk-Scale Attribution
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    if "II" in phase_summaries and phase_summaries["II"].get("scale_ablation_pr"):
        ab_items = phase_summaries["II"]["scale_ablation_pr"]
        labels_ab = [k for k, _ in ab_items]
        vals_ab = [v for _, v in ab_items]
        y_pos = np.arange(len(labels_ab))
        colors_ab = [C_GREY, C_SKY, C_BLUE, C_ORANGE, C_TEAL, C_PURPLE, "#2CA02C", C_RED][: len(labels_ab)]
        ax1.barh(y_pos, vals_ab, color=colors_ab)
        for yp, v in zip(y_pos, vals_ab):
            ax1.text(v + 0.001, yp, f"{v:.4f}", va="center", fontsize=8.2)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(labels_ab, fontsize=8.0)
        ax1.invert_yaxis()
        ax1.set_xlim(min(vals_ab) - 0.01, max(vals_ab) + 0.022)
        ax1.set_xlabel("Phase II Test PR-AUC")
        ax1.set_title("a | Phase II Cumulative Biological & Protocol Ablation", pad=10)

    risk_phases = [p for p in ("I", "II", "III") if phase_summaries.get(p, {}).get("risk_scale_counts")]
    if risk_phases:
        cats = [
            ("low_risk", "Low Biological Risk", C_TEAL),
            ("scale1_molecular_pk_toxicity", "Scale 1: Molecular / PK Toxicity", C_BLUE),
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
            ax2.bar(xp, fracs, 0.50, bottom=bottom, label=lbl, color=col)
            for idx_p, (f_val, b_val) in enumerate(zip(fracs, bottom)):
                if f_val >= 7.5:
                    ax2.text(idx_p, b_val + f_val / 2, f"{f_val:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
            bottom += np.array(fracs)
        ax2.set_xticks(xp)
        ax2.set_xticklabels([f"Phase {p}" for p in risk_phases])
        ax2.set_ylim(0, 128)
        ax2.set_yticks([0, 20, 40, 60, 80, 100])
        ax2.set_ylabel("Share of Held-Out Trials (%)")
        ax2.set_title("b | System One Primary Biological Failure-Scale Attribution", pad=10)
        ax2.legend(loc="upper center", ncol=2, fontsize=7.5, columnspacing=1.0, handletextpad=0.5)
    fig.tight_layout()
    _save(fig, "fig3_multiscale_biology_and_risk_scales")

    # ------------------------------------------------------------------
    # Figure 4: Calibration + Clinical Triage + Therapeutic-Area Heatmap
    # ------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.4))
    phase_colors = {"I": C_BLUE, "II": C_TEAL, "III": C_RED}

    ax1.plot([0, 1], [0, 1], "--", color=C_GREY, lw=1.1, label="Perfect")
    for p in ("I", "II", "III"):
        ps = phase_summaries.get(p) or {}
        if ps.get("cal_pred") and ps.get("cal_obs"):
            ax1.plot(ps["cal_pred"], ps["cal_obs"], "o-", color=phase_colors[p], lw=1.9, label=f"Phase {p} (ECE={ps.get('best_ece', 0):.3f})")
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Observed Success Rate")
    ax1.set_title("a | Reliability Diagram", pad=8)
    ax1.legend(loc="upper left", fontsize=8)

    for p in ("I", "II", "III"):
        ps = phase_summaries.get(p) or {}
        curve = ps.get("triage_curve") or []
        pts = [(c["coverage"] * 100.0, c["accuracy"] * 100.0) for c in curve if c.get("accuracy") is not None and c["coverage"] > 0]
        if pts:
            covs, accs = zip(*pts)
            ax2.plot(covs, accs, "s-", color=phase_colors[p], lw=1.9, label=f"Phase {p}")
    ax2.set_xlabel("Auto-Decided Coverage (%)")
    ax2.set_ylabel("Auto-Decided Accuracy (%)")
    ax2.set_title("b | Confidence-Gated Triage", pad=8)
    ax2.invert_xaxis()
    ax2.legend(loc="lower right", fontsize=8)

    # Panel C: 6 Therapeutic Areas x 3 Phases ROC-AUC Heatmap
    ta_order = ["Oncology", "Infectious / Immune", "Neurology / CNS", "Metabolic / Endocrine", "Cardiovascular", "Other / Rare"]
    ta_phases = [p for p in ("I", "II", "III") if f"phase_{p}" in ta_subgroups and ta_subgroups[f"phase_{p}"]]
    if ta_phases:
        mat = np.full((len(ta_order), len(ta_phases)), np.nan)
        n_mat = np.zeros((len(ta_order), len(ta_phases)), dtype=int)
        for j, p in enumerate(ta_phases):
            sub = ta_subgroups[f"phase_{p}"]
            for i, ta in enumerate(ta_order):
                if ta in sub:
                    mat[i, j] = sub[ta]["roc_auc"]
                    n_mat[i, j] = sub[ta]["n"]
        im = ax3.imshow(mat, cmap="YlGnBu", vmin=0.55, vmax=0.89, aspect="auto")
        for i in range(len(ta_order)):
            for j in range(len(ta_phases)):
                if not np.isnan(mat[i, j]):
                    txt_col = "white" if mat[i, j] > 0.72 else "#111111"
                    ax3.text(j, i, f"{mat[i, j]:.3f}\n(n={n_mat[i, j]})", ha="center", va="center", fontsize=7.6, color=txt_col, fontweight="bold")
        ax3.set_xticks(range(len(ta_phases)))
        ax3.set_xticklabels([f"Phase {p}" for p in ta_phases])
        ax3.set_yticks(range(len(ta_order)))
        ax3.set_yticklabels(ta_order, fontsize=8.2)
        ax3.set_title("c | ROC-AUC by Therapeutic Area", pad=8)
        fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)

    fig.tight_layout()
    _save(fig, "fig4_calibration_triage_and_subgroups")

    # ------------------------------------------------------------------
    # Figure 5: Temporal Generalization (2021-2025) & Blind Labeler Audit
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    prosp_phases = [p for p in ("I", "II", "III") if p in prospective_summaries]
    if prosp_phases:
        has_clin_p = any(prospective_summaries[p].get("clinical_kev_roc", 0.0) > 0 for p in prosp_phases)
        xp = np.arange(len(prosp_phases))
        n_b = 4 if has_clin_p else 3
        w = 0.80 / n_b
        offs = np.linspace(-0.40 + w / 2, 0.40 - w / 2, n_b)
        p_series = [
            ("Zero-Shot LLM (Kev-4B)", [prospective_summaries[p].get("zeroshot_kev_roc", 0.0) for p in prosp_phases], C_ORANGE),
            ("Mol + Clinical (Scale 1+5)", [prospective_summaries[p].get("mol_clin_roc", 0.0) for p in prosp_phases], C_BLUE),
            ("Murshid804 All 5 Scales", [prospective_summaries[p].get("all_5scale_roc", 0.0) for p in prosp_phases], C_TEAL),
        ]
        if has_clin_p:
            p_series.append(
                ("+ LoRA Clinical-Kev-4B", [prospective_summaries[p].get("clinical_kev_roc", 0.0) for p in prosp_phases], C_RED)
            )
        ax1.axhline(0.50, color=C_GREY, ls="--", lw=1.0, label="Chance (0.50)")
        for idx_s, (lbl, vals, col) in enumerate(p_series):
            bars = ax1.bar(xp + offs[idx_s], vals, w * 0.90, label=lbl, color=col)
            if idx_s >= 2:
                y_bump = 0.010 if idx_s == 2 else 0.022
                for rect, val in zip(bars, vals):
                    if val > 0:
                        ax1.text(rect.get_x() + rect.get_width() / 2, val + y_bump, f"{val:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax1.set_xticks(xp)
        ax1.set_xticklabels([f"2021–2025 Phase {p}\n(n={prospective_summaries[p].get('n', 0)})" for p in prosp_phases])
        ax1.set_ylim(0.35, 0.87)
        ax1.set_ylabel("Prospective Test ROC-AUC")
        ax1.set_title("a | Uncontaminated 2021–2025 Prospective Generalization", pad=10)
        ax1.legend(loc="upper left", fontsize=7.6)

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
            ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
        for rect, val in zip(b2, kappas):
            ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.4, f"{val/100:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax2.axhline(81.0, color=C_GREY, ls="--", lw=1.0, label="Almost-Perfect kappa (0.81)")
        ax2.set_xticks(xt)
        ax2.set_xticklabels(t_labels)
        ax2.set_ylim(0, 124)
        ax2.set_yticks([0, 20, 40, 60, 80, 100])
        ax2.set_ylabel("Agreement vs. Human IQVIA Labels")
        ax2.set_title("b | Blind Automated Labeler Audit (N = 627 Held-Out)", pad=10)
        ax2.legend(loc="upper center", ncol=2, fontsize=7.6, columnspacing=1.0)

    fig.tight_layout()
    _save(fig, "fig5_temporal_generalization_and_labeler")

    return saved


def build_latex_tables(full_report: Dict[str, Any]) -> str:
    """Export copy-pasteable booktabs LaTeX tables for main.tex."""
    lines = [
        "% Auto-generated by scripts/generate_publication_package.py",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Paired DeLong ROC-AUC significance tests and 1,000$\\times$ bootstrap 95\\% CIs across TOP Phases I--III.}",
        "\\label{tab:delong}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Phase & Comparison & $\\Delta$ ROC-AUC [95\\% CI] & DeLong $p$ & $\\Delta$ PR-AUC & $\\Delta$ Brier \\\\",
        "\\midrule",
    ]
    for phase in ("I", "II", "III"):
        pdata = full_report.get("top_phases", {}).get(f"phase_{phase}", {})
        for cmp_name, res in (pdata.get("statistical_tests") or {}).items():
            dl = res["delong"]
            bs = res["bootstrap"]
            nice_cmp = cmp_name.replace("_", " ")
            pr_d = f"{bs['pr_auc']['delta']:+.4f}" if "pr_auc" in bs else "--"
            br_d = f"{bs['brier_score']['delta']:+.4f}" if "brier_score" in bs else "--"
            lines.append(
                f"Phase {phase} & {nice_cmp} & "
                f"{dl['delta_auc']:+.4f} [{dl['ci_95'][0]:+.4f}, {dl['ci_95'][1]:+.4f}] & "
                f"{dl['p_value']:.3g} ({dl['significance']}) & {pr_d} & {br_d} \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table}", ""]
    return "\n".join(lines)


def build_overleaf_zip(output_dir: Path, project_dir: Path) -> Optional[Path]:
    """Bundle manuscript LaTeX sources, BibTeX, auto-generated tables, and PDF figures
    into a single Overleaf-ready upload archive (`Murshid804_Overleaf.zip`)."""
    manuscript_dir = project_dir / "manuscript"
    main_tex = manuscript_dir / "main.tex"
    bib_file = manuscript_dir / "references.bib"
    if not main_tex.exists():
        return None

    zip_path = output_dir / "Murshid804_Overleaf.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(main_tex, arcname="main.tex")
        if bib_file.exists():
            zf.write(bib_file, arcname="references.bib")
        for tname in ("tables_latex.tex", "tables_oncology_latex.tex", "tables_extended_latex.tex"):
            tpath = output_dir / tname
            if tpath.exists():
                zf.write(tpath, arcname=tname)
        canonical_figs = (
            "fig1_architecture_overview.pdf",
            "fig2_cross_phase_progression.pdf",
            "fig3_multiscale_biology_and_risk_scales.pdf",
            "fig4_calibration_triage_and_subgroups.pdf",
            "fig5_temporal_generalization_and_labeler.pdf",
            "fig6_oncology_and_subgroup_audit.pdf",
            "ext_fig1_coldstart_dca_protocol.pdf",
        )
        for fname in canonical_figs:
            pdf_path = output_dir / fname
            if pdf_path.exists():
                zf.write(pdf_path, arcname=f"figures/{pdf_path.name}")
    return zip_path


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
        "# Murshid804 Publication Statistical, Subgroup & Case-Study Package",
        "",
        "Exact paired DeLong ROC-AUC tests, 1,000x paired bootstrap 95% CIs, prevalence-normalized PR-AUC, "
        "6 Therapeutic-Area subgroup audits, and retrospective clinical case studies.",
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

        zs_map, _, kev_rec_map = _get_kev_probs_by_nctid(kev_dir)
        clin_zs_map, _, clin_rec_map = _get_kev_probs_by_nctid(clin_kev_dir)

        hyb_probs = [float(hyb_sigs.get(nid, {}).get("prob_calibrated", 0.5)) for nid in nctids] if hyb_sigs else []
        stack_probs = kev_stack_probs.get("stack_probs") or []
        clin_stack_probs = clin_kev_stack.get("stack_probs") or []

        best_probs = clin_stack_probs or stack_probs or hyb_probs
        best_name = (
            "Murshid804 + LoRA Clinical-Kev-4B Stack"
            if clin_stack_probs
            else ("Murshid804 + 5-Scale Kev-4B Stack" if stack_probs else "Murshid804 Hybrid")
        )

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
        active_stack = clin_stack_probs or stack_probs
        stack_cmp_name = "LoRA_Clinical_Kev_Stack_vs_Hybrid" if clin_stack_probs else "5Scale_Kev_Stack_vs_Hybrid"
        if hyb_probs and active_stack and len(active_stack) == len(y_true):
            stat_tests[stack_cmp_name] = {
                "delong": delong_roc_test(y_true, hyb_probs, active_stack),
                "bootstrap": paired_bootstrap_delta(y_true, hyb_probs, active_stack, n_boot=args.bootstrap),
            }
        if clin_zs_map and zs_map and len(clin_zs_map) == len(y_true) and len(zs_map) == len(y_true):
            stat_tests["LoRA_Clinical_Kev_vs_Base_ZeroShot_Kev"] = {
                "delong": delong_roc_test(y_true, [zs_map[nid] for nid in nctids], [clin_zs_map[nid] for nid in nctids]),
                "bootstrap": paired_bootstrap_delta(
                    y_true, [zs_map[nid] for nid in nctids], [clin_zs_map[nid] for nid in nctids], n_boot=args.bootstrap
                ),
            }
        if zs_map and best_probs and len(zs_map) == len(y_true):
            zs_probs = [zs_map[nid] for nid in nctids]
            stat_tests["Best_Murshid804_vs_ZeroShot_Kev"] = {
                "delong": delong_roc_test(y_true, zs_probs, best_probs),
                "bootstrap": paired_bootstrap_delta(y_true, zs_probs, best_probs, n_boot=args.bootstrap),
            }

        ta_sub = evaluate_therapeutic_area_subgroups(test_rows, best_probs) if best_probs else {}
        full_report["therapeutic_area_subgroups"][f"phase_{phase}"] = ta_sub

        prot_meta = load_json(args.results_dir / "protein_cache" / f"phase_{phase}_protein_metadata.json")
        ms_data = load_json(args.results_dir / "multiscale_cache" / f"phase_{phase}_multiscale.json")
        cases = {}
        if best_probs and prot_meta and ms_data:
            cases = extract_clinical_case_studies(
                test_rows, best_probs, prot_meta, ms_data, clin_rec_map or kev_rec_map, top_k=5
            )
            full_report["clinical_case_studies"][f"phase_{phase}"] = cases

        reps = hyb_rep.get("reports") or {}
        v2_key = next((k for k in reps if k.startswith("Protein-HINT v2")), "")
        mol_m = (reps.get("GBDT Scale 1+5 (Mol + Clinical)") or {}).get("metrics") or {}
        hyb_m = (reps.get("Murshid804 Hybrid (v2 + 5-Scale GBDT)") or {}).get("metrics") or {}
        v2_m = (reps.get(v2_key) or {}).get("metrics") or {}
        base_stk_m = (kev_rep.get("Murshid804 + 5-Scale Kev Stack") or {}).get("metrics") or {}
        clin_stk_m = (clin_kev_rep.get("Murshid804 + 5-Scale Kev Stack") or {}).get("metrics") or {}
        best_stk_m = clin_stk_m or base_stk_m

        cal_pred, cal_obs = _calibration_bins(y_true, best_probs) if best_probs else ([], [])
        triage = compute_triage_curve(y_true, best_probs, [abs(p - 0.5) * 2.0 for p in best_probs]) if best_probs else []
        risk_counts = Counter(r.get("primary_risk", "") for r in (clin_rec_map or kev_rec_map).values() if r.get("primary_risk"))

        ab_pr_list = [
            (k.replace("GBDT ", ""), reps[k]["metrics"]["pr_auc"])
            for k in reps
            if k.startswith("GBDT") and reps[k].get("metrics")
        ]
        if hyb_m.get("pr_auc"):
            ab_pr_list.append(("Murshid804 Hybrid", hyb_m["pr_auc"]))
        if best_stk_m.get("pr_auc"):
            ab_pr_list.append(("+ 5-Scale Kev Stack", best_stk_m["pr_auc"]))

        best_m = compute_binary_metrics_pure(y_true, best_probs) if best_probs else {}
        phase_plot_data[phase] = {
            "n": len(y_true),
            "prevalence": round(prev, 4),
            "v2_roc": v2_m.get("roc_auc", 0.0),
            "hybrid_roc": hyb_m.get("roc_auc", 0.0),
            "base_stack_roc": base_stk_m.get("roc_auc", hyb_m.get("roc_auc", 0.0)),
            "clinical_kev_roc": clin_stk_m.get("roc_auc", 0.0),
            "best_stack_roc": best_stk_m.get("roc_auc", hyb_m.get("roc_auc", 0.0)),
            "mol_clin_npr": prevalence_normalized_pr_auc(mol_m.get("pr_auc", prev), prev),
            "hybrid_npr": prevalence_normalized_pr_auc(hyb_m.get("pr_auc", prev), prev),
            "best_stack_npr": prevalence_normalized_pr_auc(best_stk_m.get("pr_auc", hyb_m.get("pr_auc", prev)), prev),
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
                    f"{dl['p_value']:.4g} | `{dl['significance']}` | {pr_s} | {br_s} |"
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

        if cases and (cases.get("high_confidence_true_failures") or cases.get("high_confidence_true_successes")):
            md_lines.append(f"### Retrospective Biological Case Studies (Phase {phase})")
            md_lines.append("")
            md_lines.append("| NCT ID | Outcome | P(Pass) | TA | Targets | Safety Liab. | Genetic Match | Kev Risk Scale |")
            md_lines.append("|---|---:|---:|---|---|---:|---:|---|")
            for item in (cases.get("high_confidence_true_failures", [])[:3] + cases.get("high_confidence_true_successes", [])[:3]):
                out_lbl = "PASS (1)" if item["label"] == 1 else "FAIL (0)"
                md_lines.append(
                    f"| `{item['nctid']}` | {out_lbl} | {item['predicted_prob']:.3f} | {item['therapeutic_area']} | "
                    f"{', '.join(item['target_genes'][:3])} | {item['safety_liabilities']} | "
                    f"{item['disease_genetic_match']:.2f} | `{item['kev_primary_risk']}` |"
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
        clin_p_rep = load_json(args.results_dir / "clinical_kev_4b" / f"prospective_phase_{phase}" / "jev_comparison_report.json")
        if not hyb_rep:
            continue
        reps = hyb_rep.get("reports") or {}
        mol_m = (reps.get("GBDT Scale 1+5 (Mol + Clinical)") or {}).get("metrics") or {}
        all5_m = (reps.get("GBDT Scales 1-5 (All Biology)") or {}).get("metrics") or {}
        zs_m = (kev_rep.get("Jev Zero-Shot") or {}).get("metrics") or {}
        stk_m = (kev_rep.get("Murshid804 + 5-Scale Kev Stack") or {}).get("metrics") or {}
        clin_stk_m = (clin_p_rep.get("Murshid804 + 5-Scale Kev Stack") or {}).get("metrics") or {}
        clin_zs_m = (clin_p_rep.get("Jev Zero-Shot") or {}).get("metrics") or {}

        p_csv = pdir / f"phase_{phase}_prospective_enriched.csv"
        p_rows = load_csv(p_csv)
        n_prosp = len(p_rows)
        p_sigs = load_json(pdir / "stage3a_hybrid" / "test_hybrid_signals.json")
        zs_map, _, _ = _get_kev_probs_by_nctid(pdir / "stage3b_kev_stack")
        clin_p_dir = args.results_dir / "clinical_kev_4b" / f"prospective_phase_{phase}"
        clin_p_stack = load_json(clin_p_dir / "test_stack_probs.json").get("stack_probs") or []
        dl_vs_llm = {}
        dl_clin_vs_llm = {}
        if p_rows and p_sigs and zs_map:
            py = [int(r["label"]) for r in p_rows]
            p_bio = [float(p_sigs[r["nctid"]]["prob_calibrated"]) for r in p_rows if r["nctid"] in p_sigs]
            p_zs = [float(zs_map[r["nctid"]]) for r in p_rows if r["nctid"] in zs_map]
            if len(p_bio) == len(py) and len(p_zs) == len(py):
                dl_vs_llm = delong_roc_test(py, p_zs, p_bio)
            if len(clin_p_stack) == len(py) and len(p_zs) == len(py):
                dl_clin_vs_llm = delong_roc_test(py, p_zs, clin_p_stack)

        prosp_plot_data[phase] = {
            "n": n_prosp,
            "zeroshot_kev_roc": zs_m.get("roc_auc", 0.0),
            "mol_clin_roc": mol_m.get("roc_auc", 0.0),
            "all_5scale_roc": all5_m.get("roc_auc", 0.0),
            "all_5scale_pr": all5_m.get("pr_auc", 0.0),
            "stack_brier": stk_m.get("brier_score", 0.0),
            "clinical_kev_zeroshot_roc": clin_zs_m.get("roc_auc", 0.0),
            "clinical_kev_roc": clin_stk_m.get("roc_auc", 0.0),
            "delong_5scale_vs_zeroshot_llm": dl_vs_llm,
            "delong_clinical_kev_vs_zeroshot_llm": dl_clin_vs_llm,
        }
        full_report["prospective_2021_2025"][f"phase_{phase}"] = prosp_plot_data[phase]
        p_str = f"DeLong p = {dl_vs_llm['p_value']:.4g} (`{dl_vs_llm['significance']}`)" if dl_vs_llm else ""
        clin_p_str = (
            f" (DeLong vs Base LLM p = {dl_clin_vs_llm['p_value']:.4g} `{dl_clin_vs_llm['significance']}`)"
            if dl_clin_vs_llm
            else ""
        )
        clin_str = f" | **LoRA Clinical-Kev Stack `{clin_stk_m['roc_auc']:.4f}`**{clin_p_str}" if clin_stk_m.get("roc_auc") else ""
        md_lines.append(
            f"- **2021–2025 Phase {phase} (`N = {n_prosp}`):** Zero-Shot LLM `{zs_m.get('roc_auc', 0):.4f}` vs. "
            f"Mol+Clinical `{mol_m.get('roc_auc', 0):.4f}` vs. **Murshid804 All 5 Scales `{all5_m.get('roc_auc', 0):.4f}`** "
            f"(PR-AUC `{all5_m.get('pr_auc', 0):.4f}`) {p_str}{clin_str}"
        )

    labeler_audit = load_json(args.results_dir / "labeler_audit" / "phase_I_test_v2" / "labeling_summary.json")
    full_report["labeler_audit"] = labeler_audit

    (args.output_dir / "publication_stats_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    md_text = "\n".join(md_lines) + "\n"
    (args.output_dir / "publication_stats_report.md").write_text(md_text, encoding="utf-8")
    (args.output_dir / "tables_latex.tex").write_text(build_latex_tables(full_report), encoding="utf-8")
    print(md_text)

    if not args.skip_plots:
        figs = generate_figures(
            args.output_dir,
            phase_plot_data,
            prosp_plot_data,
            full_report["therapeutic_area_subgroups"],
            labeler_audit,
        )
        print(f"Saved {len(figs)} publication figure files (fig1..fig5 PDF + PNG) under {args.output_dir}")

    zip_path = build_overleaf_zip(args.output_dir, PROJECT_DIR)
    if zip_path is not None:
        print(f"Saved Overleaf upload bundle: {zip_path}")


if __name__ == "__main__":
    main()
