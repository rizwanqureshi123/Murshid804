#!/usr/bin/env python3
"""Run deep Oncology (Cancer) + Operational/Biological Subgroup Audit AND Time-Invariant
(Tractability-Free) Biology Look-Ahead Ablation across TOP Phases I–III.

Outputs under `results/publication_package/`:
  - `deep_subgroup_audit.json`
  - `deep_subgroup_audit.md`
  - `tables_oncology_latex.tex`
  - `fig6_oncology_and_subgroup_audit.pdf` (+ 300 DPI `.png`)
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from murshid804.evaluation import compute_binary_metrics_pure
from murshid804.multiscale_bio import MULTISCALE_FEATURE_NAMES
from murshid804.multiscale_hybrid import (
    compute_train_icd_priors,
    extract_clinical_protocol_features,
    extract_morgan_fp_mean,
    extract_rdkit_physchem_features,
    fit_svd_transform,
)
from murshid804.protein_encode import load_trial_protein_embeddings
from murshid804.protein_hint_v2 import compute_train_target_priors, extract_trial_prior_vector
from murshid804.stats_and_plots import delong_roc_test, paired_bootstrap_delta
from murshid804.subgroup_analysis import run_comprehensive_subgroup_audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deep Oncology & Subgroup Audit + Time-Invariant Biology Ablation.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "vendor" / "hint" / "data")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_DIR / "results")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "results" / "publication_package")
    parser.add_argument("--min-n", type=int, default=12)
    parser.add_argument("--skip-tractability-ablation", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--replot-only", action="store_true", help="Regenerate Fig 6 directly from existing deep_subgroup_audit.json.")
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as stream:
        return [r for r in csv.DictReader(stream) if str(r.get("label", "")).strip() in {"0", "1"}]


def load_zeroshot_probs(kev_dir: Path, nctids: List[str]) -> List[Optional[float]]:
    zs_file = kev_dir / "test_jev_zeroshot.json"
    if not zs_file.exists():
        return [None] * len(nctids)
    try:
        recs = json.loads(zs_file.read_text(encoding="utf-8"))
        mp = {r["nctid"]: float(r["pass_probability"]) for r in recs if "nctid" in r}
        return [mp.get(nid) for nid in nctids]
    except Exception:
        return [None] * len(nctids)


def run_time_invariant_biology_ablation(
    phase: str, data_dir: Path, results_dir: Path
) -> Optional[Dict[str, Any]]:
    """Compare Full 5-Scale Biology vs Strictly Time-Invariant Biology (dropping Open Targets
    `sm_tractability` and `ab_tractability` which include clinical-precedence buckets)."""
    try:
        import numpy as np
        from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from murshid804.jev_classifier import apply_convex_fusion, fit_convex_fusion_weight
    except ImportError:
        return None

    tr_rows = load_csv(data_dir / f"phase_{phase}_train.csv")
    va_rows = load_csv(data_dir / f"phase_{phase}_valid.csv")
    te_rows = load_csv(data_dir / f"phase_{phase}_test.csv")
    if not tr_rows or not va_rows or not te_rows:
        return None

    y_tr = np.array([int(r["label"]) for r in tr_rows], dtype=int)
    y_va = np.array([int(r["label"]) for r in va_rows], dtype=int)
    y_te = np.array([int(r["label"]) for r in te_rows], dtype=int)

    sent_path = data_dir / f"sentence2embedding_phase_{phase}_pubmedbert.pkl"
    prot_path = data_dir / f"nctid2protein_embedding_phase_{phase}.pkl"
    meta_path = results_dir / "protein_cache" / f"phase_{phase}_protein_metadata.json"
    ms_path = results_dir / "multiscale_cache" / f"phase_{phase}_multiscale.json"

    sentence2vec = {}
    if sent_path.exists():
        with sent_path.open("rb") as s:
            sentence2vec = pickle.load(s)
    prot_embs, prot_dim = load_trial_protein_embeddings(prot_path) if prot_path.exists() else ({}, 0)
    protein_meta = load_json(meta_path)
    ms_data = load_json(ms_path)

    target_priors = compute_train_target_priors([r["nctid"] for r in tr_rows], y_tr.tolist(), protein_meta, 5.0)
    icd_priors = compute_train_icd_priors(tr_rows, 10.0)

    def prot_mean_text(criteria: str) -> np.ndarray:
        vecs = []
        for ln in (criteria or "").split("\n"):
            ln = ln.strip()
            if ln and ln in sentence2vec:
                v = sentence2vec[ln]
                vecs.append(v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v, dtype=np.float32))
        if not vecs:
            if sentence2vec:
                sample = next(iter(sentence2vec.values()))
                d = int(sample.shape[-1]) if hasattr(sample, "shape") else len(sample)
                return np.zeros(d, dtype=np.float32)
            return np.zeros(768, dtype=np.float32)
        return np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)

    def build(rows: List[Dict[str, str]], is_train: bool):
        s1_p = np.array([extract_rdkit_physchem_features(r.get("smiless", "")) for r in rows], dtype=np.float32)
        s1_fp = np.stack([extract_morgan_fp_mean(r.get("smiless", "")) for r in rows], axis=0)
        s2_pr = np.array(
            [
                extract_trial_prior_vector(
                    r["nctid"], protein_meta, target_priors, r["nctid"] in prot_embs,
                    exclude_label=(int(r["label"]) if is_train else None),
                )
                for r in rows
            ],
            dtype=np.float32,
        )
        s2_esm = (
            np.stack(
                [prot_embs[r["nctid"]].numpy() if r["nctid"] in prot_embs else np.zeros(prot_dim, dtype=np.float32) for r in rows],
                axis=0,
            )
            if prot_dim > 0
            else np.zeros((len(rows), 1), dtype=np.float32)
        )
        ms_all = np.array(
            [(ms_data.get(r["nctid"]) or {}).get("features", [0.0] * len(MULTISCALE_FEATURE_NAMES)) for r in rows],
            dtype=np.float32,
        )
        # Indices in MULTISCALE_FEATURE_NAMES:
        # 0:pathway_count, 1:ppi_degree, 2:ppi_score, 3:safety_liabilities, 4:lof_intolerance,
        # 5:sm_tractability (DROP in time-invariant), 6:ab_tractability (DROP), 7:disease_genetic_match
        ms_no_tract = ms_all[:, [0, 1, 2, 3, 4, 7]]
        s5_clin = np.array(
            [extract_clinical_protocol_features(r, icd_priors, exclude_label=(int(r["label"]) if is_train else None)) for r in rows],
            dtype=np.float32,
        )
        s5_txt = np.stack([prot_mean_text(r.get("criteria", "")) for r in rows], axis=0)
        return s1_p, s1_fp, s2_pr, s2_esm, ms_all, ms_no_tract, s5_clin, s5_txt

    tr_b = build(tr_rows, True)
    va_b = build(va_rows, False)
    te_b = build(te_rows, False)

    fp_tr, (fp_va, fp_te) = fit_svd_transform(tr_b[1], [va_b[1], te_b[1]], 16)
    esm_tr, (esm_va, esm_te) = fit_svd_transform(tr_b[3], [va_b[3], te_b[3]], 16)
    txt_tr, (txt_va, txt_te) = fit_svd_transform(tr_b[7], [va_b[7], te_b[7]], 16)

    def fit_ens(X_tr, X_va, X_te):
        hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.04, max_depth=4, min_samples_leaf=20, l2_regularization=2.0, random_state=42)
        et = ExtraTreesClassifier(n_estimators=300, max_depth=8, min_samples_leaf=8, max_features="sqrt", n_jobs=-1, random_state=42)
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.15, max_iter=1000, random_state=42))
        hgb.fit(X_tr, y_tr); et.fit(X_tr, y_tr); lr.fit(X_tr, y_tr)
        w1, _ = fit_convex_fusion_weight(y_va.tolist(), hgb.predict_proba(X_va)[:, 1].tolist(), et.predict_proba(X_va)[:, 1].tolist(), "brier")
        va1 = apply_convex_fusion(hgb.predict_proba(X_va)[:, 1].tolist(), et.predict_proba(X_va)[:, 1].tolist(), w1)
        te1 = apply_convex_fusion(hgb.predict_proba(X_te)[:, 1].tolist(), et.predict_proba(X_te)[:, 1].tolist(), w1)
        w2, _ = fit_convex_fusion_weight(y_va.tolist(), va1, lr.predict_proba(X_va)[:, 1].tolist(), "brier")
        return apply_convex_fusion(te1, lr.predict_proba(X_te)[:, 1].tolist(), w2)

    X_mol_tr = np.hstack([tr_b[0], fp_tr, tr_b[6], txt_tr])
    X_mol_va = np.hstack([va_b[0], fp_va, va_b[6], txt_va])
    X_mol_te = np.hstack([te_b[0], fp_te, te_b[6], txt_te])

    X_inv_tr = np.hstack([X_mol_tr, tr_b[2], esm_tr, tr_b[5]])
    X_inv_va = np.hstack([X_mol_va, va_b[2], esm_va, va_b[5]])
    X_inv_te = np.hstack([X_mol_te, te_b[2], esm_te, te_b[5]])

    X_full_tr = np.hstack([X_mol_tr, tr_b[2], esm_tr, tr_b[4]])
    X_full_va = np.hstack([X_mol_va, va_b[2], esm_va, va_b[4]])
    X_full_te = np.hstack([X_mol_te, te_b[2], esm_te, te_b[4]])

    p_mol = fit_ens(X_mol_tr, X_mol_va, X_mol_te)
    p_inv = fit_ens(X_inv_tr, X_inv_va, X_inv_te)
    p_full = fit_ens(X_full_tr, X_full_va, X_full_te)

    return {
        "mol_clinical": compute_binary_metrics_pure(y_te.tolist(), p_mol),
        "time_invariant_no_tractability": compute_binary_metrics_pure(y_te.tolist(), p_inv),
        "full_5scale_with_tractability": compute_binary_metrics_pure(y_te.tolist(), p_full),
        "delong_time_invariant_vs_mol": delong_roc_test(y_te.tolist(), p_mol, p_inv),
        "delong_full_vs_time_invariant": delong_roc_test(y_te.tolist(), p_inv, p_full),
        "bootstrap_full_vs_time_invariant": paired_bootstrap_delta(y_te.tolist(), p_inv, p_full, n_boot=500),
    }


def generate_fig6(out_dir: Path, audit_by_phase: Dict[str, Any], pooled_onc: Dict[str, Any]) -> List[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return []

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))

    # Panel a: Pooled Oncology Subtypes (Phases I-III, N=1,153 cancer trials)
    ax = axes[0]
    sub = pooled_onc.get("oncology_subtypes") or {}
    items = sorted(sub.items(), key=lambda kv: kv[1]["roc_auc"])
    if items:
        labels = [f"{k.split(' (')[0]} (n={v['n']})" for k, v in items]
        vals = [v["roc_auc"] for _, v in items]
        bvals = [v.get("baseline_roc_auc", 0.5) for _, v in items]
        y = np.arange(len(items))
        ax.barh(y - 0.18, bvals, height=0.34, color="#999999", alpha=0.7, label="Base Zero-Shot Kev-4B")
        ax.barh(y + 0.18, vals, height=0.34, color="#0072B2", label="Murshid804 + Clinical-Kev")
        for yi, v in zip(y, vals):
            ax.text(v + 0.008, yi + 0.18, f"{v:.3f}", va="center", fontsize=7.5, fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_xlim(0.42, 0.96)
        ax.set_ylim(-0.6, len(items) + 0.95)
        ax.axvline(0.5, color="#888888", ls="--", lw=0.7)
        ax.set_xlabel("Held-Out ROC-AUC")
        ax.set_title("a  Oncology Subtypes (Pooled Ph I–III)", loc="left", fontweight="bold")
        ax.legend(frameon=False, fontsize=7.2, loc="upper left", ncol=1)

    # Panel b: Clinical & Biological Subgroups in Phase III (or Pooled)
    ax = axes[1]
    ph3 = audit_by_phase.get("phase_III") or pooled_onc
    bar_rows: List[Tuple[str, float, str]] = []
    for grp_key, color in [
        ("oncology_broad_class", "#D55E00"),
        ("regimen_oncology", "#009E73"),
        ("sponsor_all", "#0072B2"),
        ("target_mapping", "#CC79A7"),
    ]:
        for k, v in (ph3.get(grp_key) or {}).items():
            bar_rows.append((f"{k} (n={v['n']})", v["roc_auc"], color))
    if bar_rows:
        y = np.arange(len(bar_rows))
        ax.barh(y, [r[1] for r in bar_rows], color=[r[2] for r in bar_rows], height=0.62)
        for yi, (_, v, _) in enumerate(bar_rows):
            ax.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=7.3, fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in bar_rows], fontsize=7.3)
        ax.set_xlim(0.50, 0.94)
        ax.set_xlabel("Phase III ROC-AUC")
        ax.set_title("b  Clinical & Biological Subgroups (Ph III)", loc="left", fontweight="bold")

    # Panel c: Oncology-Specific Confidence-Gated Triage across Phases I-III
    ax = axes[2]
    colors = {"phase_I": "#E69F00", "phase_II": "#0072B2", "phase_III": "#009E73"}
    for pk, lbl in [("phase_I", "Oncology Ph I"), ("phase_II", "Oncology Ph II"), ("phase_III", "Oncology Ph III")]:
        tcurve = (audit_by_phase.get(pk) or {}).get("oncology_triage_curve") or []
        pts = [
            (r["coverage"] * 100.0, r["accuracy"] * 100.0)
            for r in tcurve
            if r.get("accuracy") is not None and r.get("auto_decided_trials", 0) >= 5
        ]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=colors[pk], lw=2.0, ms=5, label=lbl)
    ax.set_xlabel("Auto-Decided Oncology Coverage (%)")
    ax.set_ylabel("Accuracy on Auto-Decided Cancer Trials (%)")
    ax.set_ylim(50, 100)
    ax.set_xlim(0, 105)
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_title("c  Oncology Confidence-Gated Triage", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.8, loc="lower left")

    fig.tight_layout()
    saved: List[Path] = []
    for ext in ("pdf", "png"):
        p = out_dir / f"fig6_oncology_and_subgroup_audit.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        saved.append(p)
    plt.close(fig)
    return saved


def build_oncology_latex_table(pooled_onc: Dict[str, Any]) -> str:
    lines = [
        "% Auto-generated Oncology Subgroup Audit Table (scripts/run_deep_subgroup_audit.py)",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{\\textbf{Oncology deep-dive subgroup performance (pooled held-out TOP Phases I--III, $N = 1{,}153$ cancer trials).} Exact paired DeLong tests compare Murshid804 + LoRA \\texttt{Clinical-Kev-4B} against base zero-shot \\texttt{Kev-4B}.}",
        "\\label{tab:oncology}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Oncology Subgroup & $N$ & Prev. & ROC-AUC & PR-AUC & $\\Delta$ROC vs.\\ Base LLM & DeLong $p$ \\\\",
        "\\midrule",
    ]
    for sec in ("oncology_broad_class", "oncology_subtypes", "regimen_oncology", "sponsor_oncology"):
        for name, v in (pooled_onc.get(sec) or {}).items():
            d_str = f"{v['delta_roc_vs_baseline']:+.4f}" if "delta_roc_vs_baseline" in v else "--"
            p_str = f"{v['delong_p_vs_baseline']:.3g} ({v['delong_sig']})" if "delong_p_vs_baseline" in v else "--"
            safe_name = name.replace("&", "\\&").replace(">=", "$\\ge$")
            lines.append(
                f"{safe_name} & {v['n']} & {v['prevalence']:.3f} & {v['roc_auc']:.4f} & "
                f"{v['pr_auc']:.4f} & {d_str} & {p_str} \\\\"
            )
        lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}", "}", "\\end{table}", ""]
    return "\n".join(lines)


def _fmt_group_md(title: str, grp: Dict[str, Any]) -> List[str]:
    if not grp:
        return []
    out = [
        f"### {title}",
        "",
        "| Subgroup | N | Prev. | ROC-AUC | PR-AUC | Brier | Base LLM ROC | Delta ROC | DeLong p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in grp.items():
        b_roc = f"{v['baseline_roc_auc']:.4f}" if "baseline_roc_auc" in v else "—"
        d_roc = f"{v['delta_roc_vs_baseline']:+.4f}" if "delta_roc_vs_baseline" in v else "—"
        pval = f"{v['delong_p_vs_baseline']:.3g} (`{v['delong_sig']}`)" if "delong_p_vs_baseline" in v else "—"
        out.append(
            f"| {k} | {v['n']} | {v['prevalence']:.3f} | **{v['roc_auc']:.4f}** | {v['pr_auc']:.4f} | "
            f"{v['brier_score']:.4f} | {b_roc} | {d_roc} | {pval} |"
        )
    out.append("")
    return out


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.replot_only:
        existing = load_json(args.output_dir / "deep_subgroup_audit.json")
        if not existing:
            raise FileNotFoundError(f"Missing {args.output_dir / 'deep_subgroup_audit.json'} for --replot-only.")
        figs = generate_fig6(args.output_dir, existing.get("by_phase") or {}, existing.get("pooled_all_phases") or {})
        print(f"Re-rendered {len(figs)} Oncology & Subgroup figure files: {[p.name for p in figs]}")
        return
    protocol_cache = load_json(args.results_dir / "protocol_cache" / "ctgov_v2_protocol_cache.json")

    audit_by_phase: Dict[str, Any] = {}
    pooled_rows: List[Dict[str, str]] = []
    pooled_probs: List[float] = []
    pooled_base: List[Optional[float]] = []
    pooled_pmeta: Dict[str, Any] = {}
    pooled_mdata: Dict[str, Any] = {}
    tract_ablation: Dict[str, Any] = {}

    for phase in ("I", "II", "III"):
        rows = load_csv(args.data_dir / f"phase_{phase}_test.csv")
        if not rows:
            continue
        nctids = [r["nctid"] for r in rows]

        clin_stack = load_json(args.results_dir / "clinical_kev_4b" / f"phase_{phase}" / "test_stack_probs.json").get("stack_probs")
        base_stack = load_json(args.results_dir / "kev_local" / f"phase_{phase}" / "test_stack_probs.json").get("stack_probs")
        hyb_sigs = load_json(args.results_dir / "multiscale_hybrid" / f"phase_{phase}" / "test_hybrid_signals.json")
        hyb_probs = [float(hyb_sigs.get(nid, {}).get("prob_calibrated", 0.5)) for nid in nctids] if hyb_sigs else []

        probs = clin_stack if (clin_stack and len(clin_stack) == len(rows)) else (
            base_stack if (base_stack and len(base_stack) == len(rows)) else hyb_probs
        )
        if not probs:
            continue

        base_zs = load_zeroshot_probs(args.results_dir / "kev_local" / f"phase_{phase}", nctids)
        pmeta = load_json(args.results_dir / "protein_cache" / f"phase_{phase}_protein_metadata.json")
        mdata = load_json(args.results_dir / "multiscale_cache" / f"phase_{phase}_multiscale.json")

        audit_by_phase[f"phase_{phase}"] = run_comprehensive_subgroup_audit(
            rows=rows,
            probs=probs,
            baseline_probs=base_zs,
            protein_meta=pmeta,
            multiscale_data=mdata,
            protocol_cache=protocol_cache,
            min_n=args.min_n,
        )

        pooled_rows.extend(rows)
        pooled_probs.extend(probs)
        pooled_base.extend(base_zs)
        pooled_pmeta.update(pmeta)
        pooled_mdata.update(mdata)

        if not args.skip_tractability_ablation:
            res = run_time_invariant_biology_ablation(phase, args.data_dir, args.results_dir)
            if res is not None:
                tract_ablation[f"phase_{phase}"] = res

    pooled_audit = run_comprehensive_subgroup_audit(
        rows=pooled_rows,
        probs=pooled_probs,
        baseline_probs=pooled_base,
        protein_meta=pooled_pmeta,
        multiscale_data=pooled_mdata,
        protocol_cache=protocol_cache,
        min_n=args.min_n,
    )

    report = {
        "pooled_all_phases": pooled_audit,
        "by_phase": audit_by_phase,
        "time_invariant_tractability_ablation": tract_ablation,
    }
    (args.output_dir / "deep_subgroup_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output_dir / "tables_oncology_latex.tex").write_text(build_oncology_latex_table(pooled_audit), encoding="utf-8")

    md: List[str] = [
        "# Murshid804 Deep Oncology (Cancer) & Clinical Subgroup Audit",
        "",
        f"Pooled Held-Out Oncology Cohort across Phases I–III: **N = {pooled_audit['oncology_overall']['n']:,}** "
        f"(prevalence = `{pooled_audit['oncology_overall']['prevalence']:.3f}`, "
        f"ROC-AUC = **`{pooled_audit['oncology_overall']['metrics'].get('roc_auc', 0):.4f}`**, "
        f"PR-AUC = **`{pooled_audit['oncology_overall']['metrics'].get('pr_auc', 0):.4f}`**).",
        "",
    ]
    md += _fmt_group_md("Oncology Broad Class (Solid Tumor vs. Hematologic — Pooled Phases I–III)", pooled_audit["oncology_broad_class"])
    md += _fmt_group_md("Oncology Organ Subtypes (Pooled Phases I–III)", pooled_audit["oncology_subtypes"])
    md += _fmt_group_md("Oncology Regimen Complexity (Monotherapy vs. Combination)", pooled_audit["regimen_oncology"])
    md += _fmt_group_md("Oncology Sponsor Class (Industry vs. Academic/NIH)", pooled_audit["sponsor_oncology"])
    md += _fmt_group_md("All Trials — Target Mapping, Organ Safety & Genetic Support Strata", {
        **pooled_audit["target_mapping"],
        **pooled_audit["organ_safety_strata"],
        **pooled_audit["genetic_support_strata"],
    })

    for ph in ("I", "II", "III"):
        pa = audit_by_phase.get(f"phase_{ph}")
        if not pa:
            continue
        onc = pa["oncology_overall"]
        md.append(
            f"- **Oncology Phase {ph} (`N = {onc['n']}`, prev `{onc['prevalence']:.3f}`):** "
            f"ROC-AUC **`{onc['metrics'].get('roc_auc', 0):.4f}`** | PR-AUC **`{onc['metrics'].get('pr_auc', 0):.4f}`** | "
            f"Brier `{onc['metrics'].get('brier_score', 0):.4f}`"
        )
    md.append("")

    if tract_ablation:
        md += [
            "## Time-Invariant Biology Ablation (Dropping Open Targets `sm_tractability` & `ab_tractability`)",
            "",
            "| Phase | Mol+Clinical ROC | Time-Invariant Bio ROC (No Tract.) | Full 5-Scale Bio ROC | Delta (Full vs Time-Inv) | DeLong p |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for ph in ("I", "II", "III"):
            tr = tract_ablation.get(f"phase_{ph}")
            if not tr:
                continue
            dl = tr["delong_full_vs_time_invariant"]
            md.append(
                f"| Phase {ph} | {tr['mol_clinical']['roc_auc']:.4f} | "
                f"**{tr['time_invariant_no_tractability']['roc_auc']:.4f}** | "
                f"{tr['full_5scale_with_tractability']['roc_auc']:.4f} | "
                f"{dl['delta_auc']:+.4f} | {dl['p_value']:.4g} (`{dl['significance']}`) |"
            )
        md.append("")

    md_text = "\n".join(md) + "\n"
    (args.output_dir / "deep_subgroup_audit.md").write_text(md_text, encoding="utf-8")
    print(md_text)

    if not args.skip_plots:
        figs = generate_fig6(args.output_dir, audit_by_phase, pooled_audit)
        if figs:
            print(f"Saved {len(figs)} Oncology & Subgroup figure files: {[p.name for p in figs]}")


if __name__ == "__main__":
    main()
