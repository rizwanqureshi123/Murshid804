#!/usr/bin/env python3
"""Run Reviewer-Grade Stress Tests for Nature Machine Intelligence / npj Digital Medicine:
  1. Strict Cross-Phase Cold-Start Generalization (Unseen Drugs & Unseen Protein Targets
     with zero SMILES or UniProt overlap against ANY pre-2014 train/valid split).
  2. Vickers & Elkin (2006) Decision Curve Analysis (DCA — Net Portfolio/Clinical Benefit
     and Net Futile Trials Avoided per 100 across threshold probabilities).
  3. Within-Protocol Design Stratification (Randomized vs. Single-Arm, Blinded vs. Open-Label,
     Controlled vs. Uncontrolled, Multinational vs. Single-Country).

Outputs under `results/publication_package/`:
  - `extended_stress_tests.json`
  - `extended_stress_tests.md`
  - `tables_extended_latex.tex`
  - `ext_fig1_coldstart_dca_protocol.pdf` (+ 300 DPI `.png`)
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

from murshid804.protein_mapping import parse_list_field
from murshid804.subgroup_analysis import (
    _extract_uniprot_set,
    compute_decision_curve,
    run_cold_start_and_protocol_audit,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Murshid804 Cold-Start, DCA, and Within-Protocol Stress Tests.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "vendor" / "hint" / "data")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_DIR / "results")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "results" / "publication_package")
    parser.add_argument("--min-n", type=int, default=12)
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--replot-only", action="store_true", help="Re-render Extended Data Fig. 1 from extended_stress_tests.json.")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_zeroshot_probs(kev_dir: Path, nctids: List[str]) -> List[Optional[float]]:
    raw = load_json(kev_dir / "test_jev_zeroshot.json")
    if isinstance(raw, dict):
        items = raw.get("results", list(raw.values()))
    elif isinstance(raw, list):
        items = raw
    else:
        items = []
    mp: Dict[str, float] = {}
    for rec in items:
        if isinstance(rec, dict) and rec.get("nctid"):
            val = rec.get("pass_probability", rec.get("prob_pass", rec.get("probability")))
            if val is not None:
                mp[str(rec["nctid"])] = float(val)
    return [mp.get(nid) for nid in nctids]


def generate_extended_fig1(out_dir: Path, report: Dict[str, Any]) -> List[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed; skipping Extended Data Fig. 1 rendering.")
        return []

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.8,
            "axes.titlesize": 9.8,
            "axes.labelsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.dpi": 300,
            "pdf.fonttype": 42,
        }
    )

    C_GREY = "#7F7F7F"
    C_BLUE = "#0072B2"
    C_TEAL = "#009E73"
    C_ORANGE = "#E69F00"
    C_RED = "#D55E00"
    C_PURPLE = "#CC79A7"

    pooled = report.get("pooled_all_phases") or {}
    has_proto = bool(pooled.get("protocol_allocation") or pooled.get("protocol_masking"))
    n_panels = 3 if has_proto else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(14.2 if has_proto else 11.2, 4.5))

    # ------------------------------------------------------------------
    # Panel a: Strict Cross-Phase Cold-Start (Unseen Drugs & Targets)
    # ------------------------------------------------------------------
    ax = axes[0]
    cold_rows: List[Tuple[str, float, float, int, str]] = []
    for grp_key, short_map in [
        (
            "drug_novelty",
            {
                "Strictly Unseen Drug (0 SMILES overlap)": "Unseen\nDrug",
                "Seen Drug (>=1 SMILES in pre-2014)": "Seen\nDrug",
            },
        ),
        (
            "target_novelty",
            {
                "Strictly Unseen Target (0 UniProt overlap)": "Unseen\nTarget",
                "Seen Target (>=1 UniProt in pre-2014)": "Seen\nTarget",
            },
        ),
    ]:
        grp = pooled.get(grp_key) or {}
        for orig_k, nice_lbl in short_map.items():
            if orig_k in grp:
                v = grp[orig_k]
                cold_rows.append(
                    (
                        f"{nice_lbl}\n(n={v['n']:,})",
                        float(v["roc_auc"]),
                        float(v.get("baseline_roc_auc", 0.5)),
                        int(v["n"]),
                        str(v.get("delong_sig", "")),
                    )
                )

    if cold_rows:
        x = np.arange(len(cold_rows))
        w = 0.34
        b_base = ax.bar(x - w / 2, [r[2] for r in cold_rows], w, color=C_GREY, alpha=0.80, label="Base Zero-Shot Kev-4B")
        b_mur = ax.bar(x + w / 2, [r[1] for r in cold_rows], w, color=C_BLUE, label="Murshid804 + Clinical-Kev")
        for rect, r in zip(b_mur, cold_rows):
            sig = r[4] if r[4] and r[4] != "ns" else ""
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                r[1] + 0.012,
                f"{r[1]:.3f}\n{sig}".strip(),
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
        for rect, r in zip(b_base, cold_rows):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                r[2] + 0.010,
                f"{r[2]:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color="#444444",
            )
        ax.axhline(0.50, color="#999999", ls="--", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([r[0] for r in cold_rows], fontsize=8.0)
        ax.set_ylim(0.45, 0.94)
        ax.set_ylabel("Held-Out ROC-AUC (Phases I–III)")
        ax.set_title("a | Strict Cold-Start Novel Drug & Target Audit", pad=10)
        ax.legend(loc="upper center", ncol=2, fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel b: Decision Curve Analysis (Phase II & Phase III Net Benefit)
    # ------------------------------------------------------------------
    ax = axes[1]
    dca_all = report.get("decision_curve_analysis") or {}
    # Plot Phase II (primary efficacy bottleneck) + Phase III
    for ph, col_m, col_all, lbl_m in [
        ("phase_II", C_TEAL, "#99D8C9", "Murshid804 + Clinical-Kev (Ph II)"),
        ("phase_III", C_RED, "#F4A582", "Murshid804 + Clinical-Kev (Ph III)"),
    ]:
        d = dca_all.get(ph) or {}
        pts_m = d.get("murshid_clinical_kev") or []
        pts_b = d.get("base_zeroshot_kev") or []
        if pts_m:
            ts = [p["threshold"] for p in pts_m]
            ax.plot(ts, [p["net_benefit_model"] for p in pts_m], "-", color=col_m, lw=2.1, label=lbl_m)
            ax.plot(ts, [p["net_benefit_all"] for p in pts_m], ":", color=col_all, lw=1.4, label=f"Advance All ({ph.replace('phase_', 'Ph ')})")
        if pts_b and ph == "phase_III":
            ts_b = [p["threshold"] for p in pts_b]
            ax.plot(ts_b, [p["net_benefit_model"] for p in pts_b], "--", color=C_ORANGE, lw=1.5, label="Base Zero-Shot Kev-4B (Ph III)")
    ax.axhline(0.0, color=C_GREY, ls="-", lw=1.0, label="Advance None (0.0)")
    ax.set_xlim(0.15, 0.88)
    ax.set_ylim(-0.08, 0.74)
    ax.set_xlabel("Decision Threshold Probability ($p_t$)")
    ax.set_ylabel("Net Benefit (TP/N − FP/N × odds)")
    ax.set_title("b | Decision Curve Analysis (Clinical Utility)", pad=10)
    ax.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
    ax.grid(alpha=0.22, lw=0.6)

    # ------------------------------------------------------------------
    # Panel c: Within-Protocol Design Stratification (Anti-Shortcut Audit)
    # ------------------------------------------------------------------
    if has_proto:
        ax = axes[2]
        prows: List[Tuple[str, float, float, str]] = []
        for grp_key, col in [
            ("protocol_allocation", C_BLUE),
            ("protocol_masking", C_TEAL),
            ("protocol_control_arm", C_ORANGE),
            ("protocol_geography", C_PURPLE),
        ]:
            for k, v in (pooled.get(grp_key) or {}).items():
                prows.append((f"{k} (n={v['n']:,})", float(v["roc_auc"]), float(v.get("baseline_roc_auc", 0.5)), col))
        if prows:
            y = np.arange(len(prows))
            ax.barh(y - 0.16, [r[2] for r in prows], height=0.30, color=C_GREY, alpha=0.65, label="Base LLM")
            ax.barh(y + 0.16, [r[1] for r in prows], height=0.30, color=[r[3] for r in prows], label="Murshid804 + Clinical-Kev")
            for yi, r in enumerate(prows):
                ax.text(r[1] + 0.008, yi + 0.16, f"{r[1]:.3f}", va="center", fontsize=7.4, fontweight="bold")
            ax.set_yticks(y)
            ax.set_yticklabels([r[0] for r in prows], fontsize=7.4)
            ax.set_xlim(0.45, 0.90)
            ax.set_ylim(-0.6, len(prows) + 0.75)
            ax.axvline(0.50, color="#999999", ls="--", lw=0.8)
            ax.set_xlabel("Held-Out ROC-AUC (Within Stratum)")
            ax.set_title("c | Within-Protocol Design Stratification", pad=10)
            ax.legend(loc="upper left", ncol=2, fontsize=7.2)

    fig.tight_layout()
    saved: List[Path] = []
    for ext in ("pdf", "png"):
        p = out_dir / f"ext_fig1_coldstart_dca_protocol.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        saved.append(p)
    plt.close(fig)
    return saved


def build_extended_latex_table(report: Dict[str, Any]) -> str:
    pooled = report.get("pooled_all_phases") or {}
    lines = [
        "% Auto-generated Extended Stress-Test Table (scripts/run_reviewer_stress_tests.py)",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{\\textbf{Reviewer stress tests: strict cross-phase cold-start drug/target generalization and within-protocol design stratification (held-out TOP Phases I--III, $N = 3{,}427$).} Cold-start strata exclude any SMILES or UniProt target appearing in \\emph{any} pre-2014 training or validation split across all three phases.}",
        "\\label{tab:extended}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "Audit Axis & Subgroup & $N$ & Prev. & ROC-AUC & PR-AUC & Base LLM ROC & DeLong $p$ \\\\",
        "\\midrule",
    ]
    sections = [
        ("Cold-Start Drug", "drug_novelty"),
        ("Cold-Start Target", "target_novelty"),
        ("Protocol Allocation", "protocol_allocation"),
        ("Protocol Masking", "protocol_masking"),
        ("Control Arm", "protocol_control_arm"),
        ("Trial Geography", "protocol_geography"),
    ]
    first = True
    for axis_lbl, key in sections:
        grp = pooled.get(key) or {}
        if not grp:
            continue
        if not first:
            lines.append("\\midrule")
        first = False
        for k, v in grp.items():
            nice_k = k.replace(">=", "$\\ge$").replace("&", "\\&").replace("\u2013", "--").replace("\u2014", "---")
            b_roc = f"{v['baseline_roc_auc']:.4f}" if "baseline_roc_auc" in v else "--"
            pval = (
                f"{v['delong_p_vs_baseline']:.3g} ({v['delong_sig']})"
                if "delong_p_vs_baseline" in v
                else "--"
            )
            lines.append(
                f"{axis_lbl} & {nice_k} & {v['n']:,} & {v['prevalence']:.3f} & "
                f"\\textbf{{{v['roc_auc']:.4f}}} & {v['pr_auc']:.4f} & {b_roc} & {pval} \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}", ""]
    return "\n".join(lines)


def _fmt_md_table(title: str, grp: Dict[str, Any]) -> List[str]:
    if not grp:
        return []
    out = [
        f"### {title}",
        "",
        "| Subgroup | N | Prev. | ROC-AUC | PR-AUC | Brier | Base LLM ROC | Delta ROC | DeLong p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in grp.items():
        b = f"{v['baseline_roc_auc']:.4f}" if "baseline_roc_auc" in v else "—"
        d = f"{v['delta_roc_vs_baseline']:+.4f}" if "delta_roc_vs_baseline" in v else "—"
        p = f"{v['delong_p_vs_baseline']:.3g} (`{v['delong_sig']}`)" if "delong_p_vs_baseline" in v else "—"
        out.append(
            f"| {k} | {v['n']} | {v['prevalence']:.3f} | **{v['roc_auc']:.4f}** | {v['pr_auc']:.4f} | "
            f"{v['brier_score']:.4f} | {b} | {d} | {p} |"
        )
    out.append("")
    return out


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.replot_only:
        existing = load_json(args.output_dir / "extended_stress_tests.json")
        if not existing:
            raise FileNotFoundError(f"Missing {args.output_dir / 'extended_stress_tests.json'} for --replot-only.")
        figs = generate_extended_fig1(args.output_dir, existing)
        print(f"Re-rendered {len(figs)} Extended Data Fig. 1 files: {[p.name for p in figs]}")
        return

    protocol_cache = load_json(args.results_dir / "protocol_cache" / "ctgov_v2_protocol_cache.json")

    # Build the STRICTEST cross-phase pre-2014 seen sets (all train + valid across Phases I, II, III)
    all_seen_smiles: set[str] = set()
    all_seen_targets: set[str] = set()
    for ph in ("I", "II", "III"):
        pmeta = load_json(args.results_dir / "protein_cache" / f"phase_{ph}_protein_metadata.json")
        for sp in ("train", "valid"):
            for r in load_csv(args.data_dir / f"phase_{ph}_{sp}.csv"):
                all_seen_smiles.update(parse_list_field(r.get("smiless", "")))
                all_seen_targets.update(_extract_uniprot_set(pmeta, r["nctid"]))

    by_phase: Dict[str, Any] = {}
    dca_by_phase: Dict[str, Any] = {}
    pooled_rows: List[Dict[str, str]] = []
    pooled_probs: List[float] = []
    pooled_base: List[Optional[float]] = []
    pooled_pmeta: Dict[str, Any] = {}

    for ph in ("I", "II", "III"):
        rows = load_csv(args.data_dir / f"phase_{ph}_test.csv")
        if not rows:
            continue
        nctids = [r["nctid"] for r in rows]
        y = [int(float(r["label"])) for r in rows]

        clin_stack = load_json(args.results_dir / "clinical_kev_4b" / f"phase_{ph}" / "test_stack_probs.json").get("stack_probs")
        hyb_sigs = load_json(args.results_dir / "multiscale_hybrid" / f"phase_{ph}" / "test_hybrid_signals.json")
        hyb_probs = [float(hyb_sigs.get(nid, {}).get("prob_calibrated", 0.5)) for nid in nctids] if hyb_sigs else []
        probs = clin_stack if (clin_stack and len(clin_stack) == len(rows)) else hyb_probs
        base_zs = load_zeroshot_probs(args.results_dir / "kev_local" / f"phase_{ph}", nctids)
        pmeta = load_json(args.results_dir / "protein_cache" / f"phase_{ph}_protein_metadata.json")

        by_phase[f"phase_{ph}"] = run_cold_start_and_protocol_audit(
            rows=rows,
            probs=probs,
            seen_smiles=all_seen_smiles,
            seen_targets=all_seen_targets,
            protein_meta=pmeta,
            protocol_cache=protocol_cache,
            baseline_probs=base_zs,
            min_n=args.min_n,
        )

        dca_entry: Dict[str, Any] = {
            "murshid_clinical_kev": compute_decision_curve(y, probs),
        }
        if hyb_probs:
            dca_entry["murshid_stage3a_hybrid"] = compute_decision_curve(y, hyb_probs)
        if all(b is not None for b in base_zs):
            dca_entry["base_zeroshot_kev"] = compute_decision_curve(y, [float(b) for b in base_zs])
        dca_by_phase[f"phase_{ph}"] = dca_entry

        pooled_rows.extend(rows)
        pooled_probs.extend(probs)
        pooled_base.extend(base_zs)
        pooled_pmeta.update(pmeta)

    pooled_audit = run_cold_start_and_protocol_audit(
        rows=pooled_rows,
        probs=pooled_probs,
        seen_smiles=all_seen_smiles,
        seen_targets=all_seen_targets,
        protein_meta=pooled_pmeta,
        protocol_cache=protocol_cache,
        baseline_probs=pooled_base,
        min_n=args.min_n,
    )

    report = {
        "strict_pre2014_counts": {
            "unique_seen_smiles": len(all_seen_smiles),
            "unique_seen_uniprot_targets": len(all_seen_targets),
            "protocol_cache_loaded": bool(protocol_cache),
        },
        "pooled_all_phases": pooled_audit,
        "by_phase": by_phase,
        "decision_curve_analysis": dca_by_phase,
    }

    (args.output_dir / "extended_stress_tests.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output_dir / "tables_extended_latex.tex").write_text(build_extended_latex_table(report), encoding="utf-8")

    md: List[str] = [
        "# Murshid804 Reviewer Stress Tests (Cold-Start, Decision Curve Analysis & Within-Protocol Audit)",
        "",
        f"Strict cross-phase pre-2014 reference universe: **{len(all_seen_smiles):,}** unique SMILES, "
        f"**{len(all_seen_targets):,}** unique UniProt targets across all train+valid splits (Phases I–III).",
        "",
    ]
    md += _fmt_md_table("Strict Cold-Start Drug Generalization (Pooled Phases I–III)", pooled_audit["drug_novelty"])
    md += _fmt_md_table("Strict Cold-Start Protein-Target Generalization (Pooled Phases I–III)", pooled_audit["target_novelty"])
    for ph in ("I", "II", "III"):
        bp = by_phase.get(f"phase_{ph}") or {}
        ud = (bp.get("drug_novelty") or {}).get("Strictly Unseen Drug (0 SMILES overlap)")
        ut = (bp.get("target_novelty") or {}).get("Strictly Unseen Target (0 UniProt overlap)")
        bits = []
        if ud:
            bits.append(f"Unseen Drugs (`n={ud['n']}`): ROC **{ud['roc_auc']:.4f}** / PR {ud['pr_auc']:.4f}")
        if ut:
            bits.append(f"Unseen Targets (`n={ut['n']}`): ROC **{ut['roc_auc']:.4f}** / PR {ut['pr_auc']:.4f}")
        if bits:
            md.append(f"- **Phase {ph}:** " + " | ".join(bits))
    md.append("")

    if pooled_audit["protocol_allocation"] or pooled_audit["protocol_masking"]:
        md += _fmt_md_table("Within-Protocol Allocation (Randomized vs. Non-Randomized/Single-Arm)", pooled_audit["protocol_allocation"])
        md += _fmt_md_table("Within-Protocol Masking (Blinded vs. Open-Label)", pooled_audit["protocol_masking"])
        md += _fmt_md_table("Within-Protocol Control Arm", pooled_audit["protocol_control_arm"])
        md += _fmt_md_table("Within-Protocol Geography (Multinational vs. Single-Country)", pooled_audit["protocol_geography"])

    md += [
        "### Decision Curve Analysis (DCA — Net Benefit & Futile Trials Avoided per 100)",
        "",
        "| Phase | Threshold $p_t$ | Murshid804 NB | Base LLM NB | Advance-All NB | Gain vs. Best Default | Net Futile Avoided / 100 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ph in ("I", "II", "III"):
        dm = {r["threshold"]: r for r in (dca_by_phase.get(f"phase_{ph}", {}).get("murshid_clinical_kev") or [])}
        db = {r["threshold"]: r for r in (dca_by_phase.get(f"phase_{ph}", {}).get("base_zeroshot_kev") or [])}
        for pt in (0.40, 0.50, 0.60, 0.70, 0.75):
            if pt in dm:
                rm = dm[pt]
                rb_nb = f"{db[pt]['net_benefit_model']:+.4f}" if pt in db else "—"
                md.append(
                    f"| Phase {ph} | {pt:.2f} | **{rm['net_benefit_model']:+.4f}** | {rb_nb} | "
                    f"{rm['net_benefit_all']:+.4f} | {rm['delta_vs_best_default']:+.4f} | **{rm['net_futile_avoided_per_100']:+.1f}** |"
                )
    md.append("")

    md_text = "\n".join(md) + "\n"
    (args.output_dir / "extended_stress_tests.md").write_text(md_text, encoding="utf-8")
    print(md_text)

    if not args.skip_plots:
        figs = generate_extended_fig1(args.output_dir, report)
        if figs:
            print(f"Saved {len(figs)} Extended Data Fig. 1 files: {[p.name for p in figs]}")


if __name__ == "__main__":
    main()
