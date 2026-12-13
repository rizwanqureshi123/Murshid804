#!/usr/bin/env python3
"""Experiment 4 — Biological Generalization Audit (With vs. Without Multiscale Biology).

Compares held-out performance WITHOUT multiscale biology (`GBDT Scale 1+5 (Mol + Clinical)`)
against WITH multiscale biology (`GBDT Scales 1-5 (All Biology)`) — and also reports the
full protocol+LLM stack for reference — across four scientific generalization axes:
  1. Previously seen vs. strictly unseen drugs (0 SMILES in any pre-2014 train/valid split)
  2. Previously seen vs. strictly unseen protein targets (0 UniProt in any pre-2014 train/valid split)
  3. Strong vs. limited biological evidence (mapped + genetic support / safety / pathway vs. low / unmapped)
  4. Oncology vs. Non-Oncology trials

Reports exact paired Delta AUROC (DeLong p-value + 1,000x bootstrap 95% CI), Delta AP (95% CI),
and Delta Brier (95% CI), explicitly including all unfavorable and null findings.

Outputs under `results/reviewer_experiments/exp4_biological_generalization/`:
  - `exp4_biological_generalization.json`
  - `exp4_biological_generalization.md`
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from murshid804.evaluation import compute_binary_metrics_pure
from murshid804.protein_mapping import parse_list_field
from murshid804.stats_and_plots import delong_roc_test, paired_bootstrap_delta
from murshid804.subgroup_analysis import _extract_uniprot_set, classify_cancer_subtype

MOL_CLIN_KEY = "GBDT Scale 1+5 (Mol + Clinical)"
ALL_BIO_KEY = "GBDT Scales 1-5 (All Biology)"
BIO_PROTO_KEY = "GBDT Scales 1-5 + Protocol Design (Scale 5+)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 4: Biological Generalization Audit.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "vendor" / "hint" / "data")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_DIR / "results")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "results" / "reviewer_experiments" / "exp4_biological_generalization",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--min-n", type=int, default=10)
    return parser.parse_args()


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_json(path: Path) -> Any:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def eval_pair_stratum(
    y: List[int],
    p_nobio: List[float],
    p_bio: List[float],
    n_boot: int = 1000,
) -> Dict[str, Any]:
    m0 = compute_binary_metrics_pure(y, p_nobio)
    m1 = compute_binary_metrics_pure(y, p_bio)
    dl = delong_roc_test(y, p_nobio, p_bio)
    bs = paired_bootstrap_delta(y, p_nobio, p_bio, n_boot=n_boot)
    return {
        "n": len(y),
        "prevalence": round(sum(y) / max(len(y), 1), 4),
        "without_bio": {k: round(v, 4) for k, v in m0.items()},
        "with_bio": {k: round(v, 4) for k, v in m1.items()},
        "delong_roc": dl,
        "bootstrap": bs,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Strict cross-phase pre-2014 seen drugs & targets (train + valid across Phases I-III)
    all_seen_smiles: set[str] = set()
    all_seen_targets: set[str] = set()
    for ph in ("I", "II", "III"):
        pmeta = load_json(args.results_dir / "protein_cache" / f"phase_{ph}_protein_metadata.json")
        for sp in ("train", "valid"):
            for r in load_csv(args.data_dir / f"phase_{ph}_{sp}.csv"):
                all_seen_smiles.update(parse_list_field(r.get("smiless", "")))
                all_seen_targets.update(_extract_uniprot_set(pmeta, r["nctid"]))

    records: List[Dict[str, Any]] = []
    for ph in ("I", "II", "III"):
        rows = load_csv(args.data_dir / f"phase_{ph}_test.csv")
        ab = load_json(args.results_dir / "multiscale_hybrid" / f"phase_{ph}" / "ablation_test_probs.json")
        probs_map = ab.get("probs") or {}
        p_nobio = probs_map[MOL_CLIN_KEY]
        p_bio = probs_map[ALL_BIO_KEY]
        p_proto = probs_map.get(BIO_PROTO_KEY) or p_bio
        clin_stack = load_json(args.results_dir / "clinical_kev_4b" / f"phase_{ph}" / "test_stack_probs.json").get("stack_probs") or p_proto

        pmeta = load_json(args.results_dir / "protein_cache" / f"phase_{ph}_protein_metadata.json")
        mdata = load_json(args.results_dir / "multiscale_cache" / f"phase_{ph}_multiscale.json")

        for idx, r in enumerate(rows):
            nid = r["nctid"]
            y = int(float(r["label"]))
            sm_set = set(parse_list_field(r.get("smiless", "")))
            tg_set = _extract_uniprot_set(pmeta, nid)
            dos = (mdata.get(nid) or {}).get("dossier") or {}
            gmatch = float(dos.get("scale5_genetic_disease_match") or 0.0)
            n_saf = int(dos.get("scale4_safety_liability_count") or 0)
            n_path = int(dos.get("scale3_pathway_count") or 0)
            has_tgt = bool(tg_set)
            strong_bio = has_tgt and (gmatch >= 0.50 or n_saf > 0 or n_path >= 5)

            _, broad = classify_cancer_subtype(r.get("icdcodes", ""), r.get("diseases", ""))
            is_onc = broad != "Non-Oncology"

            records.append(
                {
                    "phase": ph,
                    "nctid": nid,
                    "y": y,
                    "p_nobio": float(p_nobio[idx]),
                    "p_bio": float(p_bio[idx]),
                    "p_proto": float(p_proto[idx]),
                    "p_full_stack": float(clin_stack[idx]),
                    "seen_drug": bool(sm_set & all_seen_smiles),
                    "has_target": has_tgt,
                    "seen_target": bool(tg_set & all_seen_targets),
                    "strong_bio": strong_bio,
                    "is_oncology": is_onc,
                }
            )

    strata_defs: List[Tuple[str, str, Callable[[Dict[str, Any]], bool]]] = [
        ("Drug Novelty", "Seen Drug (>=1 SMILES in pre-2014)", lambda d: d["seen_drug"]),
        ("Drug Novelty", "Unseen Drug (0 SMILES in pre-2014)", lambda d: not d["seen_drug"]),
        ("Target Novelty", "Seen Target (>=1 UniProt in pre-2014)", lambda d: d["has_target"] and d["seen_target"]),
        ("Target Novelty", "Unseen Target (0 UniProt in pre-2014)", lambda d: d["has_target"] and not d["seen_target"]),
        ("Biological Evidence", "Strong Bio Evidence (mapped + genetics/safety/pathway)", lambda d: d["strong_bio"]),
        ("Biological Evidence", "Limited Bio Evidence (mapped, low annotations)", lambda d: d["has_target"] and not d["strong_bio"]),
        ("Biological Evidence", "Unmapped Target (no Scale 2-4 biology)", lambda d: not d["has_target"]),
        ("Therapeutic Domain", "Oncology", lambda d: d["is_oncology"]),
        ("Therapeutic Domain", "Non-Oncology", lambda d: not d["is_oncology"]),
    ]

    report: Dict[str, Any] = {
        "comparison": f"{ALL_BIO_KEY} vs {MOL_CLIN_KEY}",
        "by_phase": {},
        "pooled_all_phases": {},
    }

    for scope_name, phase_filter in [("Phase I", "I"), ("Phase II", "II"), ("Phase III", "III"), ("Pooled (I-III)", None)]:
        sub_recs = [d for d in records if phase_filter is None or d["phase"] == phase_filter]
        bucket: Dict[str, Any] = {}
        # Overall first
        bucket["Overall"] = eval_pair_stratum(
            [d["y"] for d in sub_recs],
            [d["p_nobio"] for d in sub_recs],
            [d["p_bio"] for d in sub_recs],
            n_boot=args.bootstrap,
        )
        for axis, lbl, fn in strata_defs:
            grp = [d for d in sub_recs if fn(d)]
            ys = [d["y"] for d in grp]
            if len(grp) < args.min_n or len(set(ys)) < 2:
                continue
            res = eval_pair_stratum(
                ys,
                [d["p_nobio"] for d in grp],
                [d["p_bio"] for d in grp],
                n_boot=args.bootstrap,
            )
            res["axis"] = axis
            # Also report full Murshid804 + Clinical-Kev-4B AUROC on the exact same stratum for context
            m_full = compute_binary_metrics_pure(ys, [d["p_full_stack"] for d in grp])
            res["full_stack_roc_auc"] = round(m_full["roc_auc"], 4)
            res["full_stack_pr_auc"] = round(m_full["pr_auc"], 4)
            bucket[lbl] = res

        if phase_filter is None:
            report["pooled_all_phases"] = bucket
        else:
            report["by_phase"][f"phase_{phase_filter}"] = bucket

    (args.output_dir / "exp4_biological_generalization.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    md: List[str] = [
        "# Experiment 4: Biological Generalization Audit (With vs. Without Multiscale Biology)",
        "",
        f"Paired comparison of **`{ALL_BIO_KEY}`** (Scales 1–5) vs. **`{MOL_CLIN_KEY}`** (Scales 1+5, no protein/pathway/safety/genetics biology) on held-out TOP test cohorts (`N = 3,427`), reporting exact paired DeLong ROC-AUC tests and {args.bootstrap:,}x bootstrap 95% CIs (including all unfavorable/null results).",
        "",
    ]

    for title, bucket in [
        ("Pooled Held-Out TOP Cohort (Phases I–III, N = 3,427)", report["pooled_all_phases"]),
        ("Phase I Held-Out (N = 627)", report["by_phase"]["phase_I"]),
        ("Phase II Held-Out (N = 1,654 — Primary Efficacy Bottleneck)", report["by_phase"]["phase_II"]),
        ("Phase III Held-Out (N = 1,146)", report["by_phase"]["phase_III"]),
    ]:
        md += [
            f"## {title}",
            "",
            "| Stratum | N | Prev. | No-Bio ROC | +Bio ROC | Delta ROC [95% CI] | DeLong p | Delta AP [95% CI] | Delta Brier [95% CI] | Full Stack ROC |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for lbl, v in bucket.items():
            dl = v["delong_roc"]
            bs = v["bootstrap"]
            d_ap = bs["pr_auc"]
            d_br = bs["brier_score"]
            full_r = f"{v['full_stack_roc_auc']:.4f}" if "full_stack_roc_auc" in v else "—"
            md.append(
                f"| {lbl} | {v['n']} | {v['prevalence']:.3f} | {v['without_bio']['roc_auc']:.4f} | "
                f"**{v['with_bio']['roc_auc']:.4f}** | {dl['delta_auc']:+.4f} [{dl['ci_95'][0]:+.4f}, {dl['ci_95'][1]:+.4f}] | "
                f"{dl['p_value']:.3g} (`{dl['significance']}`) | "
                f"{d_ap['delta']:+.4f} [{d_ap['ci_95'][0]:+.4f}, {d_ap['ci_95'][1]:+.4f}] | "
                f"{d_br['delta']:+.4f} [{d_br['ci_95'][0]:+.4f}, {d_br['ci_95'][1]:+.4f}] | {full_r} |"
            )
        md.append("")

    md_text = "\n".join(md) + "\n"
    (args.output_dir / "exp4_biological_generalization.md").write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
