#!/usr/bin/env python3
"""Experiment 8 (Test 2) — Strict Entity De-Identification Stress Test (Config E).

Directly bounds web-scale LLM pretraining memorization on TOP Phases I–III by stripping
ALL explicit trial and entity identifiers from Clinical-Kev-4B inference dossiers while
retaining Experiment 1's strict cross-phase validation filter (106 exposed val IDs excluded):

  Config E1 (`deid_entities`):
    - Omits `nctid`
    - Replaces drug names with generic placeholders `[DRUG_1]`, `[DRUG_2]`, ...
    - Omits trial title, brief summary, site count, and arm count (immutable design class only)
    - Scrubs any drug names, sponsor names, and `NCT########` occurrences from eligibility
      criteria and primary outcome text
    - Retains disease/ICD-10, anonymized eligibility criteria, multiscale biology (Scales 2–5),
      and immutable Stage 3A hybrid probability (`p_A`)

  Config E2 (`deid_entities_and_targets`, enabled with `--include-mask-targets`):
    - All of E1 plus masks target UniProt IDs, gene symbols, and protein names to `[TARGET_k]`,
      retaining only mechanism-of-action class and numeric multiscale biology (Scales 3–5).

Compares Config E directly against:
  - Stage 3A Hybrid (immutable protocol) via paired DeLong test (does the adapted LLM still
    add statistically significant lift without trial/drug/sponsor identity?)
  - Archived Config A (full inputs) and Config D (immutable protocol + no NCT ID) from Exp 2.

Outputs under `results/reviewer_experiments/exp8_deidentified_stress_test/`:
  - `exp8_deid_report.json`
  - `exp8_deid_report.md`
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from murshid804.stats_and_plots import delong_roc_test, paired_bootstrap_delta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 8: Strict Entity De-Identification Dossier Stress Test (Config E)."
    )
    parser.add_argument("--phases", nargs="+", choices=["I", "II", "III"], default=["I", "II", "III"])
    parser.add_argument("--provider", choices=["local", "typesafe", "openrouter"], default="local")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8010")
    parser.add_argument("--model", type=str, default="clinical-kev-4b")
    parser.add_argument(
        "--retrain-stage3a",
        action="store_true",
        help="Retrain immutable Stage 3A hybrid if not already present under exp2_protocol_id_robustness/stage3a_immutable.",
    )
    parser.add_argument(
        "--include-mask-targets",
        action="store_true",
        help="Also run Config E2 (anonymizing target UniProt/gene/protein names to [TARGET_k]).",
    )
    parser.add_argument(
        "--exp2-dir",
        type=Path,
        default=PROJECT_DIR / "results" / "reviewer_experiments" / "exp2_protocol_id_robustness",
        help="Existing Experiment 2 output directory (for immutable Stage 3A signals and Config A/D comparison).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "results" / "reviewer_experiments" / "exp8_deidentified_stress_test",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=0, help="Optional row limit for fast smoke tests.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run_cmd(cmd: List[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def load_json(path: Path) -> Any:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def align_probs_by_nctid(
    ref_payload: Dict[str, Any],
    cand_payload: Dict[str, Any],
    ref_key: str = "stack_probs",
    cand_key: str = "stack_probs",
) -> Optional[Tuple[List[int], List[float], List[float]]]:
    """Align two test_stack_probs.json payloads strictly by NCT ID."""
    r_ids = ref_payload.get("nctids") or []
    c_ids = cand_payload.get("nctids") or []
    if not r_ids or not c_ids:
        return None
    r_map = dict(zip(r_ids, ref_payload.get(ref_key) or []))
    c_map = dict(zip(c_ids, cand_payload.get(cand_key) or []))
    y_map = dict(zip(c_ids, cand_payload.get("labels") or []))
    common = [nid for nid in c_ids if nid in r_map and nid in c_map]
    if len(common) < 10:
        return None
    labels = [int(y_map[nid]) for nid in common]
    if len(set(labels)) < 2:
        return None
    return labels, [float(r_map[nid]) for nid in common], [float(c_map[nid]) for nid in common]


def resolve_stage3a_dir(phase: str, exp2_dir: Path, retrain: bool, py: str) -> Tuple[Path, str]:
    """Locate immutable Stage 3A hybrid signals (or retrain if requested; fallback to full)."""
    imm_dir = exp2_dir / "stage3a_immutable" / f"phase_{phase}"
    if (imm_dir / "valid_hybrid_signals.json").exists() and (imm_dir / "test_hybrid_signals.json").exists():
        return imm_dir, "immutable"
    if retrain:
        run_cmd(
            [
                py,
                str(PROJECT_DIR / "scripts" / "run_multiscale_hybrid.py"),
                "--phase",
                phase,
                "--protocol-mode",
                "immutable",
                "--output-dir",
                str(imm_dir),
                "--bootstrap",
                "200",
            ]
        )
        return imm_dir, "immutable"
    fallback = PROJECT_DIR / "results" / "multiscale_hybrid" / f"phase_{phase}"
    print(
        f"[WARN] Immutable Stage 3A signals not found at {imm_dir}; "
        f"using full Stage 3A signals from {fallback} (pass --retrain-stage3a for strict immutable Stage 3A)."
    )
    return fallback, "full_fallback"


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    configs: List[Tuple[str, str, bool]] = [
        # (code, description, mask_targets)
        (
            "E1",
            "De-identified Dossier (No NCT ID, Drugs->[DRUG_k], No Title/Summary/Sponsor, Immutable Design)",
            False,
        ),
    ]
    if args.include_mask_targets:
        configs.append(
            (
                "E2",
                "Strict De-identified + Masked Targets (E1 + Target UniProt/Gene->[TARGET_k])",
                True,
            )
        )

    summary: Dict[str, Any] = {
        "experiment": "Experiment 8 — Strict Entity De-Identification Dossier Stress Test (Config E)",
        "model": args.model,
        "strict_cross_phase_val_filter": True,
        "dry_run": bool(args.dry_run),
        "phases": {},
    }

    md_lines: List[str] = [
        "# Experiment 8: Strict Entity De-Identification Stress Test (Config E)",
        "",
        f"Model: `{args.model}` | Clean validation filter (`106` cross-phase exposed validation IDs excluded).",
        "",
        "Masks **all** explicit trial/entity identifiers in `Clinical-Kev-4B` dossiers (`nctid` omitted, drug names replaced by `[DRUG_k]`, sponsor names scrubbed, trial title/summary/site-count/arm-count omitted, and matching tokens scrubbed from eligibility criteria and primary outcome text).",
        "",
    ]

    for ph in args.phases:
        hdir, stage3a_source = resolve_stage3a_dir(ph, args.exp2_dir, args.retrain_stage3a, py)
        ph_res: Dict[str, Any] = {"stage3a_source": stage3a_source, "configs": {}}

        exp2_a_probs = load_json(args.exp2_dir / "config_A" / f"phase_{ph}" / "test_stack_probs.json")
        exp2_d_probs = load_json(args.exp2_dir / "config_D" / f"phase_{ph}" / "test_stack_probs.json")

        md_lines.append(f"## Phase {ph} (`stage3a_source={stage3a_source}`)")
        md_lines.append("")
        md_lines.append(
            "| Config | Description | Zero-Shot LM ROC | Stage 3A ROC | Full Stack AUROC [95% CI] | AP | Brier | ECE | Δ vs Stage 3A (DeLong p) | Δ vs Config A (DeLong p) | Δ vs Config D (DeLong p) |"
        )
        md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        for code, desc, mask_targets in configs:
            cfg_dir = args.output_dir / f"config_{code}" / f"phase_{ph}"
            cmd = [
                py,
                str(PROJECT_DIR / "scripts" / "run_jev_decision_layer.py"),
                "--phase",
                ph,
                "--provider",
                args.provider,
                "--base-url",
                args.base_url,
                "--model",
                args.model,
                "--modes",
                "zeroshot",
                "hybrid",
                "--valid-signals",
                str(hdir / "valid_hybrid_signals.json"),
                "--test-signals",
                str(hdir / "test_hybrid_signals.json"),
                "--exclude-cross-phase-train",
                "--include-protocol",
                "--protocol-mode",
                "immutable",
                "--omit-nctid",
                "--deidentify",
                "--output-dir",
                str(cfg_dir),
                "--bootstrap",
                str(args.bootstrap),
            ]
            if mask_targets:
                cmd.append("--mask-targets")
            if args.limit > 0:
                cmd += ["--limit", str(args.limit)]
            if args.dry_run:
                cmd.append("--dry-run")

            run_cmd(cmd)

            rep = load_json(cfg_dir / "jev_comparison_report.json")
            sp = load_json(cfg_dir / "test_stack_probs.json")
            stk_rep = rep.get("Murshid804 + 5-Scale Kev Stack") or {}
            stk_ci = stk_rep.get("confidence_intervals") or {}

            entry: Dict[str, Any] = {
                "description": desc,
                "mask_targets": mask_targets,
                "zeroshot_metrics": (rep.get("Jev Zero-Shot") or {}).get("metrics") or {},
                "stage3a_metrics": (rep.get("Protein-HINT") or {}).get("metrics") or {},
                "stack_metrics": stk_rep.get("metrics") or {},
                "stack_ci_95": {
                    k: [round(float(v["lower_95"]), 4), round(float(v["upper_95"]), 4)]
                    for k, v in stk_ci.items()
                    if isinstance(v, dict) and "lower_95" in v
                },
                "stack_probs_file": str(cfg_dir / "test_stack_probs.json"),
            }

            # 1. Paired DeLong vs Stage 3A Hybrid (same run)
            vs_s3a_str = "n/a"
            if sp.get("labels") and sp.get("murshid_probs") and sp.get("stack_probs") and len(set(sp["labels"])) >= 2:
                dl_s3a = delong_roc_test(sp["labels"], sp["murshid_probs"], sp["stack_probs"])
                bs_s3a = paired_bootstrap_delta(
                    sp["labels"], sp["murshid_probs"], sp["stack_probs"], n_boot=args.bootstrap
                )
                entry["vs_stage3a_delong"] = dl_s3a
                entry["vs_stage3a_bootstrap"] = bs_s3a
                vs_s3a_str = f"{dl_s3a['delta_auc']:+.4f} (p={dl_s3a['p_value']:.3g}, `{dl_s3a['significance']}`)"

            # 2. Paired DeLong vs archived Exp 2 Config A
            vs_a_str = "n/a"
            aligned_a = align_probs_by_nctid(exp2_a_probs, sp) if exp2_a_probs else None
            if aligned_a is not None:
                lbls, p_a, p_e = aligned_a
                dl_a = delong_roc_test(lbls, p_a, p_e)
                entry["vs_config_A_delong"] = dl_a
                vs_a_str = f"{dl_a['delta_auc']:+.4f} (p={dl_a['p_value']:.3g}, `{dl_a['significance']}`)"

            # 3. Paired DeLong vs archived Exp 2 Config D
            vs_d_str = "n/a"
            aligned_d = align_probs_by_nctid(exp2_d_probs, sp) if exp2_d_probs else None
            if aligned_d is not None:
                lbls, p_d, p_e = aligned_d
                dl_d = delong_roc_test(lbls, p_d, p_e)
                entry["vs_config_D_delong"] = dl_d
                vs_d_str = f"{dl_d['delta_auc']:+.4f} (p={dl_d['p_value']:.3g}, `{dl_d['significance']}`)"

            ph_res["configs"][code] = entry

            zm = entry["zeroshot_metrics"]
            hm = entry["stage3a_metrics"]
            sm = entry["stack_metrics"]
            ci = entry["stack_ci_95"].get("roc_auc", [0.0, 0.0])
            md_lines.append(
                f"| **{code}** | {desc} | {zm.get('roc_auc', 0.0):.4f} | {hm.get('roc_auc', 0.0):.4f} | "
                f"**{sm.get('roc_auc', 0.0):.4f}** [{ci[0]:.4f}, {ci[1]:.4f}] | "
                f"{sm.get('pr_auc', 0.0):.4f} | {sm.get('brier_score', sm.get('brier', 0.0)):.4f} | {sm.get('ece', 0.0):.4f} | "
                f"{vs_s3a_str} | {vs_a_str} | {vs_d_str} |"
            )

        md_lines.append("")
        summary["phases"][ph] = ph_res

    out_json = args.output_dir / "exp8_deid_report.json"
    out_md = args.output_dir / "exp8_deid_report.md"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved Experiment 8 report to:\n  - {out_json}\n  - {out_md}")


if __name__ == "__main__":
    main()
