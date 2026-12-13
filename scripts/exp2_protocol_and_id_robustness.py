#!/usr/bin/env python3
"""Experiment 2 (Priority 9/10) — Robustness to Clinical Protocol Information & Explicit NCT Identifiers.

Evaluates the complete Murshid804 + LoRA Clinical-Kev-4B pipeline across Phases I, II, III
under four exact input configurations (always using Experiment 1's clean validation set
with all 106 cross-phase exposed validation IDs excluded):

  Config A : Original Murshid804 (full protocol + explicit NCT ID in Kev state)
  Config B : Exclude potentially time-dependent protocol fields (sites, countries, DMC,
             arm count, secondary outcome count, brief summary)
  Config C : Exclude explicit clinical trial identifiers (`nctid` omitted from Kev state)
  Config D : Exclude BOTH potentially time-dependent protocol fields AND explicit NCT IDs

Supports:
  - Fast inference-only sensitivity (reuses existing Stage 3A hybrid signals for A/C and
    immutable-retrained Stage 3A hybrid signals for B/D if `--retrain-stage3a` is passed;
    or inference-only sensitivity on Clinical-Kev-4B alone when `--inference-only` is set).
  - Also evaluates `Config B_none` (dropping ALL CT.gov v2 protocol fields) when `--include-no-protocol` is passed.

Outputs under `results/reviewer_experiments/exp2_protocol_id_robustness/`:
  - `exp2_robustness_report.json`
  - `exp2_robustness_report.md`
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from murshid804.stats_and_plots import delong_roc_test, paired_bootstrap_delta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 2: Protocol & NCT-ID Robustness Suite (Configs A-D).")
    parser.add_argument("--phases", nargs="+", choices=["I", "II", "III"], default=["I", "II", "III"])
    parser.add_argument("--provider", choices=["local", "typesafe", "openrouter"], default="local")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8010")
    parser.add_argument("--model", type=str, default="clinical-kev-4b")
    parser.add_argument(
        "--retrain-stage3a",
        action="store_true",
        help="Consistently retrain Stage 3A LOO Hybrid with --protocol-mode immutable for Configs B & D (~2-3 min total).",
    )
    parser.add_argument(
        "--include-no-protocol",
        action="store_true",
        help="Also run Config B0 (zero CT.gov v2 protocol fields) for full lower-bound sensitivity.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "results" / "reviewer_experiments" / "exp2_protocol_id_robustness",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run_cmd(cmd: List[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def load_json(path: Path) -> Any:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    configs: List[Tuple[str, str, str, bool]] = [
        # (code, label, protocol_mode, omit_nctid)
        ("A", "Original Murshid804 (Full Protocol + NCT ID)", "full", False),
        ("B", "Exclude Time-Dependent Protocol Fields", "immutable", False),
        ("C", "Exclude Explicit Trial IDs (No NCT ID)", "full", True),
        ("D", "Exclude Both (Immutable Protocol + No NCT ID)", "immutable", True),
    ]
    if args.include_no_protocol:
        configs.append(("B0", "Exclude All CT.gov Protocol Fields (No Protocol)", "none", True))

    # Optional consistent retraining of Stage 3A LOO Hybrid for restricted protocol modes
    hyb_dirs: Dict[Tuple[str, str], Path] = {}
    for ph in args.phases:
        hyb_dirs[(ph, "full")] = PROJECT_DIR / "results" / "multiscale_hybrid" / f"phase_{ph}"
        for pmode in ("immutable", "none"):
            if pmode == "none" and not args.include_no_protocol:
                continue
            if args.retrain_stage3a:
                target_dir = args.output_dir / f"stage3a_{pmode}" / f"phase_{ph}"
                if not (target_dir / "test_hybrid_signals.json").exists():
                    run_cmd(
                        [
                            py,
                            str(PROJECT_DIR / "scripts" / "run_multiscale_hybrid.py"),
                            "--phase",
                            ph,
                            "--protocol-mode",
                            pmode,
                            "--output-dir",
                            str(target_dir),
                            "--bootstrap",
                            "200",
                        ]
                    )
                hyb_dirs[(ph, pmode)] = target_dir
            else:
                # Inference-only sensitivity: keep original Stage 3A signals, ablate Kev prompt inputs
                hyb_dirs[(ph, pmode)] = hyb_dirs[(ph, "full")]

    summary: Dict[str, Any] = {
        "experiment": "Experiment 2 — Protocol & Clinical Trial Identifier Robustness (Configs A-D)",
        "retrained_stage3a": bool(args.retrain_stage3a),
        "strict_cross_phase_val_filter": True,
        "phases": {},
    }

    md_lines: List[str] = [
        "# Experiment 2: Robustness to Clinical Protocol Information & Explicit Trial Identifiers",
        "",
        f"Evaluated across Phases {', '.join(args.phases)} with Experiment 1's strict cross-phase validation filter (`106` exposed validation IDs excluded) | `retrain_stage3a={args.retrain_stage3a}`.",
        "",
    ]

    for ph in args.phases:
        ph_res: Dict[str, Any] = {}
        seed_cache = PROJECT_DIR / "results" / "clinical_kev_4b" / f"phase_{ph}" / "jev_responses_cache.jsonl"

        for code, label, pmode, omit_id in configs:
            cfg_dir = args.output_dir / f"config_{code}" / f"phase_{ph}"
            hdir = hyb_dirs[(ph, pmode)]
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
                "--protocol-mode",
                pmode,
                "--output-dir",
                str(cfg_dir),
                "--bootstrap",
                str(args.bootstrap),
            ]
            if pmode != "none":
                cmd.append("--include-protocol")
            if omit_id:
                cmd.append("--omit-nctid")
            if seed_cache.exists():
                cmd += ["--seed-cache", str(seed_cache)]
            if args.dry_run:
                cmd.append("--dry-run")

            run_cmd(cmd)
            rep = load_json(cfg_dir / "jev_comparison_report.json")
            sp = load_json(cfg_dir / "test_stack_probs.json")
            stk_rep = rep.get("Murshid804 + 5-Scale Kev Stack") or {}
            stk_ci = stk_rep.get("confidence_intervals") or {}
            ph_res[code] = {
                "label": label,
                "protocol_mode": pmode,
                "omit_nctid": omit_id,
                "zeroshot_metrics": (rep.get("Jev Zero-Shot") or {}).get("metrics") or {},
                "hybrid_stage3a_metrics": (rep.get("Protein-HINT") or {}).get("metrics") or {},
                "stack_metrics": stk_rep.get("metrics") or {},
                "stack_ci_95": {
                    k: [round(float(v["lower_95"]), 4), round(float(v["upper_95"]), 4)]
                    for k, v in stk_ci.items()
                    if isinstance(v, dict) and "lower_95" in v
                },
                "stack_probs_file": str(cfg_dir / "test_stack_probs.json"),
            }
            if code != "A" and "A" in ph_res:
                sp_a = load_json(Path(ph_res["A"]["stack_probs_file"]))
                if sp_a.get("stack_probs") and sp.get("stack_probs"):
                    dl = delong_roc_test(sp["labels"], sp_a["stack_probs"], sp["stack_probs"])
                    bs = paired_bootstrap_delta(sp["labels"], sp_a["stack_probs"], sp["stack_probs"], n_boot=args.bootstrap)
                    ph_res[code]["vs_config_A"] = {"delong": dl, "bootstrap": bs}

        summary["phases"][f"phase_{ph}"] = ph_res

        md_lines += [
            f"## Phase {ph}",
            "",
            "| Config | Description | Zero-Shot Kev ROC | Stage 3A ROC | Full Stack AUROC [95% CI] | Full Stack AP | Brier | ECE | Delta ROC vs A (DeLong p) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for code, _, _, _ in configs:
            v = ph_res[code]
            sm = v["stack_metrics"]
            ci = v["stack_ci_95"].get("roc_auc", [0.0, 0.0])
            zs_r = v["zeroshot_metrics"].get("roc_auc", 0.0)
            h_r = v["hybrid_stage3a_metrics"].get("roc_auc", 0.0)
            if code == "A":
                d_str = "Ref (A)"
            elif "vs_config_A" in v:
                dl = v["vs_config_A"]["delong"]
                d_str = f"{dl['delta_auc']:+.4f} (p={dl['p_value']:.3g}, `{dl['significance']}`)"
            else:
                d_str = "—"
            md_lines.append(
                f"| **{code}** | {v['label']} | {zs_r:.4f} | {h_r:.4f} | "
                f"**{sm.get('roc_auc', 0):.4f}** [{ci[0]:.4f}, {ci[1]:.4f}] | "
                f"{sm.get('pr_auc', 0):.4f} | {sm.get('brier_score', 0):.4f} | {sm.get('ece', 0):.4f} | {d_str} |"
            )
        md_lines.append("")

    (args.output_dir / "exp2_robustness_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_text = "\n".join(md_lines) + "\n"
    (args.output_dir / "exp2_robustness_report.md").write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
