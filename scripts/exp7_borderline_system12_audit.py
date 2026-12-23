#!/usr/bin/env python3
"""Experiment 7 (Hour 5-6) — Confidence-Gated System 1/2 Borderline Band Audit.

Counts held-out TOP test trials falling in the borderline band |2*p_hat - 1| < tau
for tau in {0.2, 0.3, 0.4} under the primary clean-validation stack (0.6852 / 0.7476 / 0.8234),
and decomposes pairwise corrections vs. reversals (Stage 3A Hybrid -> Primary Clean Stack)
inside vs. outside the borderline band. Zero external dependencies (pure Python).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

PROJECT_DIR = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp 7: Borderline System 1/2 Routing Efficiency Audit.")
    parser.add_argument(
        "--exp1-dir",
        type=Path,
        default=PROJECT_DIR / "results" / "reviewer_experiments" / "exp1_corrected_calibration_stacking",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "results" / "reviewer_experiments" / "exp7_borderline_system12_audit",
    )
    parser.add_argument("--taus", type=float, nargs="+", default=[0.2, 0.3, 0.4])
    return parser.parse_args()


def pair_stats(
    sub_ids: Sequence[str],
    labels: Dict[str, int],
    hyb_map: Dict[str, float],
    st_map: Dict[str, float],
) -> Tuple[int, int, int, float]:
    p_ids = [i for i in sub_ids if labels[i] == 1]
    n_ids = [i for i in sub_ids if labels[i] == 0]
    tot = len(p_ids) * len(n_ids)
    if tot == 0:
        return 0, 0, 0, 0.0
    corr = rev = 0
    wins = 0.0
    for pi in p_ids:
        hp, sp = hyb_map[pi], st_map[pi]
        for ni in n_ids:
            hn, sn = hyb_map[ni], st_map[ni]
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
            rh = 1 if hp > hn else (-1 if hp < hn else 0)
            rs = 1 if sp > sn else (-1 if sp < sn else 0)
            if rh == -1 and rs == 1:
                corr += 1
            elif rh == 1 and rs == -1:
                rev += 1
    return tot, corr, rev, wins / tot


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "experiment": "Exp 7 — Confidence-Gated System 1/2 Borderline Band Audit",
        "taus": args.taus,
        "phases": {},
    }
    md_lines = [
        "# Experiment 7: Confidence-Gated System 1 → System 2 Borderline Audit",
        "",
        "Primary clean-validation stack (`0.6852 / 0.7476 / 0.8234`) evaluated across held-out TOP test cohorts (`N = 3,427`).",
        "",
        "| Phase (N) | $\\tau$ | Borderline (`|2p̂−1| < τ`) | Border Acc vs. Conf Acc | Within-Border AUROC | Within-Border Corr / Rev | Share of ALL Reversals Involving ≥1 Border Trial |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    pooled_border_counts = {t: 0 for t in args.taus}
    pooled_total = 0

    for ph in ("I", "II", "III"):
        st = json.loads((args.exp1_dir / f"phase_{ph}_corrected_stack_probs.json").read_text(encoding="utf-8"))
        nctids = st["nctids"]
        labels = {nid: int(y) for nid, y in zip(nctids, st["labels"])}
        hyb_map = {nid: float(p) for nid, p in zip(nctids, st["murshid_hybrid_probs"])}
        st_map = {nid: float(p) for nid, p in zip(nctids, st["corrected_stack_probs"])}

        N = len(nctids)
        pooled_total += N
        pos = [nid for nid in nctids if labels[nid] == 1]
        neg = [nid for nid in nctids if labels[nid] == 0]
        tot_all, corr_all, rev_all, auc_all = pair_stats(nctids, labels, hyb_map, st_map)

        ph_entry: Dict[str, Any] = {
            "n_test": N,
            "total_pairs": tot_all,
            "auroc": round(auc_all, 4),
            "all_corrected": corr_all,
            "all_reversed": rev_all,
            "thresholds": {},
        }

        for tau in args.taus:
            border = [nid for nid in nctids if abs(2.0 * st_map[nid] - 1.0) < tau]
            conf = [nid for nid in nctids if abs(2.0 * st_map[nid] - 1.0) >= tau]
            pooled_border_counts[tau] += len(border)
            tot_b, corr_b, rev_b, auc_b = pair_stats(border, labels, hyb_map, st_map)

            bset = set(border)
            inv_corr = inv_rev = 0
            for pi in pos:
                hp, sp = hyb_map[pi], st_map[pi]
                pi_b = pi in bset
                for ni in neg:
                    if not pi_b and ni not in bset:
                        continue
                    hn, sn = hyb_map[ni], st_map[ni]
                    rh = 1 if hp > hn else (-1 if hp < hn else 0)
                    rs = 1 if sp > sn else (-1 if sp < sn else 0)
                    if rh == -1 and rs == 1:
                        inv_corr += 1
                    elif rh == 1 and rs == -1:
                        inv_rev += 1

            acc_b = sum(1 for i in border if (st_map[i] >= 0.5) == (labels[i] == 1)) / max(1, len(border))
            acc_c = sum(1 for i in conf if (st_map[i] >= 0.5) == (labels[i] == 1)) / max(1, len(conf))

            ph_entry["thresholds"][f"{tau:.1f}"] = {
                "n_borderline": len(border),
                "pct_borderline": round(100.0 * len(border) / N, 2),
                "border_acc": round(acc_b, 4),
                "confident_acc": round(acc_c, 4),
                "within_border_pairs": tot_b,
                "within_border_auroc": round(auc_b, 4),
                "within_border_corrected": corr_b,
                "within_border_reversed": rev_b,
                "within_border_corr_pct": round(100.0 * corr_b / max(1, tot_b), 2),
                "within_border_rev_pct": round(100.0 * rev_b / max(1, tot_b), 2),
                "share_all_reversals_involving_border_pct": round(100.0 * inv_rev / max(1, rev_all), 2),
                "share_all_corrections_involving_border_pct": round(100.0 * inv_corr / max(1, corr_all), 2),
            }

            md_lines.append(
                f"| Phase {ph} ({N:,}) | `{tau:.1f}` | `{len(border):,}` ({100.0 * len(border) / N:.1f}%) | "
                f"`{100.0 * acc_b:.1f}%` vs. `{100.0 * acc_c:.1f}%` | `{auc_b:.4f}` | "
                f"`{100.0 * corr_b / max(1, tot_b):.1f}%` / `{100.0 * rev_b / max(1, tot_b):.1f}%` | "
                f"**`{100.0 * inv_rev / max(1, rev_all):.1f}%`** ({inv_rev:,}/{rev_all:,}) |"
            )

        report["phases"][ph] = ph_entry

    report["pooled_borderline"] = {
        f"{t:.1f}": {"n": pooled_border_counts[t], "pct": round(100.0 * pooled_border_counts[t] / pooled_total, 2)}
        for t in args.taus
    }
    md_lines.extend([
        "",
        "## Pooled System 2 Routing Volume (All 3,427 Held-Out TOP Test Records)",
        *[
            f"- `$\\tau = {t:.1f}$`: `{pooled_border_counts[t]:,} / {pooled_total:,}` (**`{100.0 * pooled_border_counts[t] / pooled_total:.1f}%`**)"
            for t in args.taus
        ],
    ])

    (args.output_dir / "exp7_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output_dir / "exp7_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
