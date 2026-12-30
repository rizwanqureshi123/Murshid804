#!/usr/bin/env python3
"""Experiment 9 (Test 1) — Strictly Post-Cutoff (Post-Feb 2026) Tier-1 Clinical Trial Evaluation.

Provides a chronological proof against web-scale LLM pretraining leakage:
`Qwen/Qwen3.5-4B-Base` was released on 2026-02-24, so clinical trials whose primary
completion / outcome posting occurred strictly on or after `2026-03-01` cannot have
their outcomes memorized in the base LLM's pretraining weights.

Key design guarantees:
  1. Strict chronological cutoff (`--cutoff-date`, default `2026-03-01`):
     - Completed trials labeled via posted primary-efficacy p-value MUST have
       `resultsFirstPostDate >= cutoff` (and `primaryCompletionDate >= cutoff`, unless
       `--allow-results-post-only` is passed, which still guarantees results were first
       publicly posted strictly after Qwen3.5-4B's release and logs both cohorts).
     - Stopped trials (`TERMINATED`/`WITHDRAWN`/`SUSPENDED`) labeled via explicit
       efficacy/safety/accrual `whyStopped` MUST have `(primaryCompletionDate or completionDate) >= cutoff`
       AND `lastUpdatePostDate >= cutoff`.
  2. ZERO LLM self-labeling: uses strictly deterministic Tier-1 ClinicalTrials.gov v2
     registry outcomes (`resolve_trial_outcome_tier1`); Tier-2 Kev adjudication is disabled.
  3. ZERO overlap with TOP (`vendor/hint/data/phase_*_*.csv`).
  4. Evaluates frozen pre-2014 TOP models with NO retraining of Clinical-Kev-4B:
     - Frozen Stage 3A 5-Scale Tabular Ensemble (`--protocol-mode none`)
     - Frozen `Clinical-Kev-4B` (Zero-Shot & Clean-Val Stack, full and `--deidentify`)
     - Optional Base Zero-Shot `Kev-4B` (`--base-kev-url`)
     - Reports BOTH All Tier-1 Post-Cutoff AUROC AND Completed-Only (`p < 0.05` vs `p >= 0.05`) AUROC.

Usage (two steps or single `--step all`):
  python scripts/exp9_post_cutoff_2026_eval.py --step pull --phases II III
  python scripts/exp9_post_cutoff_2026_eval.py --step eval --phases II III --kev-base-url http://127.0.0.1:8010
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from download_extended_ctgov import (
    CTGOV_V2_STUDIES,
    PHASE_TO_CTGOV,
    bulk_resolve_drug_smiles_chembl,
    load_top_existing_nctids_and_dicts,
    parse_ctgov_study_to_row,
)
from murshid804.evaluation import evaluate_predictions_report
from murshid804.outcome_labeling import (
    extract_outcome_record_from_ctgov_study,
    resolve_trial_outcome_tier1,
)
from murshid804.protein_mapping import normalize_drug_names
from murshid804.stats_and_plots import delong_roc_test, paired_bootstrap_delta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 9: Post-Feb-2026 Strictly Tier-1 Prospective Leakage Audit."
    )
    parser.add_argument("--step", choices=["pull", "eval", "all"], default="all")
    parser.add_argument("--phases", nargs="+", choices=["I", "II", "III"], default=["II", "III"])
    parser.add_argument(
        "--cutoff-date",
        type=str,
        default="2026-03-01",
        help="Strict post-Qwen3.5-4B cutoff date (YYYY-MM-DD; Qwen3.5-4B released 2026-02-24).",
    )
    parser.add_argument("--end-date", type=str, default="2026-12-31", help="Upper date bound (YYYY-MM-DD).")
    parser.add_argument(
        "--allow-results-post-only",
        action="store_true",
        help="For p-value labeled completed trials, allow primaryCompletionDate < cutoff so long as resultsFirstPostDate >= cutoff.",
    )
    parser.add_argument("--max-per-query", type=int, default=1200, help="Max studies per CT.gov query per phase.")
    parser.add_argument(
        "--require-smiles",
        action="store_true",
        default=True,
        help="Require >=1 resolved small-molecule SMILES (matching TOP).",
    )
    parser.add_argument("--no-require-smiles", dest="require_smiles", action="store_false")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "vendor" / "hint" / "data")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--kev-base-url", type=str, default="http://127.0.0.1:8010")
    parser.add_argument("--kev-model", type=str, default="clinical-kev-4b")
    parser.add_argument(
        "--base-kev-url",
        type=str,
        default="",
        help="Optional base unadapted Kev-4B server URL (e.g. http://127.0.0.1:8009) for side-by-side zero-shot comparison.",
    )
    parser.add_argument("--base-kev-model", type=str, default="kev-latest")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "results" / "reviewer_experiments" / "exp9_post_cutoff_2026",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--timeout", type=float, default=25.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def normalize_ctgov_date(raw: str, upper_bound: bool = False) -> str:
    """Normalize YYYY or YYYY-MM or YYYY-MM-DD into sortable YYYY-MM-DD."""
    s = (raw or "").strip()
    if not s:
        return ""
    if len(s) == 4 and s.isdigit():
        return f"{s}-12-31" if upper_bound else f"{s}-01-01"
    if len(s) == 7 and s[4] == "-":
        return f"{s}-28" if upper_bound else f"{s}-01"
    return s[:10]


def extract_post_cutoff_dates(study_json: Dict[str, Any]) -> Dict[str, str]:
    """Extract all outcome-relevant dates from a raw ClinicalTrials.gov v2 study JSON."""
    proto = study_json.get("protocolSection") or {}
    sm = proto.get("statusModule") or {}
    return {
        "start_date": normalize_ctgov_date((sm.get("startDateStruct") or {}).get("date") or ""),
        "primary_completion_date": normalize_ctgov_date((sm.get("primaryCompletionDateStruct") or {}).get("date") or ""),
        "completion_date": normalize_ctgov_date((sm.get("completionDateStruct") or {}).get("date") or ""),
        "results_first_post_date": normalize_ctgov_date((sm.get("resultsFirstPostDateStruct") or {}).get("date") or ""),
        "last_update_post_date": normalize_ctgov_date((sm.get("lastUpdatePostDateStruct") or {}).get("date") or ""),
    }


def passes_strict_post_cutoff(
    dates: Dict[str, str],
    tier1_reason: str,
    cutoff_date: str = "2026-03-01",
    allow_results_post_only: bool = False,
) -> Tuple[bool, str]:
    """Verify that a Tier-1 labeled trial's clinical outcome occurred strictly on/after `cutoff_date`.

    Returns `(passed, audit_tag)`.
    """
    comp = dates.get("primary_completion_date") or dates.get("completion_date") or ""
    res_post = dates.get("results_first_post_date") or ""
    last_upd = dates.get("last_update_post_date") or ""

    if tier1_reason.startswith(("ctgov_primary_efficacy_pvalue", "ctgov_primary_pvalue")):
        if not res_post or res_post < cutoff_date:
            return False, "reject_results_posted_before_cutoff"
        if comp and comp >= cutoff_date:
            return True, "strict_comp_and_results_post_cutoff"
        if allow_results_post_only:
            return True, "results_first_posted_post_cutoff"
        return False, "reject_primary_completion_before_cutoff"

    if tier1_reason.startswith("why_stopped_"):
        if not comp or comp < cutoff_date:
            return False, "reject_stop_date_before_cutoff"
        if last_upd and last_upd < cutoff_date:
            return False, "reject_last_update_before_cutoff"
        return True, "strict_stopped_post_cutoff"

    return False, f"reject_unsupported_tier1_reason:{tier1_reason}"


def query_ctgov_advanced(
    adv_query: str,
    statuses: str,
    exclude_nctids: Set[str],
    max_trials: int,
    timeout: float = 25.0,
) -> List[Dict[str, Any]]:
    """Paginate ClinicalTrials.gov v2 studies endpoint with retries."""
    if requests is None:
        raise RuntimeError("The `requests` package is required for --step pull.")
    studies: List[Dict[str, Any]] = []
    page_token: Optional[str] = None
    page_num = 0
    seen_local: Set[str] = set()

    while len(studies) < max_trials:
        params: Dict[str, Any] = {
            "filter.overallStatus": statuses,
            "filter.advanced": adv_query,
            "pageSize": min(200, max_trials - len(studies) + 50),
            "format": "json",
        }
        if page_token:
            params["pageToken"] = page_token

        resp = None
        for attempt in range(3):
            try:
                resp = requests.get(CTGOV_V2_STUDIES, params=params, timeout=timeout)
                if resp.status_code == 200:
                    break
                time.sleep(1.0 * (2**attempt))
            except Exception:
                time.sleep(1.0 * (2**attempt))

        if resp is None or resp.status_code != 200:
            code = resp.status_code if resp is not None else "no-response"
            print(f"  Stopped pagination on page {page_num + 1} (HTTP {code}).")
            break

        payload = resp.json()
        batch = payload.get("studies") or []
        page_num += 1
        for st in batch:
            nid = (((st.get("protocolSection") or {}).get("identificationModule") or {}).get("nctId") or "").strip()
            if not nid or nid in exclude_nctids or nid in seen_local:
                continue
            seen_local.add(nid)
            studies.append(st)
            if len(studies) >= max_trials:
                break

        print(f"  Page {page_num}: collected {len(studies):,}/{max_trials:,} candidate studies", flush=True)
        page_token = payload.get("nextPageToken")
        if not page_token or not batch:
            break

    return studies


def pull_post_cutoff_phase(
    phase: str,
    cutoff_date: str,
    end_date: str,
    allow_results_post_only: bool,
    max_per_query: int,
    require_smiles: bool,
    data_dir: Path,
    out_dir: Path,
    timeout: float,
) -> Dict[str, Any]:
    """Pull, filter, and Tier-1 label strictly post-cutoff trials for one phase."""
    phase_dir = out_dir / f"phase_{phase}"
    phase_dir.mkdir(parents=True, exist_ok=True)

    existing_nctids, drug_to_smiles_seed, disease_to_icds = load_top_existing_nctids_and_dicts(data_dir)
    ct_phase = PHASE_TO_CTGOV[phase]

    # Query 1: Completed trials with results first posted strictly on/after cutoff
    q_results = (
        f"AREA[ResultsFirstPostDate]RANGE[{cutoff_date},{end_date}] "
        f"AND AREA[StudyType]INTERVENTIONAL "
        f"AND AREA[Phase]{ct_phase} "
        f"AND AREA[InterventionType]DRUG"
    )
    # Query 2: Completed or stopped trials with PrimaryCompletionDate strictly on/after cutoff
    q_comp = (
        f"AREA[PrimaryCompletionDate]RANGE[{cutoff_date},{end_date}] "
        f"AND AREA[StudyType]INTERVENTIONAL "
        f"AND AREA[Phase]{ct_phase} "
        f"AND AREA[InterventionType]DRUG"
    )

    print(f"\n=== Exp 9 Pull Phase {phase} (cutoff >= {cutoff_date}) ===")
    print("Query 1 (ResultsFirstPostDate post-cutoff):")
    s1 = query_ctgov_advanced(q_results, "COMPLETED,TERMINATED,WITHDRAWN,SUSPENDED", set(existing_nctids), max_per_query, timeout)
    print("Query 2 (PrimaryCompletionDate post-cutoff):")
    s2 = query_ctgov_advanced(q_comp, "COMPLETED,TERMINATED,WITHDRAWN,SUSPENDED", set(existing_nctids), max_per_query, timeout)

    by_nct: Dict[str, Dict[str, Any]] = {}
    for st in s1 + s2:
        nid = (((st.get("protocolSection") or {}).get("identificationModule") or {}).get("nctId") or "").strip()
        if nid and nid not in existing_nctids:
            by_nct[nid] = st

    studies = list(by_nct.values())
    print(f"Phase {phase}: {len(studies):,} unique non-TOP candidate studies retrieved.")

    # Resolve SMILES via TOP train-only dict + ChEMBL REST
    all_drug_names: List[str] = []
    for st in studies:
        proto = st.get("protocolSection") or {}
        for intr in (proto.get("armsInterventionsModule") or {}).get("interventions") or []:
            if (intr.get("type") or "").upper() in {"DRUG", "BIOLOGICAL"} and intr.get("name"):
                all_drug_names.extend(normalize_drug_names(str([intr["name"]])))

    smiles_cache_path = out_dir / "chembl_name_to_smiles_cache.json"
    drug_to_smiles = bulk_resolve_drug_smiles_chembl(
        all_drug_names,
        seed_map=drug_to_smiles_seed,
        cache_path=smiles_cache_path,
        timeout=timeout,
    )

    # Tier-1 deterministic labeling + strict chronological cutoff verification
    audit_counts: Counter = Counter()
    reason_counts: Counter = Counter()
    kept_rows: List[Dict[str, str]] = []

    for st in studies:
        row = parse_ctgov_study_to_row(st, phase, drug_to_smiles, disease_to_icds)
        if row is None:
            audit_counts["drop_no_drug_row"] += 1
            continue
        if require_smiles and row["smiless"] == "[]":
            audit_counts["drop_no_smiles"] += 1
            continue

        ct_rec = extract_outcome_record_from_ctgov_study(st)
        t1 = resolve_trial_outcome_tier1(row, progressed_map={}, ctgov_record=ct_rec)
        if t1.tier != "tier1_verified" or t1.label not in (0, 1):
            audit_counts[f"censored_{t1.censor_status}"] += 1
            continue

        dates = extract_post_cutoff_dates(st)
        ok, tag = passes_strict_post_cutoff(
            dates=dates,
            tier1_reason=t1.reason,
            cutoff_date=cutoff_date,
            allow_results_post_only=allow_results_post_only,
        )
        audit_counts[tag] += 1
        if not ok:
            continue

        row["label"] = str(t1.label)
        row["soft_label"] = "" if t1.soft_label is None else str(t1.soft_label)
        row["label_tier"] = t1.tier
        row["label_reason"] = t1.reason
        row["sample_weight"] = str(t1.sample_weight)
        row["censor_status"] = t1.censor_status
        row["start_year"] = (dates["start_date"] or "")[:4]
        row["primary_completion_date"] = dates["primary_completion_date"]
        row["results_first_post_date"] = dates["results_first_post_date"]
        row["last_update_post_date"] = dates["last_update_post_date"]
        row["cutoff_audit_tag"] = tag
        kept_rows.append(row)
        reason_counts[t1.reason.split(":")[0]] += 1

    out_csv = phase_dir / f"phase_{phase}_post_cutoff_tier1.csv"
    if kept_rows:
        with out_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(kept_rows[0].keys()))
            writer.writeheader()
            writer.writerows(kept_rows)

    pos = sum(int(r["label"]) for r in kept_rows)
    neg = len(kept_rows) - pos
    pull_summary = {
        "phase": phase,
        "cutoff_date": cutoff_date,
        "end_date": end_date,
        "allow_results_post_only": allow_results_post_only,
        "candidate_studies": len(studies),
        "kept_tier1_post_cutoff": len(kept_rows),
        "successes": pos,
        "failures": neg,
        "top_nct_overlap": 0,
        "reason_counts": dict(reason_counts),
        "audit_counts": dict(audit_counts),
        "output_csv": str(out_csv),
    }
    (phase_dir / "pull_summary.json").write_text(json.dumps(pull_summary, indent=2), encoding="utf-8")
    print(json.dumps(pull_summary, indent=2))
    return pull_summary


def _load_json(path: Path) -> Any:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def eval_post_cutoff_phase(
    phase: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Build incremental features and evaluate frozen Stage 3A + Clinical-Kev-4B on post-cutoff Tier-1 CSV."""
    from run_stage4_prospective_eval import (
        backfill_icdcodes,
        build_merged_protein_and_multiscale,
        build_merged_pubmedbert,
    )

    phase_dir = args.output_dir / f"phase_{phase}"
    in_csv = phase_dir / f"phase_{phase}_post_cutoff_tier1.csv"
    if not in_csv.exists():
        raise FileNotFoundError(f"Missing post-cutoff Tier-1 CSV: {in_csv} (run --step pull first).")

    enriched_csv = phase_dir / f"phase_{phase}_post_cutoff_enriched.csv"
    rows = backfill_icdcodes(in_csv, enriched_csv, args.data_dir)
    labels = [int(r["label"]) for r in rows]
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if len(rows) < 10 or n_pos == 0 or n_neg == 0:
        return {
            "phase": phase,
            "n_records": len(rows),
            "successes": n_pos,
            "failures": n_neg,
            "skipped": "Insufficient post-cutoff records or single class",
        }

    py = sys.executable
    if not args.dry_run:
        base_sent = args.data_dir / f"sentence2embedding_phase_{phase}_pubmedbert.pkl"
        merged_sent = build_merged_pubmedbert(
            rows, base_sent, phase_dir / f"sentence2embedding_phase_{phase}_merged.pkl", args.device
        )
        merged_prot, merged_meta, merged_ms = build_merged_protein_and_multiscale(
            rows, phase, args.data_dir, phase_dir, args.device
        )

        # 1. Frozen Stage 3A 5-Scale Tabular Ensemble (protocol-mode none, pre-2014 TOP train)
        hybrid_out = phase_dir / "stage3a_hybrid"
        if not (hybrid_out / "test_hybrid_signals.json").exists():
            subprocess.run(
                [
                    py,
                    str(PROJECT_DIR / "scripts" / "run_multiscale_hybrid.py"),
                    "--phase",
                    phase,
                    "--data-dir",
                    str(args.data_dir),
                    "--test-csv",
                    str(enriched_csv),
                    "--sentence-embeddings",
                    str(merged_sent),
                    "--protein-embeddings",
                    str(merged_prot),
                    "--protein-metadata",
                    str(merged_meta),
                    "--multiscale-features",
                    str(merged_ms),
                    "--protocol-mode",
                    "none",
                    "--output-dir",
                    str(hybrid_out),
                    "--bootstrap",
                    str(args.bootstrap),
                ],
                check=True,
            )
    else:
        merged_meta = PROJECT_DIR / "results" / "protein_cache" / f"phase_{phase}_protein_metadata.json"
        merged_ms = PROJECT_DIR / "results" / "multiscale_cache" / f"phase_{phase}_multiscale.json"
        hybrid_out = PROJECT_DIR / "results" / "multiscale_hybrid" / f"phase_{phase}"

    seed_cache = PROJECT_DIR / "results" / "clinical_kev_4b" / f"phase_{phase}" / "jev_responses_cache.jsonl"

    def run_kev_eval(tag: str, base_url: str, model: str, deidentify: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        out_k = phase_dir / f"kev_{tag}"
        cmd = [
            py,
            str(PROJECT_DIR / "scripts" / "run_jev_decision_layer.py"),
            "--phase",
            phase,
            "--data-dir",
            str(args.data_dir),
            "--test-csv",
            str(enriched_csv),
            "--protein-metadata",
            str(merged_meta),
            "--multiscale-features",
            str(merged_ms),
            "--valid-signals",
            str(hybrid_out / "valid_hybrid_signals.json"),
            "--test-signals",
            str(hybrid_out / "test_hybrid_signals.json"),
            "--exclude-cross-phase-train",
            "--protocol-mode",
            "none",
            "--provider",
            "local",
            "--base-url",
            base_url,
            "--model",
            model,
            "--output-dir",
            str(out_k),
            "--bootstrap",
            str(args.bootstrap),
        ]
        if deidentify:
            cmd += ["--omit-nctid", "--deidentify"]
        if seed_cache.exists() and not deidentify and model == args.kev_model:
            cmd += ["--seed-cache", str(seed_cache)]
        if args.dry_run:
            cmd.append("--dry-run")
        subprocess.run(cmd, check=True)
        return _load_json(out_k / "jev_comparison_report.json"), _load_json(out_k / "test_stack_probs.json")

    rep_std, sp_std = run_kev_eval("clinical_kev_standard", args.kev_base_url, args.kev_model, deidentify=False)
    rep_deid, sp_deid = run_kev_eval("clinical_kev_deidentified", args.kev_base_url, args.kev_model, deidentify=True)

    res: Dict[str, Any] = {
        "phase": phase,
        "n_records": len(rows),
        "successes": n_pos,
        "failures": n_neg,
        "standard": {
            "tabular": (rep_std.get("Protein-HINT") or {}).get("metrics") or {},
            "adapted_lm_zs": (rep_std.get("Jev Zero-Shot") or {}).get("metrics") or {},
            "stack": (rep_std.get("Murshid804 + 5-Scale Kev Stack") or {}).get("metrics") or {},
            "stack_ci_95": {
                k: [round(float(v["lower_95"]), 4), round(float(v["upper_95"]), 4)]
                for k, v in ((rep_std.get("Murshid804 + 5-Scale Kev Stack") or {}).get("confidence_intervals") or {}).items()
                if isinstance(v, dict) and "lower_95" in v
            },
        },
        "deidentified": {
            "adapted_lm_zs": (rep_deid.get("Jev Zero-Shot") or {}).get("metrics") or {},
            "stack": (rep_deid.get("Murshid804 + 5-Scale Kev Stack") or {}).get("metrics") or {},
            "stack_ci_95": {
                k: [round(float(v["lower_95"]), 4), round(float(v["upper_95"]), 4)]
                for k, v in ((rep_deid.get("Murshid804 + 5-Scale Kev Stack") or {}).get("confidence_intervals") or {}).items()
                if isinstance(v, dict) and "lower_95" in v
            },
        },
    }

    if sp_std.get("labels") and sp_std.get("murshid_probs") and sp_std.get("stack_probs"):
        res["delong_stack_vs_tabular"] = delong_roc_test(
            sp_std["labels"], sp_std["murshid_probs"], sp_std["stack_probs"]
        )
        res["bootstrap_stack_vs_tabular"] = paired_bootstrap_delta(
            sp_std["labels"], sp_std["murshid_probs"], sp_std["stack_probs"], n_boot=args.bootstrap
        )
    if sp_deid.get("labels") and sp_deid.get("murshid_probs") and sp_deid.get("stack_probs"):
        res["delong_deid_stack_vs_tabular"] = delong_roc_test(
            sp_deid["labels"], sp_deid["murshid_probs"], sp_deid["stack_probs"]
        )

    # Completed-trials-only (`p < 0.05` vs `p >= 0.05`) subgroup check (removes status confound!)
    comp_ids = {
        r["nctid"]
        for r in rows
        if (r.get("label_reason") or "").startswith(("ctgov_primary_efficacy_pvalue", "ctgov_primary_pvalue"))
    }
    if sp_std.get("nctids") and comp_ids:
        idx = [i for i, nid in enumerate(sp_std["nctids"]) if nid in comp_ids]
        c_lbls = [int(sp_std["labels"][i]) for i in idx]
        if len(c_lbls) >= 8 and len(set(c_lbls)) >= 2:
            c_tab = [float(sp_std["murshid_probs"][i]) for i in idx]
            c_stk = [float(sp_std["stack_probs"][i]) for i in idx]
            c_deid = [float(sp_deid["stack_probs"][i]) for i in idx] if sp_deid.get("stack_probs") else []
            res["completed_pvalue_only"] = {
                "n": len(c_lbls),
                "successes": sum(c_lbls),
                "failures": len(c_lbls) - sum(c_lbls),
                "tabular": evaluate_predictions_report(phase, c_lbls, c_tab, bootstrap=min(args.bootstrap, 500))["metrics"],
                "stack": evaluate_predictions_report(phase, c_lbls, c_stk, bootstrap=min(args.bootstrap, 500))["metrics"],
                "delong_stack_vs_tabular": delong_roc_test(c_lbls, c_tab, c_stk),
            }
            if c_deid:
                res["completed_pvalue_only"]["deid_stack"] = evaluate_predictions_report(
                    phase, c_lbls, c_deid, bootstrap=min(args.bootstrap, 500)
                )["metrics"]

    if args.base_kev_url:
        rep_base, _ = run_kev_eval("base_kev_zeroshot", args.base_kev_url, args.base_kev_model, deidentify=False)
        res["base_kev_zeroshot"] = (rep_base.get("Jev Zero-Shot") or {}).get("metrics") or {}

    return res


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "experiment": "Experiment 9 — Strictly Post-Cutoff (Post-Feb 2026) Tier-1 Clinical Trial Audit",
        "qwen35_release_date": "2026-02-24",
        "cutoff_date": args.cutoff_date,
        "end_date": args.end_date,
        "allow_results_post_only": bool(args.allow_results_post_only),
        "tier2_llm_labeling": False,
        "pull": {},
        "eval": {},
    }

    if args.step in ("pull", "all"):
        for ph in args.phases:
            report["pull"][ph] = pull_post_cutoff_phase(
                phase=ph,
                cutoff_date=args.cutoff_date,
                end_date=args.end_date,
                allow_results_post_only=args.allow_results_post_only,
                max_per_query=args.max_per_query,
                require_smiles=args.require_smiles,
                data_dir=args.data_dir,
                out_dir=args.output_dir,
                timeout=args.timeout,
            )

    if args.step in ("eval", "all"):
        for ph in args.phases:
            report["eval"][ph] = eval_post_cutoff_phase(ph, args)

    md_lines: List[str] = [
        "# Experiment 9: Strictly Post-Cutoff (Post-Feb 2026) Tier-1 Prospective Audit",
        "",
        f"- **Base LLM release date:** `2026-02-24` (`Qwen/Qwen3.5-4B-Base`)",
        f"- **Strict outcome cutoff:** `>= {args.cutoff_date}` (through `{args.end_date}`)",
        f"- **Labeling policy:** **Tier-1 objective ClinicalTrials.gov v2 registry outcomes ONLY** (zero `Kev-4B` Tier-2 self-labeling, `0%` TOP overlap).",
        "",
    ]

    if report["eval"]:
        md_lines.append("## All Tier-1 Post-Cutoff Trials")
        md_lines.append("")
        md_lines.append(
            "| Phase | N (+ / -) | Frozen Tabular ROC | Adapted LM (ZS) ROC | Murshid804 Stack ROC [95% CI] | De-ID Stack ROC | Stack vs Tab (DeLong p) | Completed p-val Only (N; Tab -> Stack) |"
        )
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for ph, ev in report["eval"].items():
            if ev.get("skipped"):
                md_lines.append(f"| Phase {ph} | {ev['n_records']} ({ev['successes']}/{ev['failures']}) | — | — | {ev['skipped']} | — | — | — |")
                continue
            std = ev["standard"]
            deid = ev["deidentified"]
            ci = std["stack_ci_95"].get("roc_auc", [0.0, 0.0])
            dl = ev.get("delong_stack_vs_tabular") or {}
            dl_str = f"{dl.get('delta_auc', 0.0):+.4f} (p={dl.get('p_value', 1.0):.3g}, `{dl.get('significance', 'ns')}`)" if dl else "n/a"
            cp = ev.get("completed_pvalue_only")
            cp_str = (
                f"N={cp['n']} ({cp['successes']}+/{cp['failures']}-): {cp['tabular']['roc_auc']:.4f} -> **{cp['stack']['roc_auc']:.4f}**"
                if cp
                else "n/a"
            )
            md_lines.append(
                f"| **Phase {ph}** | {ev['n_records']} ({ev['successes']}/{ev['failures']}) | "
                f"{std['tabular'].get('roc_auc', 0.0):.4f} | {std['adapted_lm_zs'].get('roc_auc', 0.0):.4f} | "
                f"**{std['stack'].get('roc_auc', 0.0):.4f}** [{ci[0]:.4f}, {ci[1]:.4f}] | "
                f"{deid['stack'].get('roc_auc', 0.0):.4f} | {dl_str} | {cp_str} |"
            )
        md_lines.append("")

    out_json = args.output_dir / "exp9_post_cutoff_report.json"
    out_md = args.output_dir / "exp9_post_cutoff_report.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved Experiment 9 report to:\n  - {out_json}\n  - {out_md}")


if __name__ == "__main__":
    main()
