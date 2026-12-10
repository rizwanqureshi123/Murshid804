#!/usr/bin/env python3
"""Automatically label extended-timeline clinical trial CSVs without manual IQVIA labels.

Pipeline:
  1. Fetches missing ClinicalTrials.gov v2 outcome data (overallStatus, whyStopped,
     startDate, primary outcome p-values, result PMIDs) with local JSON caching.
  2. Runs cross-trial phase progression detection (Phase I->II, II->III, III->IV).
  3. Resolves Tier 1 verified labels (1/0) and flags ongoing/administrative trials as
     explicitly censored (preventing false negative labels and early-failure bias).
  4. Optionally invokes local open-source Kev (or TypeSafe Jev) on linked PubMed abstracts
     and ambiguous `whyStopped` notes to assign Tier 2 confidence-weighted weak labels.
  5. Writes:
       - <output-dir>/labeled_trials_full.csv (all rows + tier, reason, sample_weight, censor_status)
       - <output-dir>/tier1_verified_trials.csv (clean gold evaluation / training CSV)
       - <output-dir>/labeling_summary.json (tier counts, prevalence, censoring audit)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from murshid804.jev_classifier import DEFAULT_LOCAL_KEV_URL, _extract_choice, _extract_noul_prob
from murshid804.outcome_labeling import (
    CTGovEnricher,
    TrialOutcomeLabel,
    compute_labeler_validation_metrics,
    detect_phase_progressions,
    format_labeler_validation_markdown,
    resolve_trial_outcome_tier1,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-label extended-timeline ClinicalTrials.gov data.")
    parser.add_argument("--input-csv", type=Path, required=True, help="Extended-timeline CSV containing `nctid`.")
    parser.add_argument(
        "--reference-csvs",
        type=Path,
        nargs="*",
        default=[],
        help="Optional historical CSVs (e.g. phase_II/III) used to detect phase progressions.",
    )
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_DIR / "results" / "extended_labeling_cache")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "results" / "extended_labeled")
    parser.add_argument("--fetch-ctgov", action="store_true", help="Query ClinicalTrials.gov v2 API for missing fields.")
    parser.add_argument(
        "--search-pubmed-nct",
        action="store_true",
        help="Search PubMed ESearch by NCT ID for unresolved trials without CT.gov PMIDs.",
    )
    parser.add_argument("--fetch-pubmed", action="store_true", help="Fetch linked PubMed abstracts for Tier-2 adjudication.")
    parser.add_argument(
        "--adjudicate-with-kev",
        action="store_true",
        help="Use local open-source Kev (or TypeSafe Jev) to adjudicate Tier-2 ambiguous/PubMed trials.",
    )
    parser.add_argument("--provider", choices=["local", "typesafe", "openrouter"], default="local")
    parser.add_argument("--base-url", type=str, default=DEFAULT_LOCAL_KEV_URL)
    parser.add_argument("--model", type=str, default="kev-latest")
    parser.add_argument("--min-kev-confidence", type=float, default=0.80)
    parser.add_argument(
        "--maturity-cutoff-year",
        type=int,
        default=None,
        help="Optional start-year cutoff (e.g. 2023) to prevent early-termination bias in recent cohorts.",
    )
    parser.add_argument(
        "--validate-gold-column",
        type=str,
        default="",
        help="Optional ground-truth label column (e.g. `label`) for 100% blind validation on held-out trials.",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def load_tier2_cache(cache_path: Path) -> Dict[str, Dict[str, Any]]:
    cache: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("nctid"):
                    cache[rec["nctid"]] = rec
    return cache


def append_tier2_cache(cache_path: Path, rec: Dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(rec) + "\n")


def adjudicate_tier2_with_kev(
    client: Any,
    model: str,
    row: Dict[str, str],
    ct_rec: Dict[str, Any],
    abstracts: List[str],
    min_conf: float,
    cache: Optional[Dict[str, Dict[str, Any]]] = None,
    cache_path: Optional[Path] = None,
) -> Optional[TrialOutcomeLabel]:
    nctid = row.get("nctid", "")
    if cache is not None and nctid in cache:
        cached = cache[nctid]
        p_yes = float(cached["p_yes"])
        choice = str(cached["choice"])
        conf = float(cached["conf"])
    else:
        from typesafe_sdk import Choice, Noul

        state = {
            "nctid": nctid,
            "phase": row.get("phase", ""),
            "status": ct_rec.get("overall_status") or row.get("status", ""),
            "why_stopped": ct_rec.get("why_stopped") or row.get("why_stop", ""),
            "primary_pvalues": ct_rec.get("primary_pvalues") or [],
            "diseases": row.get("diseases", ""),
            "drugs": row.get("drugs", ""),
            "linked_pubmed_abstracts": abstracts[:2],
        }
        questions = {
            "succeeded": Noul(
                instructions="Did this clinical trial meet its primary endpoint / succeed based on the status, why_stopped, and linked PubMed abstracts?"
            ),
            "outcome_type": Choice(
                instructions="Classify the true trial outcome from the evidence in state.",
                criteria={
                    "MET_PRIMARY_ENDPOINT": "Clear positive efficacy/safety readout meeting primary endpoints.",
                    "FAILED_BIOLOGICAL_OR_RECRUITMENT": "Failed primary endpoint, toxicity/safety stop, futility, or accrual failure.",
                    "ADMINISTRATIVE_CENSORED": "Stopped for COVID-19, funding, sponsor strategic pivot, or non-biological reasons.",
                    "INCONCLUSIVE": "Insufficient outcome information in state to determine pass or fail.",
                },
            ),
        }
        try:
            resp = client.system_one(state=state, questions=questions, model=model)
            p_yes = _extract_noul_prob(resp.nouls["succeeded"])
            choice, conf, _ = _extract_choice(resp.choices["outcome_type"], default_label="INCONCLUSIVE")
        except Exception:
            return None
        rec = {"nctid": nctid, "p_yes": p_yes, "choice": choice, "conf": conf}
        if cache is not None:
            cache[nctid] = rec
        if cache_path is not None:
            append_tier2_cache(cache_path, rec)

    if choice == "MET_PRIMARY_ENDPOINT" and conf >= min_conf:
        return TrialOutcomeLabel(
            nctid=nctid,
            label=1,
            soft_label=round(p_yes, 4),
            tier="tier2_kev_adjudicated",
            reason=f"kev_adjudicated_pass:conf={conf:.2f}",
            sample_weight=round(conf, 4),
            censor_status="observed_weak",
        )
    if choice == "FAILED_BIOLOGICAL_OR_RECRUITMENT" and conf >= min_conf:
        return TrialOutcomeLabel(
            nctid=nctid,
            label=0,
            soft_label=round(p_yes, 4),
            tier="tier2_kev_adjudicated",
            reason=f"kev_adjudicated_fail:conf={conf:.2f}",
            sample_weight=round(conf, 4),
            censor_status="observed_weak",
        )
    if choice == "ADMINISTRATIVE_CENSORED" and conf >= min_conf:
        return TrialOutcomeLabel(
            nctid=nctid,
            label=None,
            soft_label=None,
            tier="tier3_censored",
            reason=f"kev_admin_censored:conf={conf:.2f}",
            sample_weight=0.0,
            censor_status="admin_censored",
        )
    return None


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with args.input_csv.open("r", encoding="utf-8") as stream:
        raw_rows = list(csv.DictReader(stream))
    if args.limit > 0:
        raw_rows = raw_rows[: args.limit]

    # If validating against ground truth, strip gold column before any rule or Kev sees it!
    gold_col = args.validate_gold_column.strip()
    gold_by_nctid: Dict[str, str] = {}
    rows: List[Dict[str, str]] = []
    for r in raw_rows:
        blind_r = dict(r)
        if gold_col:
            gold_by_nctid[r.get("nctid", "")] = str(blind_r.pop(gold_col, "")).strip()
        rows.append(blind_r)

    ref_rows: List[Dict[str, str]] = list(rows)
    for ref_path in args.reference_csvs:
        if ref_path.exists():
            with ref_path.open("r", encoding="utf-8") as stream:
                for ref_r in csv.DictReader(stream):
                    if gold_col:
                        ref_r.pop(gold_col, None)
                    ref_rows.append(ref_r)

    enricher = CTGovEnricher(cache_dir=args.cache_dir, max_workers=args.workers)
    if args.fetch_ctgov:
        print(f"Fetching ClinicalTrials.gov v2 outcome records for {len(rows):,} trials...")
        enricher.fetch_studies([r["nctid"] for r in rows if r.get("nctid")], offline=False)

    # Merge start_date/status from CTGov cache into rows for phase-progression detection
    for r in ref_rows:
        ct = enricher.study_cache.get(r.get("nctid", ""), {})
        if ct.get("start_date") and not r.get("start_date"):
            r["start_date"] = ct["start_date"]

    progressed_map = detect_phase_progressions(ref_rows)
    print(f"Detected cross-trial phase progressions: {len(progressed_map):,}")

    # Optionally search PubMed by NCT ID for unresolved trials without CT.gov PMIDs
    if args.search_pubmed_nct:
        need_search = []
        for r in rows:
            nid = r.get("nctid", "")
            ct_rec = enricher.study_cache.get(nid, {})
            if ct_rec.get("result_pmids"):
                continue
            pre_out = resolve_trial_outcome_tier1(
                row=r,
                progressed_map=progressed_map,
                ctgov_record=ct_rec,
                maturity_cutoff_year=args.maturity_cutoff_year,
            )
            if pre_out.label is None and pre_out.censor_status in {"unreported_completed", "ambiguous_termination"}:
                need_search.append(nid)
        print(f"Searching PubMed by NCT ID for {len(need_search):,} unresolved trials...")
        enricher.search_pubmed_by_nctids(need_search, offline=False)

    # Optionally fetch linked PubMed abstracts for unresolved trials
    if args.fetch_pubmed:
        pmids = [
            pmid
            for r in rows
            for pmid in enricher.get_all_pmids(r.get("nctid", ""))
        ]
        print(f"Fetching {len(set(pmids)):,} linked PubMed abstracts...")
        enricher.fetch_pubmed_abstracts(pmids, offline=False)

    kev_client = None
    tier2_cache_path = args.output_dir / "tier2_kev_cache.jsonl"
    tier2_cache = load_tier2_cache(tier2_cache_path) if args.adjudicate_with_kev else {}
    if args.adjudicate_with_kev:
        from typesafe_sdk import TypeSafeClient

        if args.provider == "local":
            kev_client = TypeSafeClient(api_key="local-open-source", base_url=args.base_url)
        elif args.provider == "openrouter":
            kev_client = TypeSafeClient(
                api_key=os.environ["OPENROUTER_API_KEY"],
                base_url="https://openrouter.ai/api/v1",
            )
        else:
            kev_client = TypeSafeClient(api_key=os.environ["TYPESAFE_API_KEY"])

    labeled_rows: List[Dict[str, Any]] = []
    tier1_rows: List[Dict[str, Any]] = []
    combined_eval_rows: List[Dict[str, Any]] = []
    tier_counts = Counter()
    censor_counts = Counter()
    reason_counts = Counter()

    try:
        for row in rows:
            nctid = row["nctid"]
            ct_rec = enricher.study_cache.get(nctid, {})
            outcome = resolve_trial_outcome_tier1(
                row=row,
                progressed_map=progressed_map,
                ctgov_record=ct_rec,
                maturity_cutoff_year=args.maturity_cutoff_year,
            )

            # Tier 2 Kev/Jev adjudication for unreported completed or ambiguous termination trials
            if (
                outcome.label is None
                and kev_client is not None
                and outcome.censor_status in {"unreported_completed", "ambiguous_termination"}
            ):
                pmids = enricher.get_all_pmids(nctid)
                abstracts = [enricher.pubmed_cache[p] for p in pmids if enricher.pubmed_cache.get(p)]
                if abstracts or (ct_rec.get("why_stopped") or row.get("why_stop")):
                    t2 = adjudicate_tier2_with_kev(
                        kev_client,
                        args.model,
                        row,
                        ct_rec,
                        abstracts,
                        args.min_kev_confidence,
                        cache=tier2_cache,
                        cache_path=tier2_cache_path,
                    )
                    if t2 is not None:
                        t2.start_year = outcome.start_year
                        outcome = t2

            tier_counts[outcome.tier] += 1
            censor_counts[outcome.censor_status] += 1
            reason_counts[outcome.reason.split(":")[0]] += 1

            out_row = dict(row)
            if gold_col:
                out_row["gold_label"] = gold_by_nctid.get(nctid, "")
            out_row["label"] = "" if outcome.label is None else str(outcome.label)
            out_row["soft_label"] = "" if outcome.soft_label is None else str(outcome.soft_label)
            out_row["label_tier"] = outcome.tier
            out_row["label_reason"] = outcome.reason
            out_row["sample_weight"] = str(outcome.sample_weight)
            out_row["censor_status"] = outcome.censor_status
            out_row["start_year"] = "" if outcome.start_year is None else str(outcome.start_year)
            labeled_rows.append(out_row)

            if outcome.tier == "tier1_verified" and outcome.label in (0, 1):
                tier1_rows.append(out_row)
            if outcome.label in (0, 1):
                combined_eval_rows.append(out_row)
    finally:
        if kev_client is not None and hasattr(kev_client, "close"):
            kev_client.close()

    if labeled_rows:
        fieldnames = list(labeled_rows[0].keys())
        with (args.output_dir / "labeled_trials_full.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(labeled_rows)

        with (args.output_dir / "tier1_verified_trials.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(tier1_rows)

        with (args.output_dir / "labeled_for_eval.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(combined_eval_rows)

    tier1_pos = sum(1 for r in tier1_rows if r["label"] == "1")
    summary: Dict[str, Any] = {
        "total_trials": len(labeled_rows),
        "tier_counts": dict(tier_counts),
        "censor_status_counts": dict(censor_counts),
        "reason_counts": dict(reason_counts),
        "tier1_verified_count": len(tier1_rows),
        "tier1_positive_count": tier1_pos,
        "tier1_positive_rate": round(tier1_pos / max(len(tier1_rows), 1), 4),
        "combined_labeled_count": len(combined_eval_rows),
    }

    if gold_col:
        validation = compute_labeler_validation_metrics(labeled_rows)
        summary["validation_against_gold"] = validation
        md = format_labeler_validation_markdown(
            validation,
            title=f"Blind Labeler Validation ({args.input_csv.name})",
        )
        (args.output_dir / "labeler_validation_report.md").write_text(md, encoding="utf-8")
        print("\n" + md)

    (args.output_dir / "labeling_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
