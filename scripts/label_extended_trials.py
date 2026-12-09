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
    detect_phase_progressions,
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
    parser.add_argument("--fetch-pubmed", action="store_true", help="Fetch linked PubMed abstracts for Tier-2 adjudication.")
    parser.add_argument(
        "--adjudicate-with-kev",
        action="store_true",
        help="Use local open-source Kev (or TypeSafe Jev) to adjudicate Tier-2 ambiguous/PubMed trials.",
    )
    parser.add_argument("--provider", choices=["local", "typesafe", "openrouter"], default="local")
    parser.add_argument("--base-url", type=str, default=DEFAULT_LOCAL_KEV_URL)
    parser.add_argument("--model", type=str, default="kev-4b")
    parser.add_argument("--min-kev-confidence", type=float, default=0.80)
    parser.add_argument(
        "--maturity-cutoff-year",
        type=int,
        default=None,
        help="Optional start-year cutoff (e.g. 2023) to prevent early-termination bias in recent cohorts.",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def adjudicate_tier2_with_kev(
    client: Any,
    model: str,
    row: Dict[str, str],
    ct_rec: Dict[str, Any],
    abstracts: List[str],
    min_conf: float,
) -> Optional[TrialOutcomeLabel]:
    from typesafe_sdk import Choice, Noul

    state = {
        "nctid": row.get("nctid", ""),
        "phase": row.get("phase", ""),
        "status": ct_rec.get("overall_status") or row.get("status", ""),
        "why_stopped": ct_rec.get("why_stopped") or row.get("why_stop", ""),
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

    if choice == "MET_PRIMARY_ENDPOINT" and conf >= min_conf:
        return TrialOutcomeLabel(
            nctid=row["nctid"],
            label=1,
            soft_label=round(p_yes, 4),
            tier="tier2_kev_adjudicated",
            reason=f"kev_adjudicated_pass:conf={conf:.2f}",
            sample_weight=round(conf, 4),
            censor_status="observed_weak",
        )
    if choice == "FAILED_BIOLOGICAL_OR_RECRUITMENT" and conf >= min_conf:
        return TrialOutcomeLabel(
            nctid=row["nctid"],
            label=0,
            soft_label=round(p_yes, 4),
            tier="tier2_kev_adjudicated",
            reason=f"kev_adjudicated_fail:conf={conf:.2f}",
            sample_weight=round(conf, 4),
            censor_status="observed_weak",
        )
    if choice == "ADMINISTRATIVE_CENSORED" and conf >= min_conf:
        return TrialOutcomeLabel(
            nctid=row["nctid"],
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
        rows = list(csv.DictReader(stream))
    if args.limit > 0:
        rows = rows[: args.limit]

    ref_rows: List[Dict[str, str]] = list(rows)
    for ref_path in args.reference_csvs:
        if ref_path.exists():
            with ref_path.open("r", encoding="utf-8") as stream:
                ref_rows.extend(list(csv.DictReader(stream)))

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

    # Optionally fetch linked PubMed abstracts for unresolved trials
    if args.fetch_pubmed:
        pmids = [
            pmid
            for r in rows
            for pmid in (enricher.study_cache.get(r.get("nctid", ""), {}).get("result_pmids") or [])
        ]
        print(f"Fetching {len(set(pmids)):,} linked PubMed abstracts...")
        enricher.fetch_pubmed_abstracts(pmids, offline=False)

    kev_client = None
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
                pmids = ct_rec.get("result_pmids") or []
                abstracts = [enricher.pubmed_cache[p] for p in pmids if enricher.pubmed_cache.get(p)]
                if abstracts or (ct_rec.get("why_stopped") or row.get("why_stop")):
                    t2 = adjudicate_tier2_with_kev(
                        kev_client, args.model, row, ct_rec, abstracts, args.min_kev_confidence
                    )
                    if t2 is not None:
                        t2.start_year = outcome.start_year
                        outcome = t2

            tier_counts[outcome.tier] += 1
            censor_counts[outcome.censor_status] += 1
            reason_counts[outcome.reason.split(":")[0]] += 1

            out_row = dict(row)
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

    tier1_pos = sum(1 for r in tier1_rows if r["label"] == "1")
    summary = {
        "total_trials": len(labeled_rows),
        "tier_counts": dict(tier_counts),
        "censor_status_counts": dict(censor_counts),
        "reason_counts": dict(reason_counts),
        "tier1_verified_count": len(tier1_rows),
        "tier1_positive_count": tier1_pos,
        "tier1_positive_rate": round(tier1_pos / max(len(tier1_rows), 1), 4),
    }
    (args.output_dir / "labeling_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
