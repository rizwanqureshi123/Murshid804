#!/usr/bin/env python3
"""Download a reproducible post-2021 prospective clinical trial cohort from ClinicalTrials.gov v2.

Guarantees zero overlap with the pre-2021 TOP benchmark (`vendor/hint/data/phase_*_*.csv`),
resolves drug names to canonical SMILES (via TOP train-only lookup + batched ChEMBL REST),
maps condition strings to ICD-10 codes via TOP's training dictionary (zero leakage), and
pre-populates `results/extended_labeling_cache/ctgov_v2_outcomes_cache.json` so Stage 4
automated labeling (`scripts/label_extended_trials.py`) runs with zero duplicate CT.gov calls.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from murshid804.outcome_labeling import CTGovEnricher, extract_outcome_record_from_ctgov_study
from murshid804.protein_mapping import CHEMBL_BASE, normalize_drug_names

CTGOV_V2_STUDIES = "https://clinicaltrials.gov/api/v2/studies"

PHASE_TO_CTGOV = {
    "I": "PHASE1",
    "II": "PHASE2",
    "III": "PHASE3",
}

PHASE_LABEL = {
    "I": "phase 1",
    "II": "phase 2",
    "III": "phase 3",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download post-2021 extended clinical trials from ClinicalTrials.gov v2.")
    parser.add_argument("--phase", choices=["I", "II", "III"], required=True)
    parser.add_argument("--start-date", type=str, default="2021-01-01", help="Earliest start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", type=str, default="2025-12-31", help="Latest start date (YYYY-MM-DD).")
    parser.add_argument("--max-trials", type=int, default=1200, help="Maximum new post-2021 trials to collect.")
    parser.add_argument(
        "--statuses",
        type=str,
        default="COMPLETED,TERMINATED,WITHDRAWN,SUSPENDED",
        help="Comma-separated CT.gov v2 overallStatus filter.",
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "vendor" / "hint" / "data")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_DIR / "results" / "extended_labeling_cache")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "results" / "extended_cohort")
    parser.add_argument(
        "--require-smiles",
        action="store_true",
        help="Only keep trials with at least one resolved small-molecule SMILES (matching TOP).",
    )
    parser.add_argument("--timeout", type=float, default=25.0)
    return parser.parse_args()


def _safe_eval_list(raw: str) -> List[Any]:
    if not raw:
        return []
    try:
        val = ast.literal_eval(raw)
        return val if isinstance(val, list) else []
    except Exception:
        return []


def load_top_existing_nctids_and_dicts(
    data_dir: Path,
) -> Tuple[Set[str], Dict[str, str], Dict[str, List[str]]]:
    """Load all TOP NCT IDs (to exclude) plus train-only drug->SMILES and disease->ICD10 maps."""
    existing_nctids: Set[str] = set()
    drug_to_smiles: Dict[str, str] = {}
    disease_to_icds: Dict[str, List[str]] = {}

    for csv_path in sorted(data_dir.glob("phase_*_*.csv")):
        is_train = csv_path.name.endswith("_train.csv")
        with csv_path.open("r", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                nid = (row.get("nctid") or "").strip()
                if nid:
                    existing_nctids.add(nid)
                if not is_train:
                    continue
                drugs = _safe_eval_list(row.get("drugs", ""))
                smiless = _safe_eval_list(row.get("smiless", ""))
                if len(drugs) == len(smiless):
                    for d, s in zip(drugs, smiless):
                        dn = str(d).strip().lower()
                        sm = str(s).strip()
                        if dn and sm and dn not in drug_to_smiles:
                            drug_to_smiles[dn] = sm
                diseases = _safe_eval_list(row.get("diseases", ""))
                icdcodes = _safe_eval_list(row.get("icdcodes", ""))
                if len(diseases) == len(icdcodes):
                    for dis, icds in zip(diseases, icdcodes):
                        dk = str(dis).strip().lower()
                        if isinstance(icds, str):
                            icds = _safe_eval_list(icds)
                        if dk and isinstance(icds, list) and icds and dk not in disease_to_icds:
                            clean_icds = [str(c).strip() for c in icds if str(c).strip()]
                            if clean_icds:
                                disease_to_icds[dk] = clean_icds

    return existing_nctids, drug_to_smiles, disease_to_icds


def lookup_icd_codes_for_disease(disease_name: str, disease_to_icds: Dict[str, List[str]]) -> List[str]:
    """Map a condition name to ICD-10 codes using exact match or token-Jaccard match in train-only dict."""
    key = disease_name.strip().lower()
    if not key:
        return []
    if key in disease_to_icds:
        return disease_to_icds[key]
    q_toks = {w for w in key.replace("-", " ").split() if len(w) >= 4}
    if not q_toks:
        return []
    best_score = 0.0
    best_codes: List[str] = []
    for cand, codes in disease_to_icds.items():
        if key in cand or cand in key:
            return codes
        c_toks = {w for w in cand.replace("-", " ").split() if len(w) >= 4}
        if not c_toks:
            continue
        inter = len(q_toks & c_toks)
        if inter == 0:
            continue
        score = inter / len(q_toks | c_toks)
        if score > best_score:
            best_score = score
            best_codes = codes
    return best_codes if best_score >= 0.5 else []


def bulk_resolve_drug_smiles_chembl(
    drug_names: Sequence[str],
    seed_map: Dict[str, str],
    cache_path: Path,
    timeout: float = 20.0,
) -> Dict[str, str]:
    """Batch-resolve normalized drug names to canonical SMILES via ChEMBL REST API."""
    cache: Dict[str, str] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cache = {}

    resolved = dict(seed_map)
    resolved.update(cache)

    missing = sorted({d.strip().lower() for d in drug_names if d and d.strip().lower() not in resolved})
    if not missing:
        return resolved

    print(f"Batch-resolving {len(missing):,} uncached drug names to SMILES via ChEMBL...")
    batch_size = 40
    for i in range(0, len(missing), batch_size):
        batch = missing[i : i + batch_size]
        upper_batch = [b.upper() for b in batch]
        try:
            resp = requests.get(
                f"{CHEMBL_BASE}/molecule.json",
                params={"pref_name__in": ",".join(upper_batch), "limit": 1000},
                timeout=timeout,
            )
            if resp.status_code == 200:
                for mol in resp.json().get("molecules") or []:
                    pname = (mol.get("pref_name") or "").strip().lower()
                    sm = ((mol.get("molecule_structures") or {}).get("canonical_smiles") or "").strip()
                    if pname and sm:
                        cache[pname] = sm
                        resolved[pname] = sm
        except Exception:
            pass
        for b in batch:
            cache.setdefault(b, "")
            resolved.setdefault(b, "")
        if (i // batch_size) % 10 == 9:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return resolved


def parse_ctgov_study_to_row(
    study: Dict[str, Any],
    phase_str: str,
    drug_to_smiles: Dict[str, str],
    disease_to_icds: Dict[str, List[str]],
) -> Optional[Dict[str, str]]:
    """Convert one ClinicalTrials.gov v2 study JSON into a TOP-compatible CSV row."""
    proto = study.get("protocolSection") or {}
    ident = proto.get("identificationModule") or {}
    nctid = (ident.get("nctId") or "").strip()
    if not nctid:
        return None

    status_mod = proto.get("statusModule") or {}
    design_mod = proto.get("designModule") or {}
    arms_mod = proto.get("armsInterventionsModule") or {}
    cond_mod = proto.get("conditionsModule") or {}
    elig_mod = proto.get("eligibilityModule") or {}
    desc_mod = proto.get("descriptionModule") or {}
    sponsor_mod = proto.get("sponsorCollaboratorsModule") or {}
    outcomes_mod = proto.get("outcomesModule") or {}

    raw_drugs: List[str] = []
    for intr in arms_mod.get("interventions") or []:
        itype = (intr.get("type") or "").upper()
        name = (intr.get("name") or "").strip()
        if itype in {"DRUG", "BIOLOGICAL"} and name:
            raw_drugs.append(name)
    norm_drugs = normalize_drug_names(str(raw_drugs))
    if not norm_drugs:
        return None

    smiless = [drug_to_smiles[d] for d in norm_drugs if drug_to_smiles.get(d)]
    diseases = [str(c).strip().lower() for c in (cond_mod.get("conditions") or []) if str(c).strip()]
    icdcodes = [lookup_icd_codes_for_disease(d, disease_to_icds) for d in diseases]

    primary_outcomes = [
        (o.get("measure") or "").strip()
        for o in (outcomes_mod.get("primaryOutcomes") or [])
        if (o.get("measure") or "").strip()
    ]
    lead_sponsor = sponsor_mod.get("leadSponsor") or {}
    enrollment_info = design_mod.get("enrollmentInfo") or {}

    return {
        "nctid": nctid,
        "status": (status_mod.get("overallStatus") or "").strip().lower().replace("_", " "),
        "why_stop": (status_mod.get("whyStopped") or "").strip(),
        "phase": PHASE_LABEL.get(phase_str, phase_str),
        "diseases": repr(diseases),
        "icdcodes": repr(icdcodes),
        "drugs": repr(norm_drugs),
        "smiless": repr(smiless),
        "criteria": (elig_mod.get("eligibilityCriteria") or "").strip(),
        "start_date": ((status_mod.get("startDateStruct") or {}).get("date") or "").strip(),
        "completion_date": ((status_mod.get("completionDateStruct") or {}).get("date") or "").strip(),
        "sponsor": (lead_sponsor.get("name") or "").strip(),
        "sponsor_class": (lead_sponsor.get("class") or "").strip(),
        "enrollment": str(enrollment_info.get("count") or ""),
        "brief_summary": (desc_mod.get("briefSummary") or "").strip()[:1200],
        "primary_outcome": " | ".join(primary_outcomes)[:600],
    }


def download_studies(
    phase: str,
    start_date: str,
    end_date: str,
    statuses: str,
    exclude_nctids: Set[str],
    max_trials: int,
    timeout: float = 25.0,
) -> List[Dict[str, Any]]:
    """Paginate through ClinicalTrials.gov v2 API for interventional drug studies."""
    ct_phase = PHASE_TO_CTGOV[phase]
    adv = (
        f"AREA[StartDate]RANGE[{start_date},{end_date}] "
        f"AND AREA[StudyType]INTERVENTIONAL "
        f"AND AREA[Phase]{ct_phase} "
        f"AND AREA[InterventionType]DRUG"
    )
    studies: List[Dict[str, Any]] = []
    page_token: Optional[str] = None
    page_num = 0

    while len(studies) < max_trials:
        params: Dict[str, Any] = {
            "filter.overallStatus": statuses,
            "filter.advanced": adv,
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
            print(f"Stopped pagination early on page {page_num + 1} (HTTP {code}).")
            break

        payload = resp.json()
        batch = payload.get("studies") or []
        page_num += 1
        for st in batch:
            nid = (((st.get("protocolSection") or {}).get("identificationModule") or {}).get("nctId") or "").strip()
            if not nid or nid in exclude_nctids:
                continue
            studies.append(st)
            exclude_nctids.add(nid)
            if len(studies) >= max_trials:
                break

        print(f"Page {page_num}: collected {len(studies):,}/{max_trials:,} new post-2021 Phase {phase} trials")
        page_token = payload.get("nextPageToken")
        if not page_token or not batch:
            break

    return studies


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    existing_nctids, drug_to_smiles_seed, disease_to_icds = load_top_existing_nctids_and_dicts(args.data_dir)
    print(
        f"Loaded {len(existing_nctids):,} existing TOP NCT IDs to exclude | "
        f"train drug->SMILES dict: {len(drug_to_smiles_seed):,} | disease->ICD10 dict: {len(disease_to_icds):,}"
    )

    studies = download_studies(
        phase=args.phase,
        start_date=args.start_date,
        end_date=args.end_date,
        statuses=args.statuses,
        exclude_nctids=set(existing_nctids),
        max_trials=args.max_trials,
        timeout=args.timeout,
    )

    # Pre-populate CTGov outcome cache directly from downloaded JSONs (zero redundant API calls!)
    enricher = CTGovEnricher(cache_dir=args.cache_dir)
    all_drug_names: List[str] = []
    for st in studies:
        proto = st.get("protocolSection") or {}
        nid = ((proto.get("identificationModule") or {}).get("nctId") or "").strip()
        if nid:
            enricher.study_cache[nid] = extract_outcome_record_from_ctgov_study(st)
        for intr in (proto.get("armsInterventionsModule") or {}).get("interventions") or []:
            if (intr.get("type") or "").upper() in {"DRUG", "BIOLOGICAL"} and intr.get("name"):
                all_drug_names.extend(normalize_drug_names(str([intr["name"]])))
    enricher.save_caches()

    smiles_cache_path = args.output_dir / "chembl_name_to_smiles_cache.json"
    drug_to_smiles = bulk_resolve_drug_smiles_chembl(
        all_drug_names,
        seed_map=drug_to_smiles_seed,
        cache_path=smiles_cache_path,
        timeout=args.timeout,
    )

    rows: List[Dict[str, str]] = []
    with_smiles = 0
    for st in studies:
        row = parse_ctgov_study_to_row(st, args.phase, drug_to_smiles, disease_to_icds)
        if row is None:
            continue
        has_sm = row["smiless"] != "[]"
        if args.require_smiles and not has_sm:
            continue
        if has_sm:
            with_smiles += 1
        rows.append(row)

    out_csv = args.output_dir / f"phase_{args.phase}_extended_raw.csv"
    if rows:
        with out_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "phase": args.phase,
        "date_range": [args.start_date, args.end_date],
        "downloaded_studies": len(studies),
        "saved_rows": len(rows),
        "rows_with_smiles": with_smiles,
        "output_csv": str(out_csv),
    }
    (args.output_dir / f"phase_{args.phase}_download_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
