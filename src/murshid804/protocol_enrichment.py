"""Strictly Pre-Start ClinicalTrials.gov v2 Protocol Enrichment (Scale 5+).

Fetches and caches public ClinicalTrials.gov v2 trial registration metadata that is
strictly known BEFORE trial readout (zero outcome/post-hoc leakage):
  - Study design: allocation (randomized), masking (blinded), intervention model
    (parallel/crossover/single-group), primary purpose, arm count, control arm flag
  - Oversight & operational scale: DMC flag, sponsor class (Industry/NIH/Other),
    lead sponsor (for leak-free train-only Bayesian sponsor prior), multicenter &
    geographic spread (location/country counts), eligibility demographics
  - Pre-start protocol text: official/brief title, brief summary, and primary outcome
    measure descriptions (never results, never status, never whyStopped)
"""

from __future__ import annotations

import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore

CTGOV_V2_STUDY = "https://clinicaltrials.gov/api/v2/studies"

PROTOCOL_FEATURE_NAMES: List[str] = [
    "s5p_is_randomized",
    "s5p_is_blinded_double_plus",
    "s5p_is_parallel",
    "s5p_is_single_group",
    "s5p_has_control_arm",
    "s5p_log_num_arms",
    "s5p_is_industry_sponsor",
    "s5p_is_nih_academic",
    "s5p_has_dmc",
    "s5p_log_num_primary_outcomes",
    "s5p_log_num_secondary_outcomes",
    "s5p_healthy_volunteers",
    "s5p_has_min_age",
    "s5p_has_max_age",
    "s5p_log_num_locations",
    "s5p_is_multicenter",
    "s5p_log_num_countries",
    "s5p_is_treatment_purpose",
    "s5p_sponsor_rate_delta",
    "s5p_sponsor_log_n",
]

_AGE_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")


def _parse_age_years(age_str: str) -> Optional[float]:
    if not age_str:
        return None
    m = _AGE_NUM_RE.search(age_str)
    if not m:
        return None
    val = float(m.group(1))
    low = age_str.lower()
    if "month" in low:
        return val / 12.0
    if "week" in low:
        return val / 52.0
    if "day" in low:
        return val / 365.0
    return val


def extract_prestart_protocol_record(study_json: Dict[str, Any]) -> Dict[str, Any]:
    """Extract strictly pre-start registration metadata from a CT.gov v2 study JSON.

    Explicitly excludes statusModule outcomes (`overallStatus`, `whyStopped`,
    `completionDate`) and `resultsSection` to guarantee zero label leakage.
    """
    proto = study_json.get("protocolSection") or {}
    ident = proto.get("identificationModule") or {}
    sponsor_mod = proto.get("sponsorCollaboratorsModule") or {}
    oversight = proto.get("oversightModule") or {}
    desc = proto.get("descriptionModule") or {}
    design = proto.get("designModule") or {}
    design_info = design.get("designInfo") or {}
    masking_info = design_info.get("maskingInfo") or {}
    arms_mod = proto.get("armsInterventionsModule") or {}
    outcomes_mod = proto.get("outcomesModule") or {}
    elig_mod = proto.get("eligibilityModule") or {}
    loc_mod = proto.get("contactsLocationsModule") or {}

    arm_groups = arms_mod.get("armGroups") or []
    arm_types = [(a.get("type") or "").upper() for a in arm_groups]
    has_control = any(
        t in {"PLACEBO_COMPARATOR", "ACTIVE_COMPARATOR", "SHAM_COMPARATOR", "NO_INTERVENTION"}
        for t in arm_types
    )

    lead_sponsor = sponsor_mod.get("leadSponsor") or {}
    locations = loc_mod.get("locations") or []
    countries = sorted({(loc.get("country") or "").strip() for loc in locations if loc.get("country")})

    primary_outcomes = [
        (o.get("measure") or "").strip()
        for o in (outcomes_mod.get("primaryOutcomes") or [])
        if (o.get("measure") or "").strip()
    ]
    secondary_outcomes = outcomes_mod.get("secondaryOutcomes") or []

    brief_title = (ident.get("briefTitle") or "").strip()
    official_title = (ident.get("officialTitle") or "").strip()
    brief_summary = (desc.get("briefSummary") or "").strip()

    return {
        "nctid": (ident.get("nctId") or "").strip(),
        "allocation": (design_info.get("allocation") or "").upper(),
        "intervention_model": (design_info.get("interventionModel") or "").upper(),
        "primary_purpose": (design_info.get("primaryPurpose") or "").upper(),
        "masking": (masking_info.get("masking") or "").upper(),
        "num_arms": len(arm_groups),
        "has_control_arm": bool(has_control),
        "lead_sponsor": (lead_sponsor.get("name") or "").strip(),
        "sponsor_class": (lead_sponsor.get("class") or "").upper(),
        "has_dmc": bool(oversight.get("oversightHasDmc")),
        "num_primary_outcomes": len(primary_outcomes),
        "num_secondary_outcomes": len(secondary_outcomes),
        "healthy_volunteers": bool(elig_mod.get("healthyVolunteers")),
        "min_age_years": _parse_age_years(elig_mod.get("minimumAge") or ""),
        "max_age_years": _parse_age_years(elig_mod.get("maximumAge") or ""),
        "sex": (elig_mod.get("sex") or "").upper(),
        "num_locations": len(locations),
        "num_countries": len(countries),
        "title": (official_title or brief_title)[:400],
        "brief_summary": brief_summary[:1200],
        "primary_outcomes_text": " | ".join(primary_outcomes[:3])[:500],
    }


TIME_DEPENDENT_PROTOCOL_FEATURES = {
    "s5p_log_num_arms",
    "s5p_has_dmc",
    "s5p_log_num_secondary_outcomes",
    "s5p_log_num_locations",
    "s5p_is_multicenter",
    "s5p_log_num_countries",
}


def build_prestart_protocol_text(
    rec: Dict[str, Any],
    strict_immutable_only: bool = False,
    deidentify: bool = False,
) -> str:
    """Format strictly pre-start protocol text for PubMedBERT / Clinical-Kev.

    When `strict_immutable_only=True` (Experiment 2 Configs B/D), omits fields that may be
    amended or grow after registration (`num_arms`, `num_locations`, `brief_summary`).
    When `deidentify=True` (Experiment 8 / Config E), additionally omits verbatim `title`
    (which frequently carries study acronyms or drug names) while preserving immutable
    design class metadata and primary outcome measure structure.
    """
    hide_mutable = strict_immutable_only or deidentify
    parts = []
    if not deidentify and rec.get("title"):
        parts.append(f"Title: {rec['title']}")
    design_bits = []
    if rec.get("allocation"):
        design_bits.append(rec["allocation"].lower())
    if rec.get("masking"):
        design_bits.append(f"masking={rec['masking'].lower()}")
    if rec.get("intervention_model"):
        design_bits.append(rec["intervention_model"].lower())
    if rec.get("sponsor_class"):
        design_bits.append(f"sponsor={rec['sponsor_class'].lower()}")
    if not hide_mutable:
        if rec.get("num_arms"):
            design_bits.append(f"arms={rec['num_arms']}")
        if rec.get("num_locations"):
            design_bits.append(f"sites={rec['num_locations']}")
    if design_bits:
        parts.append("Design: " + ", ".join(design_bits))
    if rec.get("primary_outcomes_text"):
        parts.append(f"Primary Outcome: {rec['primary_outcomes_text']}")
    if not hide_mutable and rec.get("brief_summary"):
        parts.append(f"Summary: {rec['brief_summary'][:700]}")
    return "\n".join(parts)


def compute_train_sponsor_priors(
    train_rows: Sequence[Dict[str, str]],
    protocol_cache: Dict[str, Dict[str, Any]],
    smoothing_m: float = 8.0,
) -> Dict[str, Any]:
    """Fit leak-free empirical-Bayes sponsor approval priors strictly on the training split."""
    ys = [int(r["label"]) for r in train_rows if str(r.get("label", "")).strip() in {"0", "1"}]
    total_successes = sum(ys)
    global_rate = total_successes / max(len(ys), 1)
    counts: Dict[str, int] = {}
    pos_counts: Dict[str, int] = {}
    for r in train_rows:
        lbl_str = str(r.get("label", "")).strip()
        if lbl_str not in {"0", "1"}:
            continue
        rec = protocol_cache.get(r.get("nctid", "")) or {}
        sponsor = str(rec.get("lead_sponsor") or "").strip().lower()
        if not sponsor:
            continue
        counts[sponsor] = counts.get(sponsor, 0) + 1
        pos_counts[sponsor] = pos_counts.get(sponsor, 0) + int(lbl_str)
    smoothed = {
        sp: (pos_counts[sp] + smoothing_m * global_rate) / (n + smoothing_m)
        for sp, n in counts.items()
    }
    return {
        "global_rate": global_rate,
        "smoothing_m": float(smoothing_m),
        "n_train": int(len(ys)),
        "total_successes": int(total_successes),
        "smoothed_rate": smoothed,
        "counts": counts,
        "pos_counts": pos_counts,
    }


def extract_protocol_feature_vector(
    nctid: str,
    protocol_cache: Dict[str, Dict[str, Any]],
    sponsor_priors: Dict[str, Any],
    exclude_label: Optional[int] = None,
    strict_immutable_only: bool = False,
) -> List[float]:
    """Return 20-dim strictly pre-start protocol design + sponsor prior vector.

    When `exclude_label` is provided (0 or 1, used for training rows), applies exact
    leave-one-out (LOO) encoding to sponsor priors so training rows never see their own label.
    When `strict_immutable_only=True`, zeros out potentially time-dependent / mutable fields
    (location/country counts, DMC flag, arm count, secondary outcome count).
    """
    rec = protocol_cache.get(nctid) or {}
    if not rec:
        return [0.0] * len(PROTOCOL_FEATURE_NAMES)

    alloc = str(rec.get("allocation") or "").upper()
    mask = str(rec.get("masking") or "").upper()
    model = str(rec.get("intervention_model") or "").upper()
    purpose = str(rec.get("primary_purpose") or "").upper()
    sclass = str(rec.get("sponsor_class") or "").upper()
    sponsor = str(rec.get("lead_sponsor") or "").strip().lower()

    global_rate = float(sponsor_priors.get("global_rate", 0.5))
    sp_n = int((sponsor_priors.get("counts") or {}).get(sponsor, 0))
    if exclude_label is not None and sponsor_priors:
        n_train = int(sponsor_priors.get("n_train", 0))
        tot_s = int(sponsor_priors.get("total_successes", 0))
        if n_train > 1:
            global_rate = (tot_s - int(exclude_label)) / (n_train - 1)
        m = float(sponsor_priors.get("smoothing_m", 8.0))
        sp_pos = int((sponsor_priors.get("pos_counts") or {}).get(sponsor, 0))
        if sponsor and sp_n > 0:
            sp_n = max(sp_n - 1, 0)
            sp_pos = max(sp_pos - int(exclude_label), 0)
            sp_rate = (sp_pos + m * global_rate) / (sp_n + m)
        else:
            sp_rate = global_rate
    else:
        sp_rate = float((sponsor_priors.get("smoothed_rate") or {}).get(sponsor, global_rate))

    num_locs = int(rec.get("num_locations") or 0)
    num_countries = int(rec.get("num_countries") or 0)

    vec = [
        1.0 if alloc == "RANDOMIZED" else 0.0,
        1.0 if mask in {"DOUBLE", "TRIPLE", "QUADRUPLE"} else 0.0,
        1.0 if model == "PARALLEL" else 0.0,
        1.0 if model == "SINGLE_GROUP" else 0.0,
        1.0 if rec.get("has_control_arm") else 0.0,
        0.0 if strict_immutable_only else math.log1p(max(int(rec.get("num_arms") or 0), 0)),
        1.0 if sclass == "INDUSTRY" else 0.0,
        1.0 if sclass in {"NIH", "FED", "OTHER"} else 0.0,
        0.0 if strict_immutable_only else (1.0 if rec.get("has_dmc") else 0.0),
        math.log1p(max(int(rec.get("num_primary_outcomes") or 0), 0)),
        0.0 if strict_immutable_only else math.log1p(max(int(rec.get("num_secondary_outcomes") or 0), 0)),
        1.0 if rec.get("healthy_volunteers") else 0.0,
        1.0 if rec.get("min_age_years") is not None else 0.0,
        1.0 if rec.get("max_age_years") is not None else 0.0,
        0.0 if strict_immutable_only else math.log1p(max(num_locs, 0)),
        0.0 if strict_immutable_only else (1.0 if num_locs >= 2 else 0.0),
        0.0 if strict_immutable_only else math.log1p(max(num_countries, 0)),
        1.0 if purpose == "TREATMENT" else 0.0,
        sp_rate - global_rate,
        math.log1p(sp_n),
    ]
    return vec


class ProtocolEnrichmentFetcher:
    """Bulk parallel cached fetcher for strictly pre-start CT.gov v2 protocol metadata."""

    def __init__(self, cache_path: Path, timeout: float = 20.0, max_workers: int = 12) -> None:
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.max_workers = max_workers
        self.cache: Dict[str, Dict[str, Any]] = {}
        if self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.cache = {}

    def save(self) -> None:
        tmp = self.cache_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.cache, indent=2), encoding="utf-8")
        tmp.replace(self.cache_path)

    def fetch_missing(self, nctids: Sequence[str], offline: bool = False) -> None:
        if offline or requests is None:
            return
        missing = sorted({nid.strip() for nid in nctids if nid and nid.strip() not in self.cache})
        if not missing:
            return
        print(f"Fetching strictly pre-start CT.gov v2 protocol metadata for {len(missing):,} trials...")

        def fetch_one(nctid: str) -> Tuple[str, Dict[str, Any]]:
            for attempt in range(3):
                try:
                    resp = requests.get(f"{CTGOV_V2_STUDY}/{quote(nctid)}", timeout=self.timeout)
                    if resp.status_code == 200:
                        return nctid, extract_prestart_protocol_record(resp.json())
                    if resp.status_code == 404:
                        return nctid, {}
                    time.sleep(0.4 * (2**attempt))
                except Exception:
                    time.sleep(0.4 * (2**attempt))
            return nctid, {}

        done = 0
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for nctid, rec in pool.map(fetch_one, missing):
                self.cache[nctid] = rec
                done += 1
                if done % 500 == 0:
                    print(f"  Fetched {done:,}/{len(missing):,} protocol records...")
                    self.save()
        self.save()
