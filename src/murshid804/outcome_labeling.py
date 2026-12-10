"""Automated Tiered Outcome Labeling & Missing-Label Handling for Extended-Timeline Trials.

Assigns every clinical trial an explicit outcome label, provenance tier, confidence weight,
and censoring status instead of dropping or noisily labeling post-2021 trials:

  - Tier 1 (Verified Gold, weight=1.0):
      * Positive (1): Cross-trial phase progression (same drug + disease advanced to higher
        phase later) OR ClinicalTrials.gov v2 posted primary endpoint statistical p < 0.05.
      * Negative (0): TERMINATED/WITHDRAWN/SUSPENDED with biological/efficacy/safety/accrual
        failure in `whyStopped`, OR posted primary endpoint p >= 0.05.
  - Tier 2 (Kev/Jev Adjudicated Weak Label, weight=confidence in [0.5, 0.95]):
      * Ambiguous `whyStopped` or `COMPLETED` trials with linked PubMed readout abstracts
        classified by local open-source Kev (or TypeSafe Jev) System One model.
  - Tier 3 (Unlabeled / Right-Censored, label=None, weight=0.0):
      * Ongoing (`RECRUITING`, `ACTIVE_NOT_RECRUITING`, `ENROLLING_BY_INVITATION`),
        administrative stops (`COVID-19`, sponsor business pivot, funding), or
        `COMPLETED` trials with no posted results, no PubMed readout, and no phase progression.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import quote

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore

from murshid804.protein_mapping import normalize_drug_names


CTGOV_V2_STUDY = "https://clinicaltrials.gov/api/v2/studies"
PUBMED_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
PUBMED_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"

_PHASE_RANK = {
    "early phase 1": 0.5,
    "early_phase1": 0.5,
    "phase 1": 1.0,
    "phase1": 1.0,
    "phase 1/phase 2": 1.5,
    "phase1/phase2": 1.5,
    "phase 2": 2.0,
    "phase2": 2.0,
    "phase 2/phase 3": 2.5,
    "phase2/phase3": 2.5,
    "phase 3": 3.0,
    "phase3": 3.0,
    "phase 4": 4.0,
    "phase4": 4.0,
}

_ADMIN_CENSOR_RE = re.compile(
    r"\b(?:covid|pandemic|sars-cov-2|business decision|strategic|sponsor decision|"
    r"funding|financial|budget|pi left|investigator left|relocat|administrative|"
    r"company decision|portfolio|merger|acquisition|replaced by|superseded)\b",
    flags=re.IGNORECASE,
)

_BIO_FAIL_RE = re.compile(
    r"\b(?:lack of efficacy|inefficac|futility|did not meet|failed to meet|"
    r"no efficacy|insufficient efficacy|toxicity|adverse event|safety concern|"
    r"safety issue|unsafe|side effect|dose[- ]limiting|dlt|tolerability|"
    r"unacceptable toxicity|benefit[- ]risk|negative interim|stopped early for futility)\b",
    flags=re.IGNORECASE,
)

_ACCRUAL_FAIL_RE = re.compile(
    r"\b(?:poor accrual|slow accrual|low accrual|poor enrollment|slow enrollment|"
    r"low enrollment|lack of accrual|lack of enrollment|unable to recruit|"
    r"insufficient enrollment|recruitment)\b",
    flags=re.IGNORECASE,
)

_PVALUE_RE = re.compile(r"([<>≤≥=]?\s*0?\.\d+(?:e-?\d+)?|[<>≤≥=]?\s*\d+(?:\.\d+)?e-\d+)", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9]{4,}")


@dataclass
class TrialOutcomeLabel:
    nctid: str
    label: Optional[int]  # 1, 0, or None (unlabeled / censored)
    soft_label: Optional[float]  # continuous probability in [0, 1] when available
    tier: str  # "tier1_verified", "tier2_kev_adjudicated", "tier3_censored"
    reason: str
    sample_weight: float
    censor_status: str  # "observed", "right_censored_ongoing", "admin_censored", "unreported_completed"
    start_year: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_phase_rank(phase_text: str) -> Optional[float]:
    if not phase_text:
        return None
    norm = re.sub(r"[\[\]'\"_]+", " ", phase_text.lower()).strip()
    norm = re.sub(r"\s+", " ", norm)
    if norm in _PHASE_RANK:
        return _PHASE_RANK[norm]
    nums = [int(x) for x in re.findall(r"phase\s*([1-4])", norm)]
    if nums:
        return sum(nums) / len(nums)
    return None


def parse_year(date_text: str) -> Optional[int]:
    if not date_text:
        return None
    m = re.search(r"\b(19\d{2}|20\d{2})\b", str(date_text))
    return int(m.group(1)) if m else None


def parse_pvalue(text: str) -> Optional[float]:
    """Parse a ClinicalTrials.gov pValue string like '<0.001', '0.032', '= 0.41'."""
    if not text:
        return None
    cleaned = text.strip().replace(" ", "")
    m = _PVALUE_RE.search(cleaned)
    if not m:
        return None
    raw = m.group(1).strip()
    lt = raw.startswith("<") or raw.startswith("≤")
    gt = raw.startswith(">") or raw.startswith("≥")
    num_str = raw.lstrip("<>≤≥=")
    try:
        val = float(num_str)
    except ValueError:
        return None
    if lt:
        return max(val * 0.5, 1e-12)
    if gt:
        return min(val + 0.05, 1.0)
    return val


def classify_why_stopped(why_stopped: str) -> Tuple[Optional[int], str]:
    """Deterministically classify ClinicalTrials.gov `whyStopped` text."""
    text = (why_stopped or "").strip()
    if not text:
        return None, "empty_why_stopped"
    if _BIO_FAIL_RE.search(text):
        return 0, "why_stopped_efficacy_or_safety_failure"
    if _ADMIN_CENSOR_RE.search(text):
        return None, "why_stopped_administrative_censored"
    if _ACCRUAL_FAIL_RE.search(text):
        return 0, "why_stopped_recruitment_failure"
    return None, "why_stopped_ambiguous"


_GENERIC_DISEASE_STOPWORDS = {
    "cancer", "cancers", "carcinoma", "carcinomas", "tumor", "tumors", "tumour", "tumours",
    "neoplasm", "neoplasms", "disease", "diseases", "syndrome", "syndromes", "disorder",
    "disorders", "solid", "advanced", "metastatic", "recurrent", "refractory", "relapsed",
    "stage", "patients", "adult", "adults", "chronic", "acute", "primary", "secondary",
    "malignant", "malignancy", "malignancies", "unspecified", "locally", "unresectable",
    "newly", "diagnosed", "treated", "untreated", "type", "cell", "cells",
}

_BACKBONE_DRUGS = {
    "placebo", "saline", "normal saline", "sodium chloride", "dextrose", "water",
    "dexamethasone", "prednisone", "prednisolone", "methylprednisolone", "hydrocortisone",
    "cyclophosphamide", "paclitaxel", "docetaxel", "carboplatin", "cisplatin", "oxaliplatin",
    "fluorouracil", "5-fluorouracil", "gemcitabine", "doxorubicin", "epirubicin", "etoposide",
    "methotrexate", "vincristine", "vinblastine", "capecitabine", "fludarabine", "irinotecan",
    "temozolomide", "bendamustine", "cytarabine", "leucovorin", "filgrastim", "pegfilgrastim",
    "rituximab", "bevacizumab", "pembrolizumab", "nivolumab", "atezolizumab", "ipilimumab",
    "durvalumab", "trastuzumab", "cetuximab", "lenalidomide", "bortezomib", "radiation",
    "radiotherapy", "chemotherapy", "standard of care", "best supportive care", "aspirin",
    "metformin", "atorvastatin", "insulin", "heparin", "enoxaparin", "warfarin",
}


def _disease_key_tokens(diseases_text: str) -> set:
    toks = set(_WORD_RE.findall((diseases_text or "").lower()))
    specific = toks - _GENERIC_DISEASE_STOPWORDS
    return specific if specific else toks


def _disease_overlap_strong(dis_a: set, dis_b: set) -> bool:
    if not dis_a or not dis_b:
        return False
    inter = len(dis_a & dis_b)
    if inter == 0:
        return False
    union = len(dis_a | dis_b)
    return (inter / union) >= 0.5 or inter >= 2


def detect_phase_progressions(rows: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """Detect trials whose investigational drug + specific disease progressed to a higher phase later.

    Enforces:
      1. Strict temporal ordering (`yr_a` and `yr_b` both known, with `yr_b >= yr_a`).
      2. Non-backbone investigational drug match (avoids false matches via chemotherapy
         backbones like paclitaxel/cyclophosphamide or placebo in combination trials).
      3. Specific indication overlap (Jaccard >= 0.5 after removing generic terms like `cancer`).
    """
    drug_index: Dict[str, List[Tuple[str, float, int, set, set]]] = {}
    for row in rows:
        nctid = str(row.get("nctid") or "").strip()
        phase_rank = parse_phase_rank(str(row.get("phase") or ""))
        start_yr = parse_year(str(row.get("start_date") or row.get("start_year") or ""))
        if not nctid or phase_rank is None or start_yr is None:
            continue
        dis_toks = _disease_key_tokens(str(row.get("diseases") or ""))
        drugs = set(normalize_drug_names(str(row.get("drugs") or "")))
        if not drugs:
            continue
        investigational = drugs - _BACKBONE_DRUGS
        key_drugs = investigational if investigational else drugs
        for drug in key_drugs:
            drug_index.setdefault(drug, []).append((nctid, phase_rank, start_yr, dis_toks, key_drugs))

    progressed: Dict[str, str] = {}
    for _drug, entries in drug_index.items():
        if len(entries) < 2:
            continue
        for nct_a, rank_a, yr_a, dis_a, drugs_a in entries:
            if nct_a in progressed or rank_a >= 3.5:
                continue
            for nct_b, rank_b, yr_b, dis_b, drugs_b in entries:
                if nct_b == nct_a:
                    continue
                # Must advance by at least 0.5 phase (e.g., Phase I -> Phase II)
                if rank_b < rank_a + 0.5:
                    continue
                # Strict temporal ordering within a plausible clinical window (0 to 10 years)
                if yr_b < yr_a or (yr_b - yr_a) > 10:
                    continue
                # All investigational drugs in Trial A must be present in Trial B
                if not drugs_a.issubset(drugs_b):
                    continue
                # Strong specific disease overlap
                if not _disease_overlap_strong(dis_a, dis_b):
                    continue
                progressed[nct_a] = nct_b
                break

    return progressed


_SAFETY_OR_PK_OUTCOME_RE = re.compile(
    r"\b("
    r"adverse\s+event|serious\s+adverse|treatment[- ]emergent|teae|sae\b|"
    r"dose[- ]limiting\s+toxicit|dlt\b|maximum\s+tolerated\s+dose|mtd\b|"
    r"safety|tolerabilit|toxicit|pharmacokinetic|cmax|auc0|half[- ]life|t1/2"
    r")\b",
    re.IGNORECASE,
)


def extract_primary_pvalues_from_ctgov_study(study_json: Dict[str, Any]) -> List[float]:
    """Extract statistical p-values for primary *efficacy* outcome measures from CT.gov v2 JSON.

    Excludes safety/adverse-event/tolerability/PK-only primary measures where p < 0.05
    can reflect excess toxicity rather than clinical efficacy.
    """
    results_sec = study_json.get("resultsSection") or {}
    om_mod = results_sec.get("outcomeMeasuresModule") or {}
    measures = om_mod.get("outcomeMeasures") or []
    pvals: List[float] = []
    for measure in measures:
        if (measure.get("type") or "").upper() != "PRIMARY":
            continue
        title_desc = f"{measure.get('title') or ''} {measure.get('description') or ''}"
        if _SAFETY_OR_PK_OUTCOME_RE.search(title_desc):
            continue
        for analysis in measure.get("analyses") or []:
            comment = f"{analysis.get('statisticalComment') or ''} {analysis.get('nonInferiorityComment') or ''}"
            if _SAFETY_OR_PK_OUTCOME_RE.search(comment):
                continue
            pv = parse_pvalue(str(analysis.get("pValue") or ""))
            if pv is not None:
                pvals.append(pv)
    return pvals


def extract_pmids_from_ctgov_study(study_json: Dict[str, Any]) -> List[str]:
    """Extract RESULT-type (preferred) or general PubMed IDs from a ClinicalTrials.gov v2 study."""
    refs = (
        ((study_json.get("protocolSection") or {}).get("referencesModule") or {}).get("references") or []
    )
    result_pmids = [str(r["pmid"]) for r in refs if r.get("pmid") and (r.get("type") or "").upper() == "RESULT"]
    if result_pmids:
        return result_pmids[:3]
    return [str(r["pmid"]) for r in refs if r.get("pmid")][:2]


def extract_outcome_record_from_ctgov_study(data: Dict[str, Any]) -> Dict[str, Any]:
    """Extract normalized outcome fields from a raw ClinicalTrials.gov v2 study JSON."""
    proto = data.get("protocolSection") or {}
    status_mod = proto.get("statusModule") or {}
    return {
        "overall_status": status_mod.get("overallStatus") or "",
        "why_stopped": status_mod.get("whyStopped") or "",
        "start_date": (status_mod.get("startDateStruct") or {}).get("date") or "",
        "completion_date": (status_mod.get("completionDateStruct") or {}).get("date") or "",
        "has_results": bool(data.get("hasResults")),
        "primary_pvalues": extract_primary_pvalues_from_ctgov_study(data),
        "result_pmids": extract_pmids_from_ctgov_study(data),
    }


class CTGovEnricher:
    """Cached bulk fetcher for ClinicalTrials.gov v2 study metadata/results and PubMed abstracts."""

    def __init__(self, cache_dir: Path, timeout: float = 20.0, max_workers: int = 6) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.max_workers = max_workers
        self.study_cache_path = self.cache_dir / "ctgov_v2_outcomes_cache.json"
        self.pubmed_cache_path = self.cache_dir / "pubmed_abstracts_cache.json"
        self.nct_pubmed_cache_path = self.cache_dir / "nctid_pubmed_search_cache.json"
        self.study_cache: Dict[str, Dict[str, Any]] = self._load_json(self.study_cache_path)
        self.pubmed_cache: Dict[str, str] = self._load_json(self.pubmed_cache_path)
        self.nct_pubmed_cache: Dict[str, List[str]] = self._load_json(self.nct_pubmed_cache_path)

    @staticmethod
    def _load_json(path: Path) -> Dict[str, Any]:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def save_caches(self) -> None:
        self.study_cache_path.write_text(json.dumps(self.study_cache, indent=2), encoding="utf-8")
        self.pubmed_cache_path.write_text(json.dumps(self.pubmed_cache, indent=2), encoding="utf-8")
        self.nct_pubmed_cache_path.write_text(json.dumps(self.nct_pubmed_cache, indent=2), encoding="utf-8")

    def fetch_studies(self, nctids: Sequence[str], offline: bool = False) -> None:
        if offline or requests is None:
            return
        missing = sorted({nid for nid in nctids if nid and nid not in self.study_cache})
        if not missing:
            return

        def fetch_one(nctid: str) -> Tuple[str, Dict[str, Any]]:
            for attempt in range(3):
                try:
                    resp = requests.get(f"{CTGOV_V2_STUDY}/{quote(nctid)}", timeout=self.timeout)
                    if resp.status_code == 200:
                        return nctid, extract_outcome_record_from_ctgov_study(resp.json())
                    if resp.status_code == 404:
                        return nctid, {}
                    time.sleep(0.5 * (2**attempt))
                except Exception:
                    time.sleep(0.5 * (2**attempt))
            return nctid, {}

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for nctid, rec in pool.map(fetch_one, missing):
                self.study_cache[nctid] = rec
        self.save_caches()

    def search_pubmed_by_nctids(self, nctids: Sequence[str], offline: bool = False) -> None:
        """Discover PubMed PMIDs that cite an NCT ID even if missing from CT.gov referencesModule."""
        if offline or requests is None:
            return
        missing = sorted({nid for nid in nctids if nid and nid not in self.nct_pubmed_cache})
        if not missing:
            return

        for idx, nctid in enumerate(missing):
            pmids: List[str] = []
            for attempt in range(2):
                try:
                    resp = requests.get(
                        PUBMED_ESEARCH,
                        params={
                            "db": "pubmed",
                            "term": f"{nctid}[si] OR {nctid}[All Fields]",
                            "retmode": "json",
                            "retmax": 3,
                        },
                        timeout=self.timeout,
                    )
                    if resp.status_code == 200:
                        pmids = [str(p) for p in ((resp.json().get("esearchresult") or {}).get("idlist") or [])]
                        break
                    time.sleep(0.5 * (2**attempt))
                except Exception:
                    time.sleep(0.5 * (2**attempt))
            self.nct_pubmed_cache[nctid] = pmids[:3]
            time.sleep(0.34)  # Stay strictly under NCBI 3 req/sec limit without API key
            if (idx + 1) % 50 == 0:
                self.save_caches()
        self.save_caches()

    def get_all_pmids(self, nctid: str) -> List[str]:
        """Return deduplicated PMIDs from CT.gov referencesModule plus PubMed NCT-ID search."""
        ct_pmids = list((self.study_cache.get(nctid) or {}).get("result_pmids") or [])
        search_pmids = list(self.nct_pubmed_cache.get(nctid) or [])
        seen = set()
        out: List[str] = []
        for p in ct_pmids + search_pmids:
            if p and p not in seen:
                seen.add(p)
                out.append(p)
        return out[:3]

    def fetch_pubmed_abstracts(self, pmids: Sequence[str], offline: bool = False) -> None:
        if offline or requests is None:
            return
        missing = sorted({p for p in pmids if p and p not in self.pubmed_cache})
        if not missing:
            return

        for start in range(0, len(missing), 40):
            batch = missing[start : start + 40]
            try:
                resp = requests.get(
                    PUBMED_EFETCH,
                    params={"db": "pubmed", "id": ",".join(batch), "retmode": "xml"},
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    # Lightweight XML regex extraction (zero extra deps)
                    for art in re.findall(r"<PubmedArticle>.*?</PubmedArticle>", resp.text, flags=re.S):
                        pmid_m = re.search(r"<PMID[^>]*>(\d+)</PMID>", art)
                        if not pmid_m:
                            continue
                        pmid = pmid_m.group(1)
                        abs_parts = re.findall(r"<AbstractText[^>]*>(.*?)</AbstractText>", art, flags=re.S)
                        clean_abs = re.sub(r"<[^>]+>", " ", " ".join(abs_parts))
                        clean_abs = re.sub(r"\s+", " ", clean_abs).strip()
                        self.pubmed_cache[pmid] = clean_abs[:2000]
                time.sleep(0.35)
            except Exception:
                continue
        for pmid in missing:
            self.pubmed_cache.setdefault(pmid, "")
        self.save_caches()


def resolve_trial_outcome_tier1(
    row: Dict[str, Any],
    progressed_map: Dict[str, str],
    ctgov_record: Optional[Dict[str, Any]] = None,
    maturity_cutoff_year: Optional[int] = None,
) -> TrialOutcomeLabel:
    """Resolve deterministic Tier 1 outcome or explicit censoring status for one trial."""
    nctid = str(row.get("nctid") or "").strip()
    ct = ctgov_record or {}

    status = str(ct.get("overall_status") or row.get("status") or "").strip().lower().replace("_", " ")
    why_stop = str(ct.get("why_stopped") or row.get("why_stop") or "").strip()
    start_year = parse_year(str(ct.get("start_date") or row.get("start_date") or row.get("start_year") or ""))
    pvals: List[float] = list(ct.get("primary_pvalues") or [])

    # 1. Right-censored ongoing trials
    if any(tok in status for tok in ("recruiting", "not yet recruiting", "enrolling", "active, not recruiting", "active not recruiting")):
        return TrialOutcomeLabel(
            nctid=nctid,
            label=None,
            soft_label=None,
            tier="tier3_censored",
            reason=f"ongoing_status:{status}",
            sample_weight=0.0,
            censor_status="right_censored_ongoing",
            start_year=start_year,
        )

    # 2. Terminated / Withdrawn / Suspended -> MUST run before phase progression so a stopped
    #    trial is never mislabeled as a pass via another trial sharing a drug!
    if any(tok in status for tok in ("terminated", "withdrawn", "suspended")):
        lbl, reason = classify_why_stopped(why_stop)
        if lbl == 0:
            return TrialOutcomeLabel(
                nctid=nctid,
                label=0,
                soft_label=0.0,
                tier="tier1_verified",
                reason=reason,
                sample_weight=1.0,
                censor_status="observed",
                start_year=start_year,
            )
        if reason == "why_stopped_administrative_censored":
            return TrialOutcomeLabel(
                nctid=nctid,
                label=None,
                soft_label=None,
                tier="tier3_censored",
                reason=reason,
                sample_weight=0.0,
                censor_status="admin_censored",
                start_year=start_year,
            )
        return TrialOutcomeLabel(
            nctid=nctid,
            label=None,
            soft_label=None,
            tier="tier3_censored",
            reason=reason,
            sample_weight=0.0,
            censor_status="ambiguous_termination",
            start_year=start_year,
        )

    # 3. Posted primary efficacy endpoint p-values from ClinicalTrials.gov v2 resultsSection
    #    Restricted strictly to COMPLETED efficacy-phase trials (Phase II/III; safety/PK primary
    #    measures are already excluded upstream). Phase I safety/dose-finding trials with posted
    #    p-values are deferred to Tier-2 PubMed/Kev adjudication because p < 0.05 alone does not
    #    establish clinical success in early-phase studies.
    phase_rank = parse_phase_rank(str(row.get("phase") or ""))
    if pvals and "completed" in status and (phase_rank is None or phase_rank >= 1.5):
        min_p = min(pvals)
        if min_p < 0.05:
            return TrialOutcomeLabel(
                nctid=nctid,
                label=1,
                soft_label=1.0,
                tier="tier1_verified",
                reason=f"ctgov_primary_efficacy_pvalue_significant:{min_p:.4g}",
                sample_weight=1.0,
                censor_status="observed",
                start_year=start_year,
            )
        return TrialOutcomeLabel(
            nctid=nctid,
            label=0,
            soft_label=0.0,
            tier="tier1_verified",
            reason=f"ctgov_primary_efficacy_pvalue_nonsignificant:{min_p:.4g}",
            sample_weight=1.0,
            censor_status="observed",
            start_year=start_year,
        )

    # 4. Cross-trial phase progression (ONLY for completed trials!)
    if "completed" in status and nctid in progressed_map:
        return TrialOutcomeLabel(
            nctid=nctid,
            label=1,
            soft_label=1.0,
            tier="tier1_verified",
            reason=f"phase_progression_to:{progressed_map[nctid]}",
            sample_weight=1.0,
            censor_status="observed",
            start_year=start_year,
        )

    # 5. Completed without posted results or phase progression -> unreported (candidate for Tier-2 Kev/PubMed)
    if "completed" in status:
        if maturity_cutoff_year is not None and start_year is not None and start_year > maturity_cutoff_year:
            return TrialOutcomeLabel(
                nctid=nctid,
                label=None,
                soft_label=None,
                tier="tier3_censored",
                reason="completed_within_maturity_buffer",
                sample_weight=0.0,
                censor_status="unreported_completed",
                start_year=start_year,
            )
        return TrialOutcomeLabel(
            nctid=nctid,
            label=None,
            soft_label=None,
            tier="tier3_censored",
            reason="completed_no_posted_results_or_progression",
            sample_weight=0.0,
            censor_status="unreported_completed",
            start_year=start_year,
        )

    return TrialOutcomeLabel(
        nctid=nctid,
        label=None,
        soft_label=None,
        tier="tier3_censored",
        reason=f"unknown_status:{status}",
        sample_weight=0.0,
        censor_status="unknown",
        start_year=start_year,
    )


def _binary_agreement_stats(pairs: List[Tuple[int, int]], total_n: int) -> Dict[str, Any]:
    """Compute agreement metrics (accuracy, precision, recall, F1, Cohen's kappa) on (gold, pred) pairs."""
    n = len(pairs)
    if n == 0:
        return {
            "labeled_count": 0,
            "total_count": total_n,
            "coverage": 0.0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "cohen_kappa": None,
        }
    tp = sum(1 for g, p in pairs if g == 1 and p == 1)
    fp = sum(1 for g, p in pairs if g == 0 and p == 1)
    tn = sum(1 for g, p in pairs if g == 0 and p == 0)
    fn = sum(1 for g, p in pairs if g == 1 and p == 0)
    acc = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    p_gold_pos = (tp + fn) / n
    p_pred_pos = (tp + fp) / n
    p_expected = p_gold_pos * p_pred_pos + (1.0 - p_gold_pos) * (1.0 - p_pred_pos)
    kappa = (acc - p_expected) / (1.0 - p_expected) if abs(1.0 - p_expected) > 1e-12 else 0.0
    return {
        "labeled_count": n,
        "total_count": total_n,
        "coverage": round(n / max(total_n, 1), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "cohen_kappa": round(kappa, 4),
    }


def compute_labeler_validation_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Audit automated outcome labels blindly against human-curated gold labels.

    Each record should contain `gold_label` ('0' or '1'), `label` ('' or '0'/'1'),
    `label_tier`, and `label_reason`.
    """
    valid_records = [r for r in records if str(r.get("gold_label", "")).strip() in {"0", "1"}]
    total_n = len(valid_records)

    tier_buckets: Dict[str, List[Tuple[int, int]]] = {
        "tier1_verified": [],
        "tier2_kev_adjudicated": [],
        "combined_labeled": [],
    }
    reason_buckets: Dict[str, List[Tuple[int, int]]] = {}

    for rec in valid_records:
        pred_raw = str(rec.get("label", "")).strip()
        if pred_raw not in {"0", "1"}:
            continue
        gold = int(str(rec["gold_label"]).strip())
        pred = int(pred_raw)
        tier = str(rec.get("label_tier", ""))
        reason_key = str(rec.get("label_reason", "unknown")).split(":")[0]

        tier_buckets["combined_labeled"].append((gold, pred))
        if tier in tier_buckets:
            tier_buckets[tier].append((gold, pred))
        reason_buckets.setdefault(reason_key, []).append((gold, pred))

    by_tier = {k: _binary_agreement_stats(v, total_n) for k, v in tier_buckets.items()}
    by_reason = {
        k: _binary_agreement_stats(v, total_n)
        for k, v in sorted(reason_buckets.items(), key=lambda kv: -len(kv[1]))
    }
    return {
        "gold_total": total_n,
        "by_tier": by_tier,
        "by_reason": by_reason,
    }


def format_labeler_validation_markdown(validation: Dict[str, Any], title: str = "Automated Outcome Labeler Validation") -> str:
    """Format blind labeler validation metrics as a publication-ready Markdown table."""
    lines = [
        f"# {title}",
        "",
        f"Evaluated blindly on **{validation['gold_total']:,}** held-out trials with human-curated ground truth.",
        "",
        "## Agreement by Labeling Tier",
        "",
        "| Tier | Labeled / Total | Coverage | Accuracy | Precision | Recall | F1 | Cohen's kappa | TP / FP / TN / FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tier_name, stats in validation["by_tier"].items():
        if stats["labeled_count"] == 0:
            lines.append(f"| {tier_name} | 0 / {stats['total_count']} | 0.0% | — | — | — | — | — | 0/0/0/0 |")
        else:
            lines.append(
                f"| {tier_name} | {stats['labeled_count']} / {stats['total_count']} | "
                f"{stats['coverage']*100:.1f}% | {stats['accuracy']:.4f} | {stats['precision']:.4f} | "
                f"{stats['recall']:.4f} | {stats['f1']:.4f} | {stats['cohen_kappa']:.4f} | "
                f"{stats['tp']}/{stats['fp']}/{stats['tn']}/{stats['fn']} |"
            )

    if validation.get("by_reason"):
        lines += [
            "",
            "## Accuracy Breakdown by Labeling Rule",
            "",
            "| Rule / Reason | Labeled | Accuracy | Precision | Recall | TP / FP / TN / FN |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for reason, stats in validation["by_reason"].items():
            lines.append(
                f"| `{reason}` | {stats['labeled_count']} | {stats['accuracy']:.4f} | "
                f"{stats['precision']:.4f} | {stats['recall']:.4f} | "
                f"{stats['tp']}/{stats['fp']}/{stats['tn']}/{stats['fn']} |"
            )
    return "\n".join(lines) + "\n"

