"""Multiscale Biological Feature & Dossier Builder (Scales 3, 4, and 5).

Enriches mapped UniProt protein targets (Scale 2) with three higher biological scales
using free, keyless public biomedical APIs:
  - Scale 3 (Pathway & PPI Network): Reactome pathway count/breadth (Open Targets)
    + STRING DB PPI network degree/hubness & interaction confidence.
  - Scale 4 (Organ Safety & Essentiality): Open Targets curated safety liabilities
    + gnomAD loss-of-function evolutionary constraint (LOEUF `oe`).
  - Scale 5 (Human Genetics & Tractability): Open Targets small-molecule / antibody
    druggability tractability + target-disease genetic & overall association scores.

Outputs both:
  - Compact 8-dim normalized numeric vector per trial (for Protein-HINT v2 / Multiscale-HINT)
  - Structured human-readable 5-scale biological dossier per trial (for Jev / local Kev)
"""

from __future__ import annotations

import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore


OPEN_TARGETS_URL = "https://api.platform.opentargets.org/api/v4/graphql"
STRING_API_URL = "https://string-db.org/api/json/interaction_partners"

MULTISCALE_FEATURE_NAMES: List[str] = [
    "scale3_log_pathway_count",
    "scale3_log_ppi_degree",
    "scale3_mean_ppi_score",
    "scale4_log_safety_liabilities",
    "scale4_lof_intolerance",
    "scale5_sm_tractability",
    "scale5_ab_tractability",
    "scale5_disease_genetic_match",
]

_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS = {"disease", "disorder", "syndrome", "unspecified", "type", "other", "with", "without", "and", "the"}


def _chunked(items: Sequence[str], size: int) -> List[List[str]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def _disease_tokens(text: str) -> set:
    return {w for w in _WORD_RE.findall((text or "").lower()) if w not in _STOPWORDS}


def match_target_disease_scores(
    trial_diseases_text: str,
    associated_diseases: Sequence[Dict[str, Any]],
) -> Tuple[float, float, str]:
    """Match a trial's disease text against Open Targets associatedDiseases rows.

    Returns `(best_overall_score, best_genetic_score, matched_disease_name)`.
    """
    trial_toks = _disease_tokens(trial_diseases_text)
    if not trial_toks or not associated_diseases:
        return 0.0, 0.0, ""

    best_overall = 0.0
    best_genetic = 0.0
    best_name = ""
    best_overlap = 0.0

    for row in associated_diseases:
        dis_name = str((row.get("disease") or {}).get("name") or "")
        dis_toks = _disease_tokens(dis_name)
        if not dis_toks:
            continue
        inter = len(trial_toks & dis_toks)
        if inter == 0:
            continue
        overlap = inter / max(min(len(trial_toks), len(dis_toks)), 1)
        overall = float(row.get("score") or 0.0)

        genetic = 0.0
        for dt in row.get("datatypeScores") or []:
            if dt.get("id") in {"genetic_association", "somatic_mutation"}:
                genetic = max(genetic, float(dt.get("score") or 0.0))

        # Prefer stronger token overlap, breaking ties by overall association score
        if (overlap, overall) > (best_overlap, best_overall):
            best_overlap = overlap
            best_overall = overall
            best_genetic = genetic if genetic > 0.0 else overall * 0.5
            best_name = dis_name

    return round(best_overall, 4), round(best_genetic, 4), best_name


class MultiscaleBioFetcher:
    """Cached bulk fetcher for Open Targets (Scales 3-5) + STRING DB PPI (Scale 3)."""

    def __init__(
        self,
        cache_dir: Path,
        timeout: float = 30.0,
        max_workers: int = 4,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.max_workers = max_workers

        self.ot_cache_path = self.cache_dir / "opentargets_target_cache.json"
        self.string_cache_path = self.cache_dir / "string_ppi_cache.json"
        self.ot_cache: Dict[str, Dict[str, Any]] = self._load_json(self.ot_cache_path)
        self.string_cache: Dict[str, Dict[str, Any]] = self._load_json(self.string_cache_path)

    @staticmethod
    def _load_json(path: Path) -> Dict[str, Any]:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def save_caches(self) -> None:
        self.ot_cache_path.write_text(
            json.dumps(self.ot_cache, indent=2, sort_keys=True), encoding="utf-8"
        )
        self.string_cache_path.write_text(
            json.dumps(self.string_cache, indent=2, sort_keys=True), encoding="utf-8"
        )

    def _post_graphql(self, query: str, variables: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if requests is None:
            raise RuntimeError("requests is required for Open Targets GraphQL queries.")
        for attempt in range(3):
            try:
                resp = requests.post(
                    OPEN_TARGETS_URL,
                    json={"query": query, "variables": variables},
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    payload = resp.json()
                    if "data" in payload and payload["data"] is not None:
                        return payload["data"]
                if resp.status_code in {429, 500, 502, 503, 504}:
                    time.sleep(1.0 * (2**attempt))
                    continue
                return None
            except Exception:
                time.sleep(0.5 * (2**attempt))
        return None

    def _map_uniprot_to_ensembl(self, uniprot_ids: Sequence[str]) -> Dict[str, str]:
        """Batch-map UniProt accessions to Open Targets Ensembl target IDs."""
        mapping: Dict[str, str] = {}
        query = """
        query MapTargets($terms: [String!]!) {
          mapIds(queryTerms: $terms, entityNames: ["target"]) {
            mappings {
              term
              hits { id entity score }
            }
          }
        }
        """
        batches = _chunked(list(uniprot_ids), 50)

        def run_batch(batch: List[str]) -> Dict[str, str]:
            data = self._post_graphql(query, {"terms": batch})
            out: Dict[str, str] = {}
            for item in ((data or {}).get("mapIds") or {}).get("mappings") or []:
                term = item.get("term")
                hits = item.get("hits") or []
                if term and hits:
                    out[term] = hits[0]["id"]
            return out

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for part in pool.map(run_batch, batches):
                mapping.update(part)
        return mapping

    def _fetch_opentargets_targets(self, uniprot_to_ensembl: Dict[str, str]) -> None:
        """Batch-fetch Scale 3 (pathways), Scale 4 (safety + constraint), Scale 5 (tractability + diseases)."""
        ensg_to_uniprots: Dict[str, List[str]] = {}
        for uid, ensg in uniprot_to_ensembl.items():
            ensg_to_uniprots.setdefault(ensg, []).append(uid)

        query = """
        query FetchTargets($ids: [String!]!) {
          targets(ensemblIds: $ids) {
            id
            approvedSymbol
            approvedName
            pathways { pathway topLevelTerm }
            safetyLiabilities { event }
            tractability { label modality value }
            geneticConstraint { constraintType oe }
            associatedDiseases(page: {index: 0, size: 20}) {
              rows {
                score
                disease { name }
                datatypeScores { id score }
              }
            }
          }
        }
        """
        batches = _chunked(sorted(ensg_to_uniprots.keys()), 25)

        def run_batch(batch: List[str]) -> List[Dict[str, Any]]:
            data = self._post_graphql(query, {"ids": batch})
            return (data or {}).get("targets") or []

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for targets in pool.map(run_batch, batches):
                for tgt in targets:
                    if not tgt:
                        continue
                    ensg = tgt.get("id", "")
                    pathways = tgt.get("pathways") or []
                    top_terms = sorted(
                        {p.get("topLevelTerm", "") for p in pathways if p.get("topLevelTerm")}
                    )
                    pathway_names = sorted({p.get("pathway", "") for p in pathways if p.get("pathway")})
                    safety_events = sorted(
                        {s.get("event", "") for s in (tgt.get("safetyLiabilities") or []) if s.get("event")}
                    )

                    sm_tract = 0.0
                    ab_tract = 0.0
                    for tr in tgt.get("tractability") or []:
                        if not tr.get("value"):
                            continue
                        mod = (tr.get("modality") or "").upper()
                        label = (tr.get("label") or "").lower()
                        score = 1.0 if "approved" in label or "clinical" in label else 0.6
                        if mod == "SM":
                            sm_tract = max(sm_tract, score)
                        elif mod == "AB":
                            ab_tract = max(ab_tract, score)

                    lof_oe: Optional[float] = None
                    for gc in tgt.get("geneticConstraint") or []:
                        if (gc.get("constraintType") or "").lower() == "lof" and gc.get("oe") is not None:
                            lof_oe = float(gc["oe"])
                            break

                    assoc_rows = ((tgt.get("associatedDiseases") or {}).get("rows")) or []
                    record = {
                        "ensembl_id": ensg,
                        "approved_symbol": tgt.get("approvedSymbol") or "",
                        "approved_name": tgt.get("approvedName") or "",
                        "pathway_count": len(pathway_names),
                        "top_level_pathways": top_terms[:6],
                        "sample_pathways": pathway_names[:8],
                        "safety_liability_count": len(safety_events),
                        "safety_events": safety_events[:6],
                        "sm_tractability": sm_tract,
                        "ab_tractability": ab_tract,
                        "lof_oe": lof_oe,
                        "associated_diseases": assoc_rows,
                    }
                    for uid in ensg_to_uniprots.get(ensg, []):
                        self.ot_cache[uid] = record

    def _fetch_string_ppi(self, uniprot_ids: Sequence[str]) -> None:
        """Batch-fetch STRING DB human PPI partner counts & mean scores (Scale 3)."""
        if requests is None:
            return
        missing = sorted({u for u in uniprot_ids if u and u not in self.string_cache})
        if not missing:
            return
        batches = _chunked(missing, 40)

        def run_batch(batch: List[str]) -> Dict[str, Dict[str, Any]]:
            out = {uid: {"ppi_degree": 0, "mean_ppi_score": 0.0} for uid in batch}
            try:
                resp = requests.post(
                    STRING_API_URL,
                    data={
                        "identifiers": "\r".join(batch),
                        "species": 9606,
                        "limit": 25,
                        "caller_identity": "murshid804",
                    },
                    timeout=self.timeout,
                )
                if resp.status_code != 200:
                    return out
                rows = resp.json()
                if not isinstance(rows, list):
                    return out
                # Map queried STRING entries back by preferredName or stringId substring
                scores_by_name: Dict[str, List[float]] = {}
                for edge in rows:
                    s = float(edge.get("score") or 0.0)
                    for key in ("preferredName_A", "preferredName_B"):
                        nm = (edge.get(key) or "").upper()
                        if nm:
                            scores_by_name.setdefault(nm, []).append(s)

                # Attach via Open Targets approved_symbol when available
                for uid in batch:
                    sym = (self.ot_cache.get(uid, {}).get("approved_symbol") or "").upper()
                    vals = scores_by_name.get(sym) or scores_by_name.get(uid.upper()) or []
                    if vals:
                        out[uid] = {
                            "ppi_degree": len(vals),
                            "mean_ppi_score": round(sum(vals) / len(vals), 4),
                        }
            except Exception:
                pass
            return out

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for part in pool.map(run_batch, batches):
                self.string_cache.update(part)

    def prefetch_for_uniprot_ids(
        self,
        uniprot_ids: Sequence[str],
        offline: bool = False,
        verbose: bool = True,
    ) -> None:
        if offline:
            return
        uncached_ot = sorted({u for u in uniprot_ids if u and u not in self.ot_cache})
        if uncached_ot:
            if verbose:
                print(f"Open Targets bulk lookup for {len(uncached_ot):,} UniProt targets...")
            u2e = self._map_uniprot_to_ensembl(uncached_ot)
            if verbose:
                print(f"Mapped {len(u2e):,}/{len(uncached_ot):,} UniProt IDs to Ensembl IDs")
            if u2e:
                self._fetch_opentargets_targets(u2e)
            for uid in uncached_ot:
                self.ot_cache.setdefault(uid, {})

        uncached_str = sorted({u for u in uniprot_ids if u and u not in self.string_cache})
        if uncached_str:
            if verbose:
                print(f"STRING DB PPI bulk lookup for {len(uncached_str):,} UniProt targets...")
            self._fetch_string_ppi(uncached_str)

        self.save_caches()

    def build_trial_multiscale_record(
        self,
        nctid: str,
        diseases_text: str,
        protein_targets: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Aggregate Scales 3, 4, and 5 for a single clinical trial."""
        uids = [t.get("uniprot_id", "") for t in protein_targets if t.get("uniprot_id")]
        ot_recs = [self.ot_cache.get(u) or {} for u in uids if self.ot_cache.get(u)]
        str_recs = [self.string_cache.get(u) or {} for u in uids if self.string_cache.get(u)]

        if not ot_recs and not str_recs:
            return {
                "nctid": nctid,
                "has_multiscale": False,
                "features": [0.0] * len(MULTISCALE_FEATURE_NAMES),
                "feature_names": MULTISCALE_FEATURE_NAMES,
                "dossier": {
                    "scale3_pathways": [],
                    "scale3_ppi_degree": 0,
                    "scale4_safety_liabilities": [],
                    "scale4_lof_oe": None,
                    "scale5_sm_tractability": 0.0,
                    "scale5_ab_tractability": 0.0,
                    "scale5_genetic_disease_match": 0.0,
                    "scale5_matched_disease": "",
                },
            }

        # Scale 3: pathways + STRING PPI hubness
        pathway_counts = [int(r.get("pathway_count") or 0) for r in ot_recs]
        avg_pathways = sum(pathway_counts) / max(len(pathway_counts), 1)
        all_top_pathways = sorted(
            {p for r in ot_recs for p in (r.get("top_level_pathways") or [])}
        )[:6]

        ppi_degrees = [int(r.get("ppi_degree") or 0) for r in str_recs]
        ppi_scores = [float(r.get("mean_ppi_score") or 0.0) for r in str_recs if r.get("ppi_degree")]
        avg_ppi_deg = sum(ppi_degrees) / max(len(ppi_degrees), 1)
        avg_ppi_score = sum(ppi_scores) / max(len(ppi_scores), 1) if ppi_scores else 0.0

        # Scale 4: safety liabilities + gnomAD LoF intolerance (lower oe => higher essentiality/intolerance)
        safety_counts = [int(r.get("safety_liability_count") or 0) for r in ot_recs]
        max_safety = max(safety_counts) if safety_counts else 0
        all_safety_events = sorted(
            {ev for r in ot_recs for ev in (r.get("safety_events") or [])}
        )[:6]
        oes = [float(r["lof_oe"]) for r in ot_recs if r.get("lof_oe") is not None]
        min_oe = min(oes) if oes else None
        # Convert oe (typically 0.05..1.5) to intolerance in [0, 1] where 1.0 = highly constrained/essential
        lof_intolerance = max(0.0, min(1.0, 1.0 - min_oe)) if min_oe is not None else 0.0

        # Scale 5: tractability + target-disease genetic match
        sm_tract = max((float(r.get("sm_tractability") or 0.0) for r in ot_recs), default=0.0)
        ab_tract = max((float(r.get("ab_tractability") or 0.0) for r in ot_recs), default=0.0)

        best_overall = 0.0
        best_genetic = 0.0
        best_dis = ""
        for r in ot_recs:
            ov, gen, dname = match_target_disease_scores(
                diseases_text, r.get("associated_diseases") or []
            )
            if (gen, ov) > (best_genetic, best_overall):
                best_genetic, best_overall, best_dis = gen, ov, dname

        features = [
            round(math.log1p(avg_pathways) / math.log1p(50.0), 4),
            round(math.log1p(avg_ppi_deg) / math.log1p(30.0), 4),
            round(avg_ppi_score, 4),
            round(math.log1p(max_safety) / math.log1p(15.0), 4),
            round(lof_intolerance, 4),
            round(sm_tract, 4),
            round(ab_tract, 4),
            round(best_genetic, 4),
        ]

        return {
            "nctid": nctid,
            "has_multiscale": True,
            "features": features,
            "feature_names": MULTISCALE_FEATURE_NAMES,
            "dossier": {
                "scale3_pathways": all_top_pathways,
                "scale3_pathway_count": round(avg_pathways, 1),
                "scale3_ppi_degree": round(avg_ppi_deg, 1),
                "scale3_mean_ppi_score": round(avg_ppi_score, 3),
                "scale4_safety_liability_count": max_safety,
                "scale4_safety_liabilities": all_safety_events,
                "scale4_lof_oe": None if min_oe is None else round(min_oe, 3),
                "scale5_sm_tractability": round(sm_tract, 2),
                "scale5_ab_tractability": round(ab_tract, 2),
                "scale5_overall_disease_match": round(best_overall, 3),
                "scale5_genetic_disease_match": round(best_genetic, 3),
                "scale5_matched_disease": best_dis,
            },
        }
