"""Nature-grade statistical testing, subgroup stratification, and case-study extraction.

Implements:
  - Fast exact paired DeLong test for ROC-AUC differences (Sun & Xu 2014 midrank algorithm)
  - Paired bootstrap 95% CIs for delta PR-AUC, delta ROC-AUC, and delta Brier score
  - Prevalence-normalized PR-AUC: (PR-AUC - pi) / (1 - pi)
  - Therapeutic Area (ICD-10 chapter + condition fallback) subgroup performance audit
  - Automated retrospective clinical case-study extractor for manuscript tables
"""

from __future__ import annotations

import math
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from murshid804.evaluation import compute_binary_metrics_pure

_ICD_PREFIX_RE = re.compile(r"\b([A-Z]\d{2})\b")


def _normal_two_sided_pvalue(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def significance_stars(p_value: float) -> str:
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def prevalence_normalized_pr_auc(pr_auc: float, prevalence: float) -> float:
    """Compute prevalence-normalized PR-AUC in [−inf, 1], where 0 = random and 1 = perfect."""
    if prevalence >= 1.0 - 1e-12:
        return 0.0
    return (pr_auc - prevalence) / (1.0 - prevalence)


def _compute_midrank(values: Sequence[float]) -> List[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    midranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)  # 1-indexed midrank
        for k in range(i, j):
            midranks[indexed[k][0]] = avg_rank
        i = j
    return midranks


def _fast_delong_components(y_true: Sequence[int], scores: Sequence[float]) -> Tuple[float, List[float], List[float]]:
    """Compute DeLong AUC and structural placement components V10 (pos) and V01 (neg)."""
    pos_scores = [float(s) for y, s in zip(y_true, scores) if y == 1]
    neg_scores = [float(s) for y, s in zip(y_true, scores) if y == 0]
    m = len(pos_scores)
    n = len(neg_scores)
    if m == 0 or n == 0:
        return 0.5, [], []

    tx = _compute_midrank(pos_scores)
    ty = _compute_midrank(neg_scores)
    tz = _compute_midrank(pos_scores + neg_scores)

    v10 = [(tz[i] - tx[i]) / n for i in range(m)]
    v01 = [1.0 - (tz[m + j] - ty[j]) / m for j in range(n)]
    auc = sum(v10) / m
    return auc, v10, v01


def _sample_cov(a: Sequence[float], b: Sequence[float]) -> float:
    k = len(a)
    if k <= 1:
        return 0.0
    ma = sum(a) / k
    mb = sum(b) / k
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (k - 1)


def delong_roc_test(
    y_true: Sequence[int],
    probs_a: Sequence[float],
    probs_b: Sequence[float],
) -> Dict[str, Any]:
    """Exact two-sided paired DeLong test comparing ROC-AUC(probs_b) vs ROC-AUC(probs_a).

    Positive `delta_auc` means model B outperforms baseline model A.
    """
    auc_a, v10_a, v01_a = _fast_delong_components(y_true, probs_a)
    auc_b, v10_b, v01_b = _fast_delong_components(y_true, probs_b)
    m = len(v10_a)
    n = len(v01_a)
    if m <= 1 or n <= 1:
        return {
            "auc_a": round(auc_a, 4),
            "auc_b": round(auc_b, 4),
            "delta_auc": round(auc_b - auc_a, 4),
            "se_diff": 0.0,
            "z_score": 0.0,
            "p_value": 1.0,
            "significance": "ns",
            "ci_95": [round(auc_b - auc_a, 4), round(auc_b - auc_a, 4)],
        }

    s10_aa = _sample_cov(v10_a, v10_a)
    s10_bb = _sample_cov(v10_b, v10_b)
    s10_ab = _sample_cov(v10_a, v10_b)

    s01_aa = _sample_cov(v01_a, v01_a)
    s01_bb = _sample_cov(v01_b, v01_b)
    s01_ab = _sample_cov(v01_a, v01_b)

    var_diff = (s10_aa + s10_bb - 2.0 * s10_ab) / m + (s01_aa + s01_bb - 2.0 * s01_ab) / n
    var_diff = max(var_diff, 0.0)
    se = math.sqrt(var_diff)
    delta = auc_b - auc_a
    if se <= 1e-12:
        z = 0.0
        p_val = 1.0
    else:
        z = delta / se
        p_val = _normal_two_sided_pvalue(z)

    return {
        "auc_a": round(auc_a, 4),
        "auc_b": round(auc_b, 4),
        "delta_auc": round(delta, 4),
        "se_diff": round(se, 5),
        "z_score": round(z, 4),
        "p_value": float(f"{p_val:.4g}"),
        "significance": significance_stars(p_val),
        "ci_95": [round(delta - 1.96 * se, 4), round(delta + 1.96 * se, 4)],
    }


def paired_bootstrap_delta(
    y_true: Sequence[int],
    probs_a: Sequence[float],
    probs_b: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap 95% CIs for delta (B - A) in PR-AUC, ROC-AUC, and Brier score."""
    n = len(y_true)
    if n == 0:
        return {}
    rng = random.Random(seed)
    obs_a = compute_binary_metrics_pure(y_true, probs_a)
    obs_b = compute_binary_metrics_pure(y_true, probs_b)

    deltas: Dict[str, List[float]] = {"pr_auc": [], "roc_auc": [], "brier_score": []}
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        yb = [y_true[i] for i in idxs]
        if len(set(yb)) < 2:
            continue
        ma = compute_binary_metrics_pure(yb, [probs_a[i] for i in idxs])
        mb = compute_binary_metrics_pure(yb, [probs_b[i] for i in idxs])
        for k in deltas:
            deltas[k].append(mb[k] - ma[k])

    out: Dict[str, Any] = {}
    for k, vals in deltas.items():
        if not vals:
            continue
        vals_sorted = sorted(vals)
        lo = vals_sorted[int(0.025 * len(vals_sorted))]
        hi = vals_sorted[min(int(0.975 * len(vals_sorted)), len(vals_sorted) - 1)]
        p_pos = sum(1 for v in vals if v <= 0.0) / len(vals)
        p_neg = sum(1 for v in vals if v >= 0.0) / len(vals)
        p_two = min(1.0, 2.0 * min(p_pos, p_neg))
        out[k] = {
            "obs_a": round(obs_a[k], 4),
            "obs_b": round(obs_b[k], 4),
            "delta": round(obs_b[k] - obs_a[k], 4),
            "ci_95": [round(lo, 4), round(hi, 4)],
            "p_boot": float(f"{p_two:.4g}"),
        }
    return out


def classify_therapeutic_area(icdcodes_raw: str, diseases_raw: str = "") -> str:
    """Assign a trial to one of 6 standard pharmaceutical Therapeutic Areas."""
    prefixes = _ICD_PREFIX_RE.findall((icdcodes_raw or "").upper())
    for p in prefixes:
        ch = p[0]
        num = int(p[1:3])
        if ch == "C" or (ch == "D" and num <= 49):
            return "Oncology"
        if ch == "G" or ch == "F":
            return "Neurology / CNS"
        if ch == "I":
            return "Cardiovascular"
        if ch == "E":
            return "Metabolic / Endocrine"
        if ch in {"A", "B", "J", "M", "K"}:
            return "Infectious / Immune"

    low = (diseases_raw or "").lower()
    if any(k in low for k in ("cancer", "carcinoma", "leukemia", "lymphoma", "melanoma", "myeloma", "sarcoma", "tumor", "glioma")):
        return "Oncology"
    if any(k in low for k in ("alzheimer", "parkinson", "epilep", "depress", "schizo", "migraine", "neuro", "sclerosis", "stroke", "pain")):
        return "Neurology / CNS"
    if any(k in low for k in ("heart", "cardiac", "hypertension", "coronary", "atrial", "vascular", "thromb", "heart failure")):
        return "Cardiovascular"
    if any(k in low for k in ("diabetes", "obesity", "metabolic", "thyroid", "lipid", "cholesterol", "nash")):
        return "Metabolic / Endocrine"
    if any(k in low for k in ("hiv", "hepatitis", "covid", "infection", "arthritis", "lupus", "asthma", "psoriasis", "crohn", "colitis", "sepsis")):
        return "Infectious / Immune"
    return "Other / Rare"


def evaluate_therapeutic_area_subgroups(
    rows: Sequence[Dict[str, str]],
    probs: Sequence[float],
    min_n: int = 15,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate PR-AUC, nPR-AUC, ROC-AUC, and Brier stratified by Therapeutic Area."""
    buckets: Dict[str, Tuple[List[int], List[float]]] = {}
    for row, p in zip(rows, probs):
        lbl_str = str(row.get("label", "")).strip()
        if lbl_str not in {"0", "1"}:
            continue
        ta = classify_therapeutic_area(row.get("icdcodes", ""), row.get("diseases", ""))
        ys, ps = buckets.setdefault(ta, ([], []))
        ys.append(int(lbl_str))
        ps.append(float(p))

    out: Dict[str, Dict[str, Any]] = {}
    for ta, (ys, ps) in sorted(buckets.items(), key=lambda kv: -len(kv[1][0])):
        if len(ys) < min_n or len(set(ys)) < 2:
            continue
        m = compute_binary_metrics_pure(ys, ps)
        prev = sum(ys) / len(ys)
        out[ta] = {
            "n": len(ys),
            "prevalence": round(prev, 4),
            "pr_auc": round(m["pr_auc"], 4),
            "npr_auc": round(prevalence_normalized_pr_auc(m["pr_auc"], prev), 4),
            "roc_auc": round(m["roc_auc"], 4),
            "brier_score": round(m["brier_score"], 4),
            "ece": round(m["ece"], 4),
        }
    return out


def extract_clinical_case_studies(
    rows: Sequence[Dict[str, str]],
    probs: Sequence[float],
    protein_meta: Dict[str, Any],
    multiscale_data: Dict[str, Any],
    kev_by_nctid: Optional[Dict[str, Dict[str, Any]]] = None,
    top_k: int = 5,
) -> Dict[str, List[Dict[str, Any]]]:
    """Surface top high-confidence biologically grounded True Negative and True Positive case studies."""
    kev_map = kev_by_nctid or {}
    true_neg: List[Dict[str, Any]] = []
    true_pos: List[Dict[str, Any]] = []

    for row, p in zip(rows, probs):
        nid = row.get("nctid", "")
        lbl_str = str(row.get("label", "")).strip()
        if lbl_str not in {"0", "1"}:
            continue
        lbl = int(lbl_str)
        tgts = protein_meta.get(nid) or []
        ms_dos = (multiscale_data.get(nid) or {}).get("dossier") or {}
        if not tgts or not ms_dos:
            continue
        kev_rec = kev_map.get(nid) or {}
        genes = sorted({t.get("gene_symbol", "") for t in tgts if t.get("gene_symbol")})[:4]
        item = {
            "nctid": nid,
            "phase": row.get("phase", ""),
            "label": lbl,
            "predicted_prob": round(float(p), 4),
            "therapeutic_area": classify_therapeutic_area(row.get("icdcodes", ""), row.get("diseases", "")),
            "drugs": row.get("drugs", "")[:120],
            "diseases": row.get("diseases", "")[:120],
            "target_genes": genes,
            "safety_liabilities": ms_dos.get("scale4_safety_liability_count", 0),
            "safety_organs": ms_dos.get("scale4_safety_organs", [])[:3],
            "disease_genetic_match": ms_dos.get("scale5_genetic_disease_match", 0.0),
            "pathway_count": ms_dos.get("scale3_pathway_count", 0),
            "kev_primary_risk": kev_rec.get("primary_risk", ""),
            "kev_decision": kev_rec.get("decision", ""),
            "why_stop": row.get("why_stop", "")[:160],
        }
        if lbl == 0 and float(p) < 0.35:
            true_neg.append(item)
        elif lbl == 1 and float(p) > 0.70:
            true_pos.append(item)

    true_neg.sort(key=lambda x: (x["predicted_prob"], -int(x["safety_liabilities"])))
    true_pos.sort(key=lambda x: (-x["predicted_prob"], -float(x["disease_genetic_match"])))
    return {
        "high_confidence_true_failures": true_neg[:top_k],
        "high_confidence_true_successes": true_pos[:top_k],
    }
