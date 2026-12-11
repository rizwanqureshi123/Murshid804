"""Granular Oncology (Cancer) & Clinical-Operational Subgroup Analysis for Murshid804.

Provides reproducible stratification across:
  1. Oncology Subtypes (Solid vs. Hematologic; Lung, Breast, GI, Hematologic, GU, Gyn, Melanoma/Skin, CNS)
  2. Regimen Complexity (Monotherapy vs. Combination Therapy — overall & within Oncology)
  3. Sponsor Class (Industry vs. Academic / NIH / Cooperative Group)
  4. Biological Grounding Subgroups (Mapped vs. Unmapped Protein Targets;
     High vs. Low Organ Safety Liabilities; Genetically Supported vs. Unsupported Targets)
  5. Oncology-Specific Confidence-Gated Clinical Triage Curves
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from murshid804.evaluation import compute_binary_metrics_pure, compute_triage_curve
from murshid804.protein_mapping import parse_list_field
from murshid804.stats_and_plots import (
    classify_therapeutic_area,
    delong_roc_test,
    prevalence_normalized_pr_auc,
)


_ICD_RE = re.compile(r"([A-Z])(\d{2})")


_HEME_RE = re.compile(
    r"\b(leukemia|leukaemia|lymphoma|myeloma|myelodysplastic|myeloproliferative|"
    r"mds|aml|cml|cll|hodgkin|hematologic|haematologic|waldenstrom|acute lymphoblastic)\b",
    re.IGNORECASE,
)


def classify_cancer_subtype(raw_icdcodes: str, raw_diseases: str = "") -> Tuple[str, str]:
    """Classify an oncology trial into (organ_subtype, broad_class: 'Solid Tumor' | 'Hematologic' | 'Non-Oncology')."""
    if classify_therapeutic_area(raw_icdcodes, raw_diseases) != "Oncology":
        return "Non-Oncology", "Non-Oncology"

    txt = (raw_diseases or "").lower()
    codes = [(m.group(1), int(m.group(2))) for m in _ICD_RE.finditer((raw_icdcodes or "").upper())]
    c_nums = [num for letter, num in codes if letter == "C"]

    # 1. Hematologic malignancies (C81-C96 or explicit word-boundary keywords)
    if any(81 <= n <= 96 for n in c_nums) or _HEME_RE.search(txt):
        return "Hematologic (Leukemia/Lymphoma/Myeloma)", "Hematologic"

    # 2. Lung & Thoracic (C30-C39)
    if any(30 <= n <= 39 for n in c_nums) or any(
        k in txt for k in ("lung", "nsclc", "sclc", "mesothelioma", "bronch", "thoracic")
    ):
        return "Lung / Thoracic", "Solid Tumor"

    # 3. Breast (C50)
    if any(n == 50 for n in c_nums) or "breast" in txt or "tnbc" in txt or "her2" in txt:
        return "Breast", "Solid Tumor"

    # 4. Gastrointestinal / Hepatobiliary / Pancreatic (C15-C26)
    if any(15 <= n <= 26 for n in c_nums) or any(
        k in txt
        for k in (
            "colorectal", "colon", "rectal", "gastric", "stomach", "esophag", "oesophag",
            "pancrea", "hepatocellular", "liver", "biliary", "cholangiocarcinoma", "gastrointestinal",
        )
    ):
        return "GI / Hepatobiliary / Pancreatic", "Solid Tumor"

    # 5. Genitourinary (C60-C68)
    if any(60 <= n <= 68 for n in c_nums) or any(
        k in txt for k in ("prostate", "renal", "kidney", "bladder", "urothelial", "testicular")
    ):
        return "Genitourinary (Prostate/Renal/Bladder)", "Solid Tumor"

    # 6. Gynecologic (C51-C58)
    if any(51 <= n <= 58 for n in c_nums) or any(
        k in txt for k in ("ovarian", "cervical", "endometrial", "uterine", "fallopian", "gynecologic")
    ):
        return "Gynecologic (Ovarian/Endometrial)", "Solid Tumor"

    # 7. Melanoma / Skin (C43-C44)
    if any(43 <= n <= 44 for n in c_nums) or any(
        k in txt for k in ("melanoma", "basal cell", "merkel", "cutaneous")
    ):
        return "Melanoma / Skin", "Solid Tumor"

    # 8. CNS / Brain (C70-C72)
    if any(70 <= n <= 72 for n in c_nums) or any(
        k in txt for k in ("glioblastoma", "glioma", "astrocytoma", "brain", "medulloblastoma", "meningioma")
    ):
        return "CNS / Brain (Glioma/GBM)", "Solid Tumor"

    # 9. Head & Neck / Sarcoma / Other Solid
    if any(0 <= n <= 14 for n in c_nums) or "head and neck" in txt or "squamous cell" in txt:
        return "Head & Neck", "Solid Tumor"

    return "Other / Pan-Solid Tumors", "Solid Tumor"


def evaluate_group_dict(
    groups: Dict[str, List[Tuple[int, float, Optional[float]]]],
    min_n: int = 12,
) -> Dict[str, Dict[str, Any]]:
    """Compute ROC-AUC, PR-AUC, nPR-AUC, Brier, ECE, and optional paired DeLong vs baseline per subgroup."""
    out: Dict[str, Dict[str, Any]] = {}
    for name, items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(items) < min_n:
            continue
        ys = [x[0] for x in items]
        ps = [x[1] for x in items]
        if len(set(ys)) < 2:
            continue
        m = compute_binary_metrics_pure(ys, ps)
        prev = sum(ys) / len(ys)
        entry: Dict[str, Any] = {
            "n": len(ys),
            "positives": int(sum(ys)),
            "prevalence": round(prev, 4),
            "roc_auc": round(m["roc_auc"], 4),
            "pr_auc": round(m["pr_auc"], 4),
            "npr_auc": round(prevalence_normalized_pr_auc(m["pr_auc"], prev), 4),
            "f1_at_0_5": round(m["f1_at_0_5"], 4),
            "brier_score": round(m["brier_score"], 4),
            "ece": round(m["ece"], 4),
        }
        base_ps = [x[2] for x in items]
        if all(bp is not None for bp in base_ps):
            dl = delong_roc_test(ys, [float(bp) for bp in base_ps], ps)
            entry["baseline_roc_auc"] = dl["auc_a"]
            entry["delta_roc_vs_baseline"] = dl["delta_auc"]
            entry["delong_p_vs_baseline"] = dl["p_value"]
            entry["delong_sig"] = dl["significance"]
        out[name] = entry
    return out


def run_comprehensive_subgroup_audit(
    rows: Sequence[Dict[str, str]],
    probs: Sequence[float],
    baseline_probs: Optional[Sequence[Optional[float]]] = None,
    protein_meta: Optional[Dict[str, Any]] = None,
    multiscale_data: Optional[Dict[str, Any]] = None,
    protocol_cache: Optional[Dict[str, Any]] = None,
    min_n: int = 12,
) -> Dict[str, Any]:
    """Run Oncology deep-dive + clinical/operational + mechanistic biological subgroup analyses."""
    pmeta = protein_meta or {}
    mdata = multiscale_data or {}
    pcache = protocol_cache or {}
    bprobs: List[Optional[float]] = (
        list(baseline_probs) if baseline_probs is not None else [None] * len(rows)
    )

    cancer_subtypes: Dict[str, List[Tuple[int, float, Optional[float]]]] = {}
    cancer_broad: Dict[str, List[Tuple[int, float, Optional[float]]]] = {}
    regimen_all: Dict[str, List[Tuple[int, float, Optional[float]]]] = {}
    regimen_oncology: Dict[str, List[Tuple[int, float, Optional[float]]]] = {}
    sponsor_all: Dict[str, List[Tuple[int, float, Optional[float]]]] = {}
    sponsor_oncology: Dict[str, List[Tuple[int, float, Optional[float]]]] = {}
    target_mapped: Dict[str, List[Tuple[int, float, Optional[float]]]] = {}
    safety_strata: Dict[str, List[Tuple[int, float, Optional[float]]]] = {}
    genetic_strata: Dict[str, List[Tuple[int, float, Optional[float]]]] = {}

    onc_ys: List[int] = []
    onc_ps: List[float] = []

    for row, p, bp in zip(rows, probs, bprobs):
        lbl_str = str(row.get("label", "")).strip()
        if lbl_str not in {"0", "1"}:
            continue
        y = int(lbl_str)
        pf = float(p)
        bpf = float(bp) if bp is not None else None
        nid = row.get("nctid", "")
        tup = (y, pf, bpf)

        subtype, broad = classify_cancer_subtype(row.get("icdcodes", ""), row.get("diseases", ""))
        is_onc = broad != "Non-Oncology"
        if is_onc:
            cancer_subtypes.setdefault(subtype, []).append(tup)
            cancer_broad.setdefault(broad, []).append(tup)
            onc_ys.append(y)
            onc_ps.append(pf)

        drugs = parse_list_field(row.get("drugs", ""))
        reg_lbl = "Combination (>=2 drugs)" if len(drugs) >= 2 else "Monotherapy (1 drug)"
        regimen_all.setdefault(reg_lbl, []).append(tup)
        if is_onc:
            regimen_oncology.setdefault(reg_lbl, []).append(tup)

        prec = pcache.get(nid) or {}
        sclass = str(prec.get("sponsor_class") or "").upper()
        if sclass == "INDUSTRY":
            sp_lbl = "Industry Sponsor"
        elif sclass in {"NIH", "FED", "OTHER", "NETWORK", "OTHER_GOV"}:
            sp_lbl = "Academic / NIH / Network"
        else:
            sp_lbl = "Sponsor Unknown"
        if sp_lbl != "Sponsor Unknown":
            sponsor_all.setdefault(sp_lbl, []).append(tup)
            if is_onc:
                sponsor_oncology.setdefault(sp_lbl, []).append(tup)

        has_tgt = bool(pmeta.get(nid))
        target_mapped.setdefault(
            "Mapped Protein Target (Scale 2)" if has_tgt else "Unmapped Target", []
        ).append(tup)

        dos = (mdata.get(nid) or {}).get("dossier") or {}
        if has_tgt and dos:
            n_saf = int(dos.get("scale4_safety_liability_count") or 0)
            if n_saf == 0:
                saf_lbl = "0 Safety Liabilities"
            elif n_saf <= 4:
                saf_lbl = "1–4 Safety Liabilities"
            else:
                saf_lbl = ">=5 Safety Liabilities (High)"
            safety_strata.setdefault(saf_lbl, []).append(tup)

            gmatch = float(dos.get("scale5_genetic_disease_match") or 0.0)
            gen_lbl = "Genetically Supported (match >= 0.50)" if gmatch >= 0.50 else "Low/No Genetic Support (< 0.50)"
            genetic_strata.setdefault(gen_lbl, []).append(tup)

    onc_triage = (
        compute_triage_curve(onc_ys, onc_ps, [abs(p - 0.5) * 2.0 for p in onc_ps])
        if len(onc_ys) >= 10
        else []
    )
    onc_overall = compute_binary_metrics_pure(onc_ys, onc_ps) if len(set(onc_ys)) > 1 else {}

    return {
        "oncology_overall": {
            "n": len(onc_ys),
            "prevalence": round(sum(onc_ys) / max(len(onc_ys), 1), 4),
            "metrics": {k: round(v, 4) for k, v in onc_overall.items()},
        },
        "oncology_broad_class": evaluate_group_dict(cancer_broad, min_n=min_n),
        "oncology_subtypes": evaluate_group_dict(cancer_subtypes, min_n=min_n),
        "oncology_triage_curve": onc_triage,
        "regimen_all": evaluate_group_dict(regimen_all, min_n=min_n),
        "regimen_oncology": evaluate_group_dict(regimen_oncology, min_n=min_n),
        "sponsor_all": evaluate_group_dict(sponsor_all, min_n=min_n),
        "sponsor_oncology": evaluate_group_dict(sponsor_oncology, min_n=min_n),
        "target_mapping": evaluate_group_dict(target_mapped, min_n=min_n),
        "organ_safety_strata": evaluate_group_dict(safety_strata, min_n=min_n),
        "genetic_support_strata": evaluate_group_dict(genetic_strata, min_n=min_n),
    }


def compute_decision_curve(
    labels: Sequence[int],
    probs: Sequence[float],
    thresholds: Optional[Sequence[float]] = None,
) -> List[Dict[str, float]]:
    """Compute Vickers & Elkin (2006) Decision Curve Analysis (DCA) net benefit.

    Net Benefit at threshold probability p_t:
        NB(p_t) = TP / N - (FP / N) * (p_t / (1 - p_t))
    Also computes Treat-All net benefit, Treat-None (0.0), and net futile trials
    avoided per 100 screened trials relative to an Advance-All baseline.
    """
    n = len(labels)
    if n == 0:
        return []
    if thresholds is None:
        thresholds = [round(0.10 + 0.05 * i, 2) for i in range(17)]  # 0.10 .. 0.90

    prev = sum(int(y) for y in labels) / n
    out: List[Dict[str, float]] = []
    for pt in thresholds:
        if not (0.0 < pt < 1.0):
            continue
        odds = pt / (1.0 - pt)
        tp = sum(1 for y, p in zip(labels, probs) if p >= pt and int(y) == 1)
        fp = sum(1 for y, p in zip(labels, probs) if p >= pt and int(y) == 0)
        nb_model = (tp / n) - (fp / n) * odds
        nb_all = prev - (1.0 - prev) * odds
        # Net futile trials avoided per 100 screened vs Advance All
        net_avoided_100 = 100.0 * (nb_model - nb_all) / max(odds, 1e-9)
        out.append(
            {
                "threshold": round(float(pt), 3),
                "net_benefit_model": round(float(nb_model), 5),
                "net_benefit_all": round(float(nb_all), 5),
                "net_benefit_none": 0.0,
                "delta_vs_all": round(float(nb_model - nb_all), 5),
                "delta_vs_best_default": round(float(nb_model - max(nb_all, 0.0)), 5),
                "net_futile_avoided_per_100": round(float(net_avoided_100), 2),
            }
        )
    return out


def extract_protocol_design_groups(rec: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """Classify a strictly pre-start CT.gov v2 protocol record into clinical trial design strata."""
    if not rec:
        return {
            "allocation": None,
            "masking": None,
            "control_arm": None,
            "geography": None,
        }
    alloc = str(rec.get("allocation") or "").upper()
    if alloc == "RANDOMIZED":
        alloc_lbl: Optional[str] = "Randomized (RCT)"
    elif alloc in {"NON_RANDOMIZED", "NA"} or str(rec.get("intervention_model") or "").upper() == "SINGLE_GROUP":
        alloc_lbl = "Non-Randomized / Single-Arm"
    else:
        alloc_lbl = None

    mask = str(rec.get("masking") or "").upper()
    if mask in {"SINGLE", "DOUBLE", "TRIPLE", "QUADRUPLE"}:
        mask_lbl: Optional[str] = "Blinded (Single–Quadruple)"
    elif mask == "NONE":
        mask_lbl = "Open-Label"
    else:
        mask_lbl = None

    ctrl_lbl: Optional[str] = (
        "Controlled Arm" if rec.get("has_control_arm") else "Uncontrolled / Single-Arm"
    ) if "has_control_arm" in rec else None

    nc = int(rec.get("num_countries") or 0)
    geo_lbl: Optional[str] = (
        "Multinational (>=2 countries)" if nc >= 2 else ("Single-Country (1 country)" if nc == 1 else None)
    )
    return {
        "allocation": alloc_lbl,
        "masking": mask_lbl,
        "control_arm": ctrl_lbl,
        "geography": geo_lbl,
    }


def _extract_uniprot_set(pmeta: Dict[str, Any], nctid: str) -> set[str]:
    v = pmeta.get(nctid)
    if isinstance(v, dict):
        return {str(u) for u in (v.get("uniprot_ids") or []) if u}
    if isinstance(v, list):
        return {
            str(x.get("uniprot_id") or x.get("accession"))
            for x in v
            if isinstance(x, dict) and (x.get("uniprot_id") or x.get("accession"))
        }
    return set()


def run_cold_start_and_protocol_audit(
    rows: Sequence[Dict[str, str]],
    probs: Sequence[float],
    seen_smiles: set[str],
    seen_targets: set[str],
    protein_meta: Optional[Dict[str, Any]] = None,
    protocol_cache: Optional[Dict[str, Any]] = None,
    baseline_probs: Optional[Sequence[Optional[float]]] = None,
    min_n: int = 12,
) -> Dict[str, Any]:
    """Run strict cold-start novel drug/target stratification and within-protocol design audit."""
    pmeta = protein_meta or {}
    pcache = protocol_cache or {}

    drug_novelty: Dict[str, List[Tuple[int, float, Optional[float]]]] = {}
    target_novelty: Dict[str, List[Tuple[int, float, Optional[float]]]] = {}
    proto_alloc: Dict[str, List[Tuple[int, float, Optional[float]]]] = {}
    proto_mask: Dict[str, List[Tuple[int, float, Optional[float]]]] = {}
    proto_ctrl: Dict[str, List[Tuple[int, float, Optional[float]]]] = {}
    proto_geo: Dict[str, List[Tuple[int, float, Optional[float]]]] = {}

    for idx, row in enumerate(rows):
        nid = row["nctid"]
        y = int(float(row["label"]))
        pf = float(probs[idx])
        bpf = float(baseline_probs[idx]) if (baseline_probs is not None and baseline_probs[idx] is not None) else None
        tup = (y, pf, bpf)

        sm_set = set(parse_list_field(row.get("smiless", "")))
        if sm_set & seen_smiles:
            drug_novelty.setdefault("Seen Drug (>=1 SMILES in pre-2014)", []).append(tup)
        else:
            drug_novelty.setdefault("Strictly Unseen Drug (0 SMILES overlap)", []).append(tup)

        tg_set = _extract_uniprot_set(pmeta, nid)
        if tg_set:
            if tg_set & seen_targets:
                target_novelty.setdefault("Seen Target (>=1 UniProt in pre-2014)", []).append(tup)
            else:
                target_novelty.setdefault("Strictly Unseen Target (0 UniProt overlap)", []).append(tup)

        pg = extract_protocol_design_groups(pcache.get(nid) or {})
        if pg["allocation"]:
            proto_alloc.setdefault(pg["allocation"], []).append(tup)
        if pg["masking"]:
            proto_mask.setdefault(pg["masking"], []).append(tup)
        if pg["control_arm"]:
            proto_ctrl.setdefault(pg["control_arm"], []).append(tup)
        if pg["geography"]:
            proto_geo.setdefault(pg["geography"], []).append(tup)

    return {
        "drug_novelty": evaluate_group_dict(drug_novelty, min_n=min_n),
        "target_novelty": evaluate_group_dict(target_novelty, min_n=min_n),
        "protocol_allocation": evaluate_group_dict(proto_alloc, min_n=min_n),
        "protocol_masking": evaluate_group_dict(proto_mask, min_n=min_n),
        "protocol_control_arm": evaluate_group_dict(proto_ctrl, min_n=min_n),
        "protocol_geography": evaluate_group_dict(proto_geo, min_n=min_n),
    }

