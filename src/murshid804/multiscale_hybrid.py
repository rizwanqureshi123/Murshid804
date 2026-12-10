"""Stage 3A: Multiscale Biological Hybrid Architecture (Scales 1-5 + GBDT + Protein-HINT v2).

Addresses why flat MLP concatenation struggled with sparse tabular biological thresholds
on small Phase I datasets (N=1,044):
  - Extracts strictly leak-free (train-fitted) features across all 5 biological scales:
      * Scale 1 (Molecular): RDKit physicochemical ADMET descriptors (MW, LogP, TPSA, QED,
        HBD/HBA, RotBonds, Fsp3, Rings, Lipinski violations, drug count) + train-only Morgan SVD.
      * Scale 2 (Protein): Train-only ESM-2 SVD + 4 Bayesian target priors.
      * Scale 3 (Pathway/PPI): Reactome pathway count + STRING PPI degree & score.
      * Scale 4 (Organ Safety): Open Targets safety liabilities + gnomAD LoF intolerance.
      * Scale 5 (Genetics & Clinical): Open Targets tractability & target-disease genetic match
        + train-only ICD-10 disease-category prior + PubMedBERT protocol SVD + eligibility complexity.
  - Trains regularized tree-based & linear tabular models (HistGradientBoosting + ExtraTrees + L2 Logistic)
    using only train-split statistics, and fits convex fusion weights with Protein-HINT v2 strictly
    on the validation split (zero test leakage).
"""

from __future__ import annotations

import ast
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from murshid804.protein_hint_v2 import (
    compute_train_target_priors,
    extract_trial_prior_vector,
)
from murshid804.protein_mapping import parse_list_field

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, QED, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
except ImportError:  # pragma: no cover
    Chem = None  # type: ignore


SCALE1_PHYSC_NAMES: List[str] = [
    "s1_num_drugs",
    "s1_mw_mean",
    "s1_mw_max",
    "s1_logp_mean",
    "s1_logp_max",
    "s1_tpsa_mean",
    "s1_qed_mean",
    "s1_qed_min",
    "s1_hbd_mean",
    "s1_hba_mean",
    "s1_rotbonds_mean",
    "s1_fsp3_mean",
    "s1_rings_mean",
    "s1_lipinski_violations_max",
]

SCALE5_CLINICAL_NAMES: List[str] = [
    "s5_icd_train_rate_delta",
    "s5_icd_train_log_freq",
    "s5_num_diseases",
    "s5_inc_lines",
    "s5_exc_lines",
    "s5_criteria_log_chars",
    "s5_inc_exc_ratio",
]


def extract_rdkit_physchem_features(raw_smiles: str) -> List[float]:
    """Compute 14 Scale-1 physicochemical & drug-likeness (QED/Lipinski) descriptors."""
    smiles_list = parse_list_field(raw_smiles)
    num_drugs = float(len(smiles_list))
    if Chem is None or not smiles_list:
        return [num_drugs] + [0.0] * (len(SCALE1_PHYSC_NAMES) - 1)

    mws, logps, tpsas, qeds = [], [], [], []
    hbds, hbas, rots, fsp3s, rings, lipinskis = [], [], [], [], [], []

    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        mw = float(Descriptors.MolWt(mol))
        logp = float(Crippen.MolLogP(mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))
        hbd = float(Lipinski.NumHDonors(mol))
        hba = float(Lipinski.NumHAcceptors(mol))
        rot = float(Lipinski.NumRotatableBonds(mol))
        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
        ring = float(rdMolDescriptors.CalcNumRings(mol))
        try:
            qed_val = float(QED.qed(mol))
        except Exception:
            qed_val = 0.0
        lip_viol = float(int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10))

        mws.append(mw / 500.0)
        logps.append(logp / 5.0)
        tpsas.append(tpsa / 140.0)
        qeds.append(qed_val)
        hbds.append(hbd / 5.0)
        hbas.append(hba / 10.0)
        rots.append(rot / 10.0)
        fsp3s.append(fsp3)
        rings.append(ring / 5.0)
        lipinskis.append(lip_viol / 4.0)

    if not mws:
        return [num_drugs] + [0.0] * (len(SCALE1_PHYSC_NAMES) - 1)

    def _mean(xs: List[float]) -> float:
        return sum(xs) / len(xs)

    return [
        math.log1p(num_drugs),
        _mean(mws),
        max(mws),
        _mean(logps),
        max(logps),
        _mean(tpsas),
        _mean(qeds),
        min(qeds),
        _mean(hbds),
        _mean(hbas),
        _mean(rots),
        _mean(fsp3s),
        _mean(rings),
        max(lipinskis),
    ]


def extract_morgan_fp_mean(raw_smiles: str, n_bits: int = 1024) -> "np.ndarray":
    """Mean 1024-bit Morgan fingerprint across all drugs in a trial."""
    if np is None:
        raise RuntimeError("numpy is required for Morgan fingerprints.")
    smiles_list = parse_list_field(raw_smiles)
    if Chem is None or not smiles_list:
        return np.zeros(n_bits, dtype=np.float32)

    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
            arr = np.zeros((n_bits,), dtype=np.float32)
            DataStructs.ConvertToNumpyArray(fp, arr)
            fps.append(arr)
        except Exception:
            continue
    if not fps:
        return np.zeros(n_bits, dtype=np.float32)
    return np.mean(np.stack(fps, axis=0), axis=0).astype(np.float32)


def extract_icd_prefixes(raw_icdcodes: str) -> List[str]:
    """Extract normalized 3-character ICD-10 category prefixes (e.g., C34, E11, I50)."""
    if not raw_icdcodes:
        return []
    codes = re.findall(r"[A-Z]\d{2}", raw_icdcodes.upper())
    return sorted(set(codes))


def compute_train_icd_priors(
    train_rows: Sequence[Dict[str, str]],
    smoothing_m: float = 10.0,
) -> Dict[str, Any]:
    """Fit leak-free ICD-10 category historical success priors strictly on training rows."""
    n = max(len(train_rows), 1)
    total_successes = sum(int(r["label"]) for r in train_rows)
    global_prior = total_successes / n
    counts: Dict[str, int] = {}
    successes: Dict[str, int] = {}
    for r in train_rows:
        y = int(r["label"])
        for pref in extract_icd_prefixes(r.get("icdcodes", "")):
            counts[pref] = counts.get(pref, 0) + 1
            successes[pref] = successes.get(pref, 0) + y
    return {
        "global_prior": float(global_prior),
        "smoothing_m": float(smoothing_m),
        "n_train": int(len(train_rows)),
        "total_successes": int(total_successes),
        "counts": counts,
        "successes": successes,
    }


def extract_clinical_protocol_features(
    row: Dict[str, str],
    icd_priors: Dict[str, Any],
    exclude_label: Optional[int] = None,
) -> List[float]:
    """Extract 7 Scale-5 disease-prior & eligibility-complexity features.

    When `exclude_label` is provided (0 or 1, used for training rows), applies exact
    leave-one-out (LOO) encoding so training trials never leak their own label into priors.
    """
    prefs = extract_icd_prefixes(row.get("icdcodes", ""))
    gp = float(icd_priors["global_prior"])
    if exclude_label is not None:
        n_train = int(icd_priors.get("n_train", 0))
        tot_s = int(icd_priors.get("total_successes", 0))
        if n_train > 1:
            gp = (tot_s - int(exclude_label)) / (n_train - 1)
    m = float(icd_priors["smoothing_m"])
    counts = icd_priors["counts"]
    successes = icd_priors["successes"]

    if prefs:
        rates = []
        cnts = []
        for p in prefs:
            c = int(counts.get(p, 0))
            s = int(successes.get(p, 0))
            if exclude_label is not None and c > 0:
                c = max(c - 1, 0)
                s = max(s - int(exclude_label), 0)
            rates.append((s + m * gp) / (c + m))
            cnts.append(c)
        avg_rate = sum(rates) / len(rates)
        avg_cnt = sum(cnts) / len(prefs)
    else:
        avg_rate = gp
        avg_cnt = 0.0

    diseases = parse_list_field(row.get("diseases", ""))
    criteria = (row.get("criteria") or "").strip()
    lines = [ln.strip().lower() for ln in criteria.split("\n") if ln.strip()]
    inc_idx = next((i for i, ln in enumerate(lines) if "inclusion" in ln), 0)
    exc_idx = next((i for i, ln in enumerate(lines) if "exclusion" in ln), len(lines))
    if exc_idx > inc_idx:
        n_inc = max(exc_idx - inc_idx, 1)
        n_exc = max(len(lines) - exc_idx, 0)
    else:
        n_inc = len(lines)
        n_exc = 0

    return [
        avg_rate - gp,
        math.log1p(avg_cnt) / math.log1p(100.0),
        math.log1p(len(diseases)),
        math.log1p(n_inc) / math.log1p(30.0),
        math.log1p(n_exc) / math.log1p(30.0),
        math.log1p(len(criteria)) / math.log1p(5000.0),
        float(n_inc) / max(float(n_inc + n_exc), 1.0),
    ]


def aggregate_multiseed_signals(
    signal_dicts: Sequence[Dict[str, Dict[str, Any]]],
    nctids: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    """Average Protein-HINT v2 probabilities & DTI/PK signals across seeds (and compute seed std)."""
    out: Dict[str, Dict[str, float]] = {}
    for nid in nctids:
        probs, raw_probs, dti_cos, pd_cos, deltas, pk_attns = [], [], [], [], [], []
        for sd in signal_dicts:
            rec = sd.get(nid)
            if not rec:
                continue
            probs.append(float(rec.get("prob_calibrated", 0.5)))
            raw_probs.append(float(rec.get("prob_raw", 0.5)))
            dti_cos.append(float(rec.get("cos_dti", 0.0)))
            pd_cos.append(float(rec.get("cos_protein_disease", 0.0)))
            deltas.append(float(rec.get("protein_delta_logit", 0.0)))
            pk_attns.append(float(rec.get("attn_pk_to_final", 0.5)))

        if not probs:
            out[nid] = {
                "gnn_prob_mean": 0.5,
                "gnn_prob_std": 0.0,
                "gnn_raw_mean": 0.5,
                "gnn_dti_cos_mean": 0.0,
                "gnn_pd_cos_mean": 0.0,
                "gnn_delta_logit_mean": 0.0,
                "gnn_pk_attn_mean": 0.5,
            }
            continue

        mean_p = sum(probs) / len(probs)
        var_p = sum((x - mean_p) ** 2 for x in probs) / len(probs)
        out[nid] = {
            "gnn_prob_mean": mean_p,
            "gnn_prob_std": math.sqrt(var_p),
            "gnn_raw_mean": sum(raw_probs) / len(raw_probs),
            "gnn_dti_cos_mean": sum(dti_cos) / len(dti_cos),
            "gnn_pd_cos_mean": sum(pd_cos) / len(pd_cos),
            "gnn_delta_logit_mean": sum(deltas) / len(deltas),
            "gnn_pk_attn_mean": sum(pk_attns) / len(pk_attns),
        }
    return out


def fit_svd_transform(
    train_mat: "np.ndarray",
    other_mats: Sequence["np.ndarray"],
    n_components: int,
) -> Tuple["np.ndarray", List["np.ndarray"]]:
    """Fit mean-centered truncated SVD strictly on train_mat and transform all splits."""
    mean = train_mat.mean(axis=0, keepdims=True)
    centered_train = train_mat - mean
    _, _, vt = np.linalg.svd(centered_train, full_matrices=False)
    k = min(n_components, vt.shape[0], vt.shape[1])
    basis = vt[:k].T  # [D, k]

    def _proj(m: "np.ndarray") -> "np.ndarray":
        p = (m - mean) @ basis
        norms = np.linalg.norm(p, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        return (p / norms).astype(np.float32)

    return _proj(train_mat), [_proj(m) for m in other_mats]
