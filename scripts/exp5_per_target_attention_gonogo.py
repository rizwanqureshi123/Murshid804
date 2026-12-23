#!/usr/bin/env python3
"""Experiment 5 (Hour 1-3 Go/No-Go) — Lean Per-Target Attention on Scale 2->3.

Tests the W1 flat-aggregation dilution hypothesis directly and cleanly:
  Does replacing mean-pooling of Scale 2 target embeddings (and per-target Scale 3-5
  attributes when cached) with a lean single-head per-target attention layer
  (32-dim keys, explicit binary missingness mask for unmapped targets):
    1. Move the Phase III oncology tabular biology delta (currently -0.037) toward positive,
       especially on multi-target oncology trials (>=2 mapped targets, n=116 in Ph III)?
    2. Lift overall clean-validation-stacked AUROC by >= +0.005 over the 0.6852 / 0.7476 / 0.8234
       baseline in any phase?

Zero-Leakage Hygiene:
  - Unique UniProt ESM-2 embeddings are compressed via TruncatedSVD fitted strictly on
    targets observed in pre-2014 training data.
  - Per-target empirical-Bayes priors use exact leave-one-out (LOO) on train rows.
  - Single-head per-target attention (d_k=32, missingness mask) is trained pooled on
    pre-2014 train (N=8,143 across Phases I-III with phase one-hot context) and early-stopped
    strictly on the clean non-overlapping validation split (75 Ph I, 395 Ph II, 331 Ph III;
    all 106 cross-phase-exposed validation NCT IDs excluded).
  - Stage 3A tabular ensembles (HGB + ExtraTrees + L2-LogReg), Protein-HINT v2 blends, and
    the Clinical-Kev-4B 5-scale logistic stacker are fitted strictly on train + clean valid.
  - Held-out TOP test sets (627 / 1,654 / 1,146) are untouched until final evaluation.

Usage on GPU box:
  python scripts/exp5_per_target_attention_gonogo.py --seeds 3 --epochs 25 --bootstrap 1000
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_DIR = Path(__file__).resolve().parents[1]
HINT_DIR = PROJECT_DIR / "vendor" / "hint"
sys.path.insert(0, str(PROJECT_DIR / "src"))
sys.path.insert(0, str(HINT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from murshid804.evaluation import evaluate_predictions_report
from murshid804.jev_classifier import apply_convex_fusion, fit_convex_fusion_weight
from murshid804.multiscale_bio import MULTISCALE_FEATURE_NAMES, match_target_disease_scores
from murshid804.multiscale_hybrid import (
    SCALE1_PHYSC_NAMES,
    SCALE5_CLINICAL_NAMES,
    aggregate_multiseed_signals,
    compute_train_icd_priors,
    extract_clinical_protocol_features,
    extract_morgan_fp_mean,
    extract_rdkit_physchem_features,
    fit_svd_transform,
)
from murshid804.protein_encode import (
    DEFAULT_ESM_MODEL,
    embed_protein_sequences_esm2,
    load_trial_protein_embeddings,
)
from murshid804.protein_hint_v2 import (
    compute_train_target_priors,
    extract_trial_prior_vector,
)
from murshid804.protocol_enrichment import (
    PROTOCOL_FEATURE_NAMES,
    compute_train_sponsor_priors,
    extract_protocol_feature_vector,
)
from murshid804.stats_and_plots import delong_roc_test

PHASES = ("I", "II", "III")
SCALE_KEYS = (
    "scale1_molecular_pk",
    "scale2_target_protein",
    "scale3_pathway_network",
    "scale4_organ_safety",
    "scale5_clinical_genetics",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp 5: Per-Target Attention Scale 2->3 Go/No-Go Test.")
    parser.add_argument("--data-dir", type=Path, default=HINT_DIR / "data")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_DIR / "results")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "results" / "reviewer_experiments" / "exp5_per_target_attention_gonogo",
    )
    parser.add_argument("--esm-model", type=str, default=DEFAULT_ESM_MODEL)
    parser.add_argument("--esm-svd-dim", type=int, default=16)
    parser.add_argument("--svd-dim", type=int, default=16)
    parser.add_argument("--key-dim", type=int, default=32, help="Single-head attention key/query/value dimension.")
    parser.add_argument("--max-targets", type=int, default=16, help="Max targets per trial for batched attention.")
    parser.add_argument("--seeds", type=int, default=3, help="Number of random seeds for PerTargetAttentionPool.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto if omitted)")
    parser.add_argument("--bootstrap", type=int, default=1000)
    return parser.parse_args()


def load_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return [r for r in csv.DictReader(fh) if str(r.get("label", "")).strip() in {"0", "1"}]


def load_json(path: Path) -> Any:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def is_oncology_icd(raw_icdcodes: str) -> bool:
    txt = (raw_icdcodes or "").upper()
    return any(f"C{i:02d}" in txt for i in range(100)) or any(f"D{i:02d}" in txt for i in range(50))


def protocol_mean_embedding(criteria: str, sentence2vec: Dict[str, Any], dim: int = 768) -> np.ndarray:
    lines = [ln.strip() for ln in (criteria or "").lower().split("\n") if ln.strip()]
    vecs = []
    for ln in lines:
        v = sentence2vec.get(ln)
        if v is not None:
            arr = v.numpy() if hasattr(v, "numpy") else np.asarray(v, dtype=np.float32)
            vecs.append(arr.reshape(-1))
    if not vecs:
        return np.zeros(dim, dtype=np.float32)
    return np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)


def ensure_per_uniprot_esm2(
    results_dir: Path,
    protein_meta_all: Dict[str, List[Dict[str, Any]]],
    esm_model: str,
    device: str,
) -> Dict[str, np.ndarray]:
    """Load or build persistent per-UniProt ESM-2 embeddings (`results/protein_cache/uniprot2esm2.pkl`)."""
    cache_pkl = results_dir / "protein_cache" / "uniprot2esm2.pkl"
    if cache_pkl.exists():
        with cache_pkl.open("rb") as fh:
            raw = pickle.load(fh)
        emb_map = raw.get("embeddings", raw) if isinstance(raw, dict) else {}
        out = {
            uid: (v.numpy() if hasattr(v, "numpy") else np.asarray(v, dtype=np.float32)).reshape(-1)
            for uid, v in emb_map.items()
        }
        if out:
            print(f"Loaded cached per-UniProt ESM-2 embeddings: {len(out):,} proteins ({cache_pkl})")
            return out

    seq_cache_path = results_dir / "protein_cache" / "uniprot_sequence_cache.json"
    if not seq_cache_path.exists():
        raise FileNotFoundError(
            f"Per-UniProt sequence cache not found at {seq_cache_path}. "
            "Run on the GPU workstation where build_protein_embeddings.py was executed."
        )

    seq_cache = load_json(seq_cache_path)
    needed_uids = sorted(
        {
            str(t.get("uniprot_id", "")).strip()
            for tgts in protein_meta_all.values()
            for t in (tgts or [])
            if t.get("uniprot_id")
        }
    )
    sequences = {}
    for uid in needed_uids:
        entry = seq_cache.get(uid)
        seq = entry.get("sequence", "") if isinstance(entry, dict) else (entry if isinstance(entry, str) else "")
        if seq:
            sequences[uid] = seq

    print(
        f"Embedding {len(sequences):,} unique UniProt sequences (of {len(needed_uids):,} referenced) "
        f"with {esm_model} on {device}..."
    )
    t0 = time.time()
    torch_embs = embed_protein_sequences_esm2(sequences=sequences, model_name=esm_model, batch_size=32, device=device)
    np_embs = {uid: vec.numpy().astype(np.float32) for uid, vec in torch_embs.items()}
    dim = int(next(iter(np_embs.values())).shape[0]) if np_embs else 480

    tmp = cache_pkl.with_suffix(".pkl.tmp")
    with tmp.open("wb") as fh:
        pickle.dump({"embeddings": np_embs, "embedding_dim": dim, "esm_model": esm_model}, fh)
    tmp.replace(cache_pkl)
    print(f"Saved per-UniProt ESM-2 cache ({len(np_embs):,} proteins, dim={dim}) in {time.time() - t0:.1f}s -> {cache_pkl}")
    return np_embs


def extract_single_target_bio_features(
    uid: str,
    gene_symbol: str,
    diseases_text: str,
    target_priors: Dict[str, Any],
    ot_cache: Dict[str, Any],
    string_cache: Dict[str, Any],
    exclude_label: Optional[int] = None,
) -> List[float]:
    """Build per-target numeric vector: [LOO_rate_delta, log_train_freq, 8 Scale 3-5 features]."""
    gp = float(target_priors.get("global_prior", 0.5))
    if exclude_label is not None:
        n_tr = int(target_priors.get("n_train", 0))
        tot_s = int(target_priors.get("total_successes", 0))
        if n_tr > 1:
            gp = (tot_s - int(exclude_label)) / (n_tr - 1)
    m = float(target_priors.get("smoothing_m", 5.0))
    c = int((target_priors.get("counts") or {}).get(uid, 0))
    s = int((target_priors.get("successes") or {}).get(uid, 0))
    if exclude_label is not None and c > 0:
        c = max(c - 1, 0)
        s = max(s - int(exclude_label), 0)
    rate_delta = ((s + m * gp) / (c + m)) - gp
    log_freq = math.log1p(c) / math.log1p(50.0)

    # Per-target Open Targets + STRING features if cached
    ot = ot_cache.get(uid) or ot_cache.get(gene_symbol) or {}
    st = string_cache.get(gene_symbol) or string_cache.get(uid) or {}

    pathway_cnt = len(ot.get("pathways") or []) if isinstance(ot, dict) else 0
    s3_path = math.log1p(pathway_cnt) / math.log1p(50.0)

    if isinstance(st, dict):
        ppi_deg = float(st.get("degree", st.get("ppi_degree", len(st.get("partners") or []))))
        ppi_score = float(st.get("mean_score", st.get("ppi_mean_score", 0.0)))
    elif isinstance(st, list):
        ppi_deg = float(len(st))
        scores = [float(x.get("score", 0.0)) for x in st if isinstance(x, dict)]
        ppi_score = (sum(scores) / len(scores)) if scores else 0.0
    else:
        ppi_deg, ppi_score = 0.0, 0.0
    s3_deg = math.log1p(ppi_deg) / math.log1p(100.0)
    s3_score = min(max(ppi_score, 0.0), 1.0)

    safety_liabs = len(ot.get("safetyLiabilities") or ot.get("safety_liabilities") or []) if isinstance(ot, dict) else 0
    s4_safe = math.log1p(safety_liabs) / math.log1p(25.0)

    oe_lof = None
    if isinstance(ot, dict):
        for c_row in ot.get("geneticConstraint") or []:
            if isinstance(c_row, dict) and c_row.get("constraintType") == "lof" and c_row.get("oe") is not None:
                oe_lof = float(c_row["oe"])
                break
        if oe_lof is None and ot.get("oe_lof") is not None:
            oe_lof = float(ot["oe_lof"])
    s4_lof = min(max(1.0 - oe_lof, 0.0), 1.0) if oe_lof is not None else 0.0

    sm_tract, ab_tract = 0.0, 0.0
    if isinstance(ot, dict):
        if "sm_tractability" in ot or "ab_tractability" in ot:
            sm_tract = float(ot.get("sm_tractability", 0.0))
            ab_tract = float(ot.get("ab_tractability", 0.0))
        else:
            for tr in ot.get("tractability") or []:
                if isinstance(tr, dict) and tr.get("value"):
                    mod = str(tr.get("modality", "")).upper()
                    if mod == "SM":
                        sm_tract = 1.0
                    elif mod == "AB":
                        ab_tract = 1.0

    assoc_rows = (
        ((ot.get("associatedDiseases") or {}).get("rows") if isinstance(ot.get("associatedDiseases"), dict) else ot.get("associatedDiseases"))
        if isinstance(ot, dict)
        else []
    )
    _, gen_match, _ = match_target_disease_scores(diseases_text, assoc_rows or [])

    return [
        float(rate_delta),
        float(log_freq),
        float(s3_path),
        float(s3_deg),
        float(s3_score),
        float(s4_safe),
        float(s4_lof),
        float(sm_tract),
        float(ab_tract),
        float(gen_match),
    ]


class PerTargetAttentionPool(nn.Module):
    """Lean single-head per-target attention (d_k=32) with explicit missingness mask.

    Given trial context c_i and variable-length target tokens {x_{i,1}, ..., x_{i,M}}
    with binary mask m_{i,j} in {0, 1}:
      q_i = W_q(c_i)                                     in R^{d_k}
      k_{i,j} = W_k(x_{i,j}),  v_{i,j} = W_v(x_{i,j})    in R^{d_k}
      alpha_{i,j} = softmax_j( (q_i^T k_{i,j}) / sqrt(d_k)  masked by m_{i,j} )
      z_i = sum_j alpha_{i,j} * v_{i,j}                  (strictly 0 when trial has no targets)

    Produces both an auxiliary supervision logit (for training strictly on pre-2014 train)
    and an attention-pooled target representation z_i (plus max-attended summary & entropy)
    to replace flat mean-pooling in the tabular multiscale ensemble.
    """

    def __init__(
        self,
        context_dim: int,
        target_dim: int,
        key_dim: int = 32,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.key_dim = key_dim
        self.scale = math.sqrt(float(key_dim))

        self.ctx_encoder = nn.Sequential(
            nn.LayerNorm(context_dim),
            nn.Linear(context_dim, key_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(key_dim, key_dim),
        )
        self.tgt_norm = nn.LayerNorm(target_dim)
        self.key_proj = nn.Linear(target_dim, key_dim)
        self.val_proj = nn.Sequential(
            nn.Linear(target_dim, key_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Residual classifier head used ONLY during attention training on pre-2014 train
        self.base_head = nn.Linear(key_dim, 1)
        self.bio_head = nn.Sequential(
            nn.LayerNorm(key_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(key_dim * 2, key_dim),
            nn.GELU(),
            nn.Linear(key_dim, 1),
        )
        self.residual_alpha = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        ctx: torch.Tensor,          # [B, C]
        targets: torch.Tensor,      # [B, M, T]
        mask: torch.Tensor,         # [B, M] float in {0, 1}
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.ctx_encoder(ctx)                 # [B, D]
        t_norm = self.tgt_norm(targets)           # [B, M, T]
        k = self.key_proj(t_norm)                 # [B, M, D]
        v = self.val_proj(t_norm)                 # [B, M, D]

        scores = torch.einsum("bd,bmd->bm", q, k) / self.scale  # [B, M]
        has_any = (mask.sum(dim=1, keepdim=True) > 0.5).float()  # [B, 1]

        # Mask invalid target slots before softmax; handle all-zero rows safely
        masked_scores = scores.masked_fill(mask < 0.5, -1e9)
        attn = torch.softmax(masked_scores, dim=1) * mask
        attn_sum = attn.sum(dim=1, keepdim=True).clamp(min=1e-8)
        attn = (attn / attn_sum) * has_any        # strictly 0 for unmapped trials

        pooled_v = torch.einsum("bm,bmd->bd", attn, v) * has_any         # [B, D]
        pooled_raw = torch.einsum("bm,bmt->bt", attn, targets) * has_any # [B, T] (attention-weighted raw target features!)

        base_logit = self.base_head(q).squeeze(-1)
        bio_delta = self.bio_head(torch.cat([q, pooled_v], dim=1)).squeeze(-1)
        logit = base_logit + torch.tanh(self.residual_alpha) * has_any.squeeze(-1) * bio_delta
        return logit, pooled_v, pooled_raw


def fit_tabular_ensemble(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact same calibrated 3-model Stage 3A tabular ensemble (HGB + ExtraTrees + L2-LogReg)."""
    hgb = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=4,
        learning_rate=0.04,
        min_samples_leaf=20,
        l2_regularization=2.0,
        random_state=seed,
    )
    et = ExtraTreesClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=8,
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    )
    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.15, max_iter=1000, random_state=seed),
    )

    hgb.fit(X_tr, y_tr)
    et.fit(X_tr, y_tr)
    lr.fit(X_tr, y_tr)

    p_va_hgb, p_te_hgb = hgb.predict_proba(X_va)[:, 1], hgb.predict_proba(X_te)[:, 1]
    p_va_et, p_te_et = et.predict_proba(X_va)[:, 1], et.predict_proba(X_te)[:, 1]
    p_va_lr, p_te_lr = lr.predict_proba(X_va)[:, 1], lr.predict_proba(X_te)[:, 1]

    w_tree, _ = fit_convex_fusion_weight(y_va.tolist(), p_va_hgb.tolist(), p_va_et.tolist(), objective="brier")
    p_va_tree = np.array(apply_convex_fusion(p_va_hgb.tolist(), p_va_et.tolist(), w_tree))
    p_te_tree = np.array(apply_convex_fusion(p_te_hgb.tolist(), p_te_et.tolist(), w_tree))

    w_ens, _ = fit_convex_fusion_weight(y_va.tolist(), p_va_tree.tolist(), p_va_lr.tolist(), objective="brier")
    p_va = np.array(apply_convex_fusion(p_va_tree.tolist(), p_va_lr.tolist(), w_ens))
    p_te = np.array(apply_convex_fusion(p_te_tree.tolist(), p_te_lr.tolist(), w_ens))
    return p_va, p_te


def eval_subset_pair(
    name: str,
    indices: Sequence[int],
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
) -> Dict[str, Any]:
    idx = list(indices)
    yt = [int(y_true[i]) for i in idx]
    if len(yt) < 6 or len(set(yt)) < 2:
        return {"subset": name, "n": len(yt), "auc_a": None, "auc_b": None, "delta_auc": None, "p_value": None, "sig": "na"}
    pa = [float(probs_a[i]) for i in idx]
    pb = [float(probs_b[i]) for i in idx]
    dl = delong_roc_test(yt, pa, pb)
    return {
        "subset": name,
        "n": len(yt),
        "prev": round(sum(yt) / len(yt), 3),
        "auc_a": dl["auc_a"],
        "auc_b": dl["auc_b"],
        "delta_auc": dl["delta_auc"],
        "ci_95": dl["ci_95"],
        "p_value": dl["p_value"],
        "sig": dl["significance"],
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Exp 5: Lean Per-Target Attention (Scale 2->3) Go/No-Go | device={device} ===")

    # 1. Load all splits, protein metadata, and cross-phase exposed validation IDs
    splits: Dict[str, Dict[str, List[Dict[str, str]]]] = {}
    protein_meta_by_phase: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    protein_meta_all: Dict[str, List[Dict[str, Any]]] = {}
    all_train_ncts: set[str] = set()

    for ph in PHASES:
        splits[ph] = {
            "train": load_rows(args.data_dir / f"phase_{ph}_train.csv"),
            "valid": load_rows(args.data_dir / f"phase_{ph}_valid.csv"),
            "test": load_rows(args.data_dir / f"phase_{ph}_test.csv"),
        }
        all_train_ncts.update(r["nctid"] for r in splits[ph]["train"])
        pm = load_json(args.results_dir / "protein_cache" / f"phase_{ph}_protein_metadata.json")
        protein_meta_by_phase[ph] = pm
        protein_meta_all.update(pm)

    # 2. Load per-UniProt ESM-2 embeddings + per-target Open Targets / STRING caches
    uniprot_esm = ensure_per_uniprot_esm2(args.results_dir, protein_meta_all, args.esm_model, device=device)
    ot_cache = load_json(args.results_dir / "multiscale_cache" / "opentargets_target_cache.json")
    string_cache = load_json(args.results_dir / "multiscale_cache" / "string_ppi_cache.json")
    print(f"Per-target caches loaded: OT={len(ot_cache):,}, STRING={len(string_cache):,}")

    # 3. Fit train-only SVD on unique UniProt ESM-2 embeddings observed strictly in pre-2014 train
    train_uids = sorted(
        {
            str(t.get("uniprot_id", "")).strip()
            for ph in PHASES
            for r in splits[ph]["train"]
            for t in (protein_meta_by_phase[ph].get(r["nctid"]) or [])
            if t.get("uniprot_id") in uniprot_esm
        }
    )
    train_esm_mat = np.stack([uniprot_esm[u] for u in train_uids], axis=0)
    esm_svd = TruncatedSVD(n_components=min(args.esm_svd_dim, train_esm_mat.shape[1] - 1), random_state=42)
    esm_svd.fit(train_esm_mat)
    uniprot_esm_svd: Dict[str, np.ndarray] = {
        uid: esm_svd.transform(vec.reshape(1, -1))[0].astype(np.float32)
        for uid, vec in uniprot_esm.items()
    }
    svd_d = int(next(iter(uniprot_esm_svd.values())).shape[0])

    # 4. Build phase-specific Stage 3A feature blocks + per-target token tensors
    protocol_cache = load_json(args.results_dir / "protocol_cache" / "ctgov_v2_protocol_cache.json")
    proto_emb_path = args.results_dir / "protocol_cache" / "nctid2protocol_pubmedbert.pkl"
    protocol_embs: Dict[str, Any] = {}
    if proto_emb_path.exists():
        with proto_emb_path.open("rb") as fh:
            protocol_embs = pickle.load(fh)

    phase_data: Dict[str, Dict[str, Any]] = {}
    pooled_tr_ctx, pooled_tr_tgt, pooled_tr_msk, pooled_tr_y = [], [], [], []
    pooled_va_ctx, pooled_va_tgt, pooled_va_msk, pooled_va_y = [], [], [], []

    for ph_idx, ph in enumerate(PHASES):
        tr_rows, va_rows, te_rows = splits[ph]["train"], splits[ph]["valid"], splits[ph]["test"]
        y_tr = np.array([int(r["label"]) for r in tr_rows], dtype=int)
        y_va = np.array([int(r["label"]) for r in va_rows], dtype=int)
        y_te = np.array([int(r["label"]) for r in te_rows], dtype=int)
        clean_va_mask = np.array([r["nctid"] not in all_train_ncts for r in va_rows], dtype=bool)

        pm = protein_meta_by_phase[ph]
        ms_data = load_json(args.results_dir / "multiscale_cache" / f"phase_{ph}_multiscale.json")
        sent_path = args.data_dir / f"sentence2embedding_phase_{ph}_pubmedbert.pkl"
        sentence2vec = pickle.load(sent_path.open("rb")) if sent_path.exists() else {}
        prot_pkl = args.data_dir / f"nctid2protein_embedding_phase_{ph}.pkl"
        prot_embs, prot_dim = load_trial_protein_embeddings(prot_pkl) if prot_pkl.exists() else ({}, 0)

        target_priors = compute_train_target_priors([r["nctid"] for r in tr_rows], y_tr.tolist(), pm, smoothing_m=5.0)
        icd_priors = compute_train_icd_priors(tr_rows, smoothing_m=10.0)
        has_proto = bool(protocol_cache) and (sum(1 for r in tr_rows if r["nctid"] in protocol_cache) >= 0.5 * len(tr_rows))
        sponsor_priors = compute_train_sponsor_priors(tr_rows, protocol_cache, smoothing_m=8.0) if has_proto else {}

        def _build_split(rows: List[Dict[str, str]], is_train: bool):
            s1_physc = np.array([extract_rdkit_physchem_features(r.get("smiless", "")) for r in rows], dtype=np.float32)
            s1_fp = np.stack([extract_morgan_fp_mean(r.get("smiless", "")) for r in rows], axis=0)
            s2_prior = np.array(
                [
                    extract_trial_prior_vector(
                        r["nctid"],
                        pm,
                        target_priors,
                        has_embedding=(r["nctid"] in prot_embs),
                        exclude_label=(int(r["label"]) if is_train else None),
                    )
                    for r in rows
                ],
                dtype=np.float32,
            )
            if prot_dim > 0:
                s2_esm_mean = np.stack(
                    [prot_embs[r["nctid"]].numpy() if r["nctid"] in prot_embs else np.zeros(prot_dim, dtype=np.float32) for r in rows],
                    axis=0,
                )
            else:
                s2_esm_mean = np.zeros((len(rows), 1), dtype=np.float32)

            ms_all = np.array(
                [(ms_data.get(r["nctid"]) or {}).get("features", [0.0] * len(MULTISCALE_FEATURE_NAMES)) for r in rows],
                dtype=np.float32,
            )
            s5_clin = np.array(
                [extract_clinical_protocol_features(r, icd_priors, exclude_label=(int(r["label"]) if is_train else None)) for r in rows],
                dtype=np.float32,
            )
            s5_text = np.stack([protocol_mean_embedding(r.get("criteria", ""), sentence2vec) for r in rows], axis=0)
            s5p_struct = np.array(
                [
                    extract_protocol_feature_vector(
                        r["nctid"], protocol_cache, sponsor_priors, exclude_label=(int(r["label"]) if is_train else None)
                    )
                    for r in rows
                ],
                dtype=np.float32,
            )
            if protocol_embs:
                pdim = int(np.asarray(next(iter(protocol_embs.values()))).reshape(-1).shape[0])
                s5p_text = np.stack(
                    [
                        np.asarray(protocol_embs[r["nctid"]], dtype=np.float32).reshape(-1)
                        if r["nctid"] in protocol_embs
                        else np.zeros(pdim, dtype=np.float32)
                        for r in rows
                    ],
                    axis=0,
                )
            else:
                s5p_text = np.zeros((len(rows), 1), dtype=np.float32)

            # Build per-target token tensor [N, M, svd_d + 10] + binary mask [N, M] + context [N, C]
            M = args.max_targets
            tgt_dim = svd_d + 10
            tgt_tensor = np.zeros((len(rows), M, tgt_dim), dtype=np.float32)
            tgt_mask = np.zeros((len(rows), M), dtype=np.float32)
            ctx_rows = []
            phase_oh = [1.0 if i == ph_idx else 0.0 for i in range(3)]

            for idx, r in enumerate(rows):
                nid = r["nctid"]
                tgts = pm.get(nid) or []
                valid_tgts = [t for t in tgts if t.get("uniprot_id") in uniprot_esm_svd][:M]
                excl_lbl = int(r["label"]) if is_train else None
                for j, t in enumerate(valid_tgts):
                    uid = str(t["uniprot_id"])
                    gene = str(t.get("gene_symbol", ""))
                    bio_vec = extract_single_target_bio_features(
                        uid=uid,
                        gene_symbol=gene,
                        diseases_text=r.get("diseases", ""),
                        target_priors=target_priors,
                        ot_cache=ot_cache,
                        string_cache=string_cache,
                        exclude_label=excl_lbl,
                    )
                    tgt_tensor[idx, j, :svd_d] = uniprot_esm_svd[uid]
                    tgt_tensor[idx, j, svd_d:] = np.array(bio_vec, dtype=np.float32)
                    tgt_mask[idx, j] = 1.0

                onc = 1.0 if is_oncology_icd(r.get("icdcodes", "")) else 0.0
                ctx_rows.append(
                    phase_oh
                    + [onc, math.log1p(len(valid_tgts)) / math.log1p(float(M))]
                    + s1_physc[idx].tolist()
                    + s5_clin[idx].tolist()
                )
            ctx_mat = np.array(ctx_rows, dtype=np.float32)
            return (
                s1_physc, s1_fp, s2_prior, s2_esm_mean, ms_all[:, 0:3], ms_all[:, 3:5], ms_all[:, 5:8],
                s5_clin, s5_text, s5p_struct, s5p_text, ctx_mat, tgt_tensor, tgt_mask,
            )

        tr_b = _build_split(tr_rows, is_train=True)
        va_b = _build_split(va_rows, is_train=False)
        te_b = _build_split(te_rows, is_train=False)

        fp_tr, (fp_va, fp_te) = fit_svd_transform(tr_b[1], [va_b[1], te_b[1]], args.svd_dim)
        esm_tr, (esm_va, esm_te) = fit_svd_transform(tr_b[3], [va_b[3], te_b[3]], args.svd_dim)
        txt_tr, (txt_va, txt_te) = fit_svd_transform(tr_b[8], [va_b[8], te_b[8]], args.svd_dim)
        ptxt_tr, (ptxt_va, ptxt_te) = fit_svd_transform(tr_b[10], [va_b[10], te_b[10]], max(args.svd_dim, 24))

        phase_data[ph] = {
            "tr_rows": tr_rows, "va_rows": va_rows, "te_rows": te_rows,
            "y_tr": y_tr, "y_va": y_va, "y_te": y_te, "clean_va_mask": clean_va_mask,
            "has_proto": has_proto,
            "S1_mol": (np.hstack([tr_b[0], fp_tr]), np.hstack([va_b[0], fp_va]), np.hstack([te_b[0], fp_te])),
            "S2_mean": (np.hstack([tr_b[2], esm_tr]), np.hstack([va_b[2], esm_va]), np.hstack([te_b[2], esm_te])),
            "S2_prior": (tr_b[2], va_b[2], te_b[2]),
            "S3_path": (tr_b[4], va_b[4], te_b[4]),
            "S4_safe": (tr_b[5], va_b[5], te_b[5]),
            "S5_gen": (tr_b[6], va_b[6], te_b[6]),
            "S5_clin": (np.hstack([tr_b[7], txt_tr]), np.hstack([va_b[7], txt_va]), np.hstack([te_b[7], txt_te])),
            "S5p_proto": (np.hstack([tr_b[9], ptxt_tr]), np.hstack([va_b[9], ptxt_va]), np.hstack([te_b[9], ptxt_te])),
            "ctx": (tr_b[11], va_b[11], te_b[11]),
            "tgt": (tr_b[12], va_b[12], te_b[12]),
            "msk": (tr_b[13], va_b[13], te_b[13]),
        }

        pooled_tr_ctx.append(tr_b[11])
        pooled_tr_tgt.append(tr_b[12])
        pooled_tr_msk.append(tr_b[13])
        pooled_tr_y.append(y_tr)

        # Early stopping strictly on CLEAN non-overlapping validation records (75 / 395 / 331)!
        pooled_va_ctx.append(va_b[11][clean_va_mask])
        pooled_va_tgt.append(va_b[12][clean_va_mask])
        pooled_va_msk.append(va_b[13][clean_va_mask])
        pooled_va_y.append(y_va[clean_va_mask])

    X_tr_ctx = np.concatenate(pooled_tr_ctx, axis=0)
    X_tr_tgt = np.concatenate(pooled_tr_tgt, axis=0)
    X_tr_msk = np.concatenate(pooled_tr_msk, axis=0)
    Y_tr_all = np.concatenate(pooled_tr_y, axis=0)

    X_va_ctx = np.concatenate(pooled_va_ctx, axis=0)
    X_va_tgt = np.concatenate(pooled_va_tgt, axis=0)
    X_va_msk = np.concatenate(pooled_va_msk, axis=0)
    Y_va_all = np.concatenate(pooled_va_y, axis=0)

    print(
        f"Training PerTargetAttentionPool (d_k={args.key_dim}, {args.seeds} seeds): "
        f"pooled pre-2014 train N={len(Y_tr_all):,}, clean valid N={len(Y_va_all):,}, "
        f"ctx_dim={X_tr_ctx.shape[1]}, tgt_dim={X_tr_tgt.shape[2]}"
    )

    # 5. Train multi-seed PerTargetAttentionPool strictly on pre-2014 train, early-stopped on clean valid
    dev = torch.device(device)
    t_va_ctx = torch.tensor(X_va_ctx, dtype=torch.float32, device=dev)
    t_va_tgt = torch.tensor(X_va_tgt, dtype=torch.float32, device=dev)
    t_va_msk = torch.tensor(X_va_msk, dtype=torch.float32, device=dev)
    t_va_y = torch.tensor(Y_va_all, dtype=torch.float32, device=dev)

    models: List[PerTargetAttentionPool] = []
    for s_idx in range(args.seeds):
        seed = 42 + s_idx * 17
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = PerTargetAttentionPool(
            context_dim=X_tr_ctx.shape[1],
            target_dim=X_tr_tgt.shape[2],
            key_dim=args.key_dim,
            dropout=args.dropout,
        ).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

        best_val_loss = float("inf")
        best_state = None
        n_tr = len(Y_tr_all)

        for ep in range(args.epochs):
            model.train()
            perm = np.random.permutation(n_tr)
            for start in range(0, n_tr, args.batch_size):
                b = perm[start : start + args.batch_size]
                bc = torch.tensor(X_tr_ctx[b], dtype=torch.float32, device=dev)
                bt = torch.tensor(X_tr_tgt[b], dtype=torch.float32, device=dev)
                bm = torch.tensor(X_tr_msk[b], dtype=torch.float32, device=dev)
                by = torch.tensor(Y_tr_all[b], dtype=torch.float32, device=dev)
                opt.zero_grad()
                logit, _, _ = model(bc, bt, bm)
                loss = F.binary_cross_entropy_with_logits(logit, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.inference_mode():
                va_logit, _, _ = model(t_va_ctx, t_va_tgt, t_va_msk)
                va_loss = float(F.binary_cross_entropy_with_logits(va_logit, t_va_y).item())
            if va_loss < best_val_loss:
                best_val_loss = va_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        models.append(model)
        print(f"  Seed {seed}: best clean-valid BCE = {best_val_loss:.4f}, residual_alpha = {float(torch.tanh(model.residual_alpha).item()):+.4f}")

    def extract_attention_features(ctx_arr: np.ndarray, tgt_arr: np.ndarray, msk_arr: np.ndarray) -> np.ndarray:
        """Return seed-averaged [attention_weighted_raw_targets (svd_d+10), pooled_v_compressed (key_dim)] -> SVD-safe."""
        raw_accum = np.zeros((len(ctx_arr), tgt_arr.shape[2]), dtype=np.float32)
        val_accum = np.zeros((len(ctx_arr), args.key_dim), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(ctx_arr), 256):
                sl = slice(start, start + 256)
                bc = torch.tensor(ctx_arr[sl], dtype=torch.float32, device=dev)
                bt = torch.tensor(tgt_arr[sl], dtype=torch.float32, device=dev)
                bm = torch.tensor(msk_arr[sl], dtype=torch.float32, device=dev)
                for m in models:
                    _, pv, praw = m(bc, bt, bm)
                    raw_accum[sl] += praw.cpu().numpy() / len(models)
                    val_accum[sl] += pv.cpu().numpy() / len(models)
        return raw_accum, val_accum

    # Import Exp 1 clean-validation Kev recovery & stacking helper
    from exp1_corrected_calibration_stacking import fit_and_eval_stack, recover_validation_kev_records

    # 6. Evaluate phase-by-phase: Tabular Biology Delta + Full Clean-Val Stack vs 0.6852 / 0.7476 / 0.8234
    results: Dict[str, Any] = {
        "experiment": "Exp 5 — Lean Per-Target Attention (Scale 2->3) Go/No-Go",
        "config": {
            "key_dim": args.key_dim,
            "esm_svd_dim": svd_d,
            "seeds": args.seeds,
            "epochs": args.epochs,
        },
        "phases": {},
    }
    md_lines = [
        "# Experiment 5: Lean Per-Target Attention (Scale 2→3) Go/No-Go Report",
        "",
        f"Single-head per-target attention (`d_k={args.key_dim}`, explicit missingness mask, `{args.seeds}` seeds, pooled pre-2014 train `N={len(Y_tr_all):,}`, early-stopped strictly on clean validation `N={len(Y_va_all):,}` excluding all 106 cross-phase exposed IDs).",
        "",
    ]

    any_overall_lift_005 = False
    ph3_onc_improved = False
    ph3_onc_flat_delta = None
    ph3_onc_attn_delta = None

    for ph in PHASES:
        pd = phase_data[ph]
        y_tr, y_va, y_te = pd["y_tr"], pd["y_va"], pd["y_te"]
        clean_mask = pd["clean_va_mask"]
        te_rows, va_rows = pd["te_rows"], pd["va_rows"]
        pm = protein_meta_by_phase[ph]

        raw_tr, val_tr = extract_attention_features(pd["ctx"][0], pd["tgt"][0], pd["msk"][0])
        raw_va, val_va = extract_attention_features(pd["ctx"][1], pd["tgt"][1], pd["msk"][1])
        raw_te, val_te = extract_attention_features(pd["ctx"][2], pd["tgt"][2], pd["msk"][2])

        # Compress learned value representation via train-only SVD to keep tabular dimensionality matched
        v_tr, (v_va, v_te) = fit_svd_transform(val_tr, [val_va, val_te], 8)
        s2_attn_tr = np.hstack([pd["S2_prior"][0], raw_tr, v_tr])
        s2_attn_va = np.hstack([pd["S2_prior"][1], raw_va, v_va])
        s2_attn_te = np.hstack([pd["S2_prior"][2], raw_te, v_te])

        # A. Tabular Biology-Only Comparisons (strictly without Scale 5+ protocol)
        X_mc_tr = np.hstack([pd["S1_mol"][0], pd["S5_clin"][0]])
        X_mc_va = np.hstack([pd["S1_mol"][1], pd["S5_clin"][1]])
        X_mc_te = np.hstack([pd["S1_mol"][2], pd["S5_clin"][2]])
        _, p_te_mc = fit_tabular_ensemble(X_mc_tr, y_tr, X_mc_va[clean_mask], y_va[clean_mask], X_mc_te)

        X_flat_tr = np.hstack([pd["S1_mol"][0], pd["S5_clin"][0], pd["S2_mean"][0], pd["S3_path"][0], pd["S4_safe"][0], pd["S5_gen"][0]])
        X_flat_va = np.hstack([pd["S1_mol"][1], pd["S5_clin"][1], pd["S2_mean"][1], pd["S3_path"][1], pd["S4_safe"][1], pd["S5_gen"][1]])
        X_flat_te = np.hstack([pd["S1_mol"][2], pd["S5_clin"][2], pd["S2_mean"][2], pd["S3_path"][2], pd["S4_safe"][2], pd["S5_gen"][2]])
        _, p_te_flat = fit_tabular_ensemble(X_flat_tr, y_tr, X_flat_va[clean_mask], y_va[clean_mask], X_flat_te)

        X_attn_tr = np.hstack([pd["S1_mol"][0], pd["S5_clin"][0], s2_attn_tr, pd["S3_path"][0], pd["S4_safe"][0], pd["S5_gen"][0]])
        X_attn_va = np.hstack([pd["S1_mol"][1], pd["S5_clin"][1], s2_attn_va, pd["S3_path"][1], pd["S4_safe"][1], pd["S5_gen"][1]])
        X_attn_te = np.hstack([pd["S1_mol"][2], pd["S5_clin"][2], s2_attn_te, pd["S3_path"][2], pd["S4_safe"][2], pd["S5_gen"][2]])
        _, p_te_attn = fit_tabular_ensemble(X_attn_tr, y_tr, X_attn_va[clean_mask], y_va[clean_mask], X_attn_te)

        # B. Full Protocol-Enriched Tabular + Stage 3A Hybrid + Clean-Val Clinical-Kev-4B Stack
        X_full_flat_tr = np.hstack([X_flat_tr, pd["S5p_proto"][0]]) if pd["has_proto"] else X_flat_tr
        X_full_flat_va = np.hstack([X_flat_va, pd["S5p_proto"][1]]) if pd["has_proto"] else X_flat_va
        X_full_flat_te = np.hstack([X_flat_te, pd["S5p_proto"][2]]) if pd["has_proto"] else X_flat_te
        p_va_full_flat, p_te_full_flat = fit_tabular_ensemble(
            X_full_flat_tr, y_tr, X_full_flat_va[clean_mask], y_va[clean_mask], X_full_flat_te
        )

        X_full_attn_tr = np.hstack([X_attn_tr, pd["S5p_proto"][0]]) if pd["has_proto"] else X_attn_tr
        X_full_attn_va = np.hstack([X_attn_va, pd["S5p_proto"][1]]) if pd["has_proto"] else X_attn_va
        X_full_attn_te = np.hstack([X_attn_te, pd["S5p_proto"][2]]) if pd["has_proto"] else X_attn_te
        p_va_full_attn, p_te_full_attn = fit_tabular_ensemble(
            X_full_attn_tr, y_tr, X_full_attn_va[clean_mask], y_va[clean_mask], X_full_attn_te
        )

        # Blend with Protein-HINT v2 if present
        gnn_dir = args.results_dir / "multiseed" / f"protein_hint_v2_phase_{ph}"
        val_sig_files = sorted(gnn_dir.glob("valid_signals_seed*.json"))
        test_sig_files = sorted(gnn_dir.glob("test_signals_seed*.json"))
        hyb_va_attn, hyb_te_attn = p_va_full_attn, p_te_full_attn
        if val_sig_files and test_sig_files:
            va_agg = aggregate_multiseed_signals([load_json(p) for p in val_sig_files], [r["nctid"] for r in va_rows])
            te_agg = aggregate_multiseed_signals([load_json(p) for p in test_sig_files], [r["nctid"] for r in te_rows])
            p_va_gnn = np.array([va_agg[r["nctid"]]["gnn_prob_mean"] for r in va_rows])[clean_mask]
            p_te_gnn = np.array([te_agg[r["nctid"]]["gnn_prob_mean"] for r in te_rows])
            w_h, _ = fit_convex_fusion_weight(y_va[clean_mask].tolist(), p_va_full_attn.tolist(), p_va_gnn.tolist(), objective="brier")
            hyb_va_attn = np.array(apply_convex_fusion(p_va_full_attn.tolist(), p_va_gnn.tolist(), w_h))
            hyb_te_attn = np.array(apply_convex_fusion(p_te_full_attn.tolist(), p_te_gnn.tolist(), w_h))

        # Refit Clean-Val Clinical-Kev-4B Stacker with Attention Stage 3A Hybrid & compare against Exp 1 baseline
        exp1_probs = load_json(
            args.results_dir / "reviewer_experiments" / "exp1_corrected_calibration_stacking" / f"phase_{ph}_corrected_stack_probs.json"
        )
        base_stack_probs = np.array(exp1_probs["corrected_stack_probs"], dtype=float) if exp1_probs else None

        kev_dir = args.results_dir / "clinical_kev_4b" / f"phase_{ph}"
        val_sigs_orig = load_json(args.results_dir / "multiscale_hybrid" / f"phase_{ph}" / "valid_hybrid_signals.json")
        ms_data_ph = load_json(args.results_dir / "multiscale_cache" / f"phase_{ph}_multiscale.json")
        test_kev_raw = load_json(kev_dir / "test_jev_hybrid.json")
        val_kev_all, _ = recover_validation_kev_records(va_rows, val_sigs_orig, pm, ms_data_ph, protocol_cache, kev_dir)

        stack_comparison = None
        p_te_stack_attn = None
        if test_kev_raw and all(val_kev_all[i] is not None for i, keep in enumerate(clean_mask) if keep):
            clean_val_kev = [val_kev_all[i] for i, keep in enumerate(clean_mask) if keep]
            test_kev_map = {r["nctid"]: r for r in test_kev_raw}
            test_kev_ordered = [test_kev_map[r["nctid"]] for r in te_rows]
            attn_stack_res = fit_and_eval_stack(
                val_labels=y_va[clean_mask].tolist(),
                val_p_hint=hyb_va_attn.tolist(),
                val_kev_recs=clean_val_kev,
                test_labels=y_te.tolist(),
                test_p_hint=hyb_te_attn.tolist(),
                test_kev_recs=test_kev_ordered,
                c_reg=0.1,
                n_boot=args.bootstrap,
            )
            p_te_stack_attn = np.array(attn_stack_res["stack_probs"], dtype=float)
            if base_stack_probs is not None:
                dl_stack = delong_roc_test(y_te.tolist(), base_stack_probs.tolist(), p_te_stack_attn.tolist())
                stack_comparison = {
                    "baseline_clean_stack_auroc": dl_stack["auc_a"],
                    "attention_clean_stack_auroc": dl_stack["auc_b"],
                    "delta_auroc": dl_stack["delta_auc"],
                    "ci_95": dl_stack["ci_95"],
                    "p_value": dl_stack["p_value"],
                    "sig": dl_stack["significance"],
                    "attention_stack_metrics": attn_stack_res["stack_5scale"]["metrics"],
                }
                if dl_stack["delta_auc"] >= 0.005:
                    any_overall_lift_005 = True

        # Stratified indices for W1 dilution audit
        all_idx = list(range(len(te_rows)))
        onc_idx = [i for i, r in enumerate(te_rows) if is_oncology_icd(r.get("icdcodes", ""))]
        mapped_idx = [i for i, r in enumerate(te_rows) if len(pm.get(r["nctid"]) or []) >= 1]
        multi_idx = [i for i, r in enumerate(te_rows) if len(pm.get(r["nctid"]) or []) >= 2]
        onc_multi_idx = [i for i in onc_idx if len(pm.get(te_rows[i]["nctid"]) or []) >= 2]
        unmapped_idx = [i for i, r in enumerate(te_rows) if len(pm.get(r["nctid"]) or []) == 0]

        strata = {}
        for s_name, s_idx in [
            ("All Test", all_idx),
            ("Oncology (C00-D49)", onc_idx),
            ("Multi-Target Oncology (>=2)", onc_multi_idx),
            ("All Multi-Target (>=2)", multi_idx),
            ("Mapped Target (>=1)", mapped_idx),
            ("Unmapped Target (0, Neg Ctrl)", unmapped_idx),
        ]:
            strata[s_name] = {
                "flat_bio_vs_mol_clin": eval_subset_pair(s_name, s_idx, y_te, p_te_mc, p_te_flat),
                "attn_bio_vs_mol_clin": eval_subset_pair(s_name, s_idx, y_te, p_te_mc, p_te_attn),
                "attn_bio_vs_flat_bio": eval_subset_pair(s_name, s_idx, y_te, p_te_flat, p_te_attn),
                "full_stack_attn_vs_base": (
                    eval_subset_pair(s_name, s_idx, y_te, base_stack_probs, p_te_stack_attn)
                    if (base_stack_probs is not None and p_te_stack_attn is not None)
                    else None
                ),
            }

        if ph == "III":
            ph3_onc_flat_delta = strata["Oncology (C00-D49)"]["flat_bio_vs_mol_clin"]["delta_auc"]
            ph3_onc_attn_delta = strata["Oncology (C00-D49)"]["attn_bio_vs_mol_clin"]["delta_auc"]
            if ph3_onc_flat_delta is not None and ph3_onc_attn_delta is not None and ph3_onc_attn_delta > ph3_onc_flat_delta:
                ph3_onc_improved = True

        results["phases"][ph] = {
            "n_test": len(te_rows),
            "n_clean_valid": int(clean_mask.sum()),
            "stack_comparison": stack_comparison,
            "strata": strata,
        }

        md_lines.extend([
            f"## Phase {ph} (Test N = {len(te_rows)}, Clean Valid N = {int(clean_mask.sum())})",
            "",
        ])
        if stack_comparison:
            md_lines.append(
                f"- **Full Clean-Val Stack:** Baseline `{stack_comparison['baseline_clean_stack_auroc']:.4f}` → "
                f"Per-Target Attention `{stack_comparison['attention_clean_stack_auroc']:.4f}` "
                f"($\\Delta$AUROC = `{stack_comparison['delta_auroc']:+.4f}`, DeLong `p = {stack_comparison['p_value']:.4g}`, `{stack_comparison['sig']}`)"
            )
            md_lines.append("")
        md_lines.extend([
            "| Stratum | N | Mol+Clin AUC | Flat Bio Δ vs MC | Attn Bio Δ vs MC | Attn vs Flat Bio Δ (DeLong p) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for s_name, s_d in strata.items():
            f_mc = s_d["flat_bio_vs_mol_clin"]
            a_mc = s_d["attn_bio_vs_mol_clin"]
            a_f = s_d["attn_bio_vs_flat_bio"]
            if f_mc["auc_a"] is None:
                continue
            md_lines.append(
                f"| {s_name} | {f_mc['n']} | {f_mc['auc_a']:.4f} | {f_mc['delta_auc']:+.4f} ({f_mc['sig']}) | "
                f"{a_mc['delta_auc']:+.4f} ({a_mc['sig']}) | **{a_f['delta_auc']:+.4f}** (p={a_f['p_value']:.4g}, `{a_f['sig']}`) |"
            )
        md_lines.append("")

    go_decision = bool(any_overall_lift_005 and ph3_onc_improved)
    results["go_no_go"] = {
        "any_phase_stack_lift_ge_0_005": any_overall_lift_005,
        "phase_III_oncology_bio_delta_improved": ph3_onc_improved,
        "phase_III_oncology_flat_delta": ph3_onc_flat_delta,
        "phase_III_oncology_attn_delta": ph3_onc_attn_delta,
        "verdict": "GO_INCLUDE_IN_V1" if go_decision else "NO_GO_SUBMIT_V1_AS_IS",
    }

    md_lines.extend([
        "## Go / No-Go Verdict",
        f"- **Any phase full-stack AUROC lift $\\ge +0.005$:** `{any_overall_lift_005}`",
        f"- **Phase III oncology biology delta improved (`{ph3_onc_flat_delta}` → `{ph3_onc_attn_delta}`):** `{ph3_onc_improved}`",
        f"- **Decision:** **`{results['go_no_go']['verdict']}`**",
    ])

    (args.output_dir / "exp5_per_target_attention_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (args.output_dir / "exp5_per_target_attention_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md_lines))


if __name__ == "__main__":
    main()
