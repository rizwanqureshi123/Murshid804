#!/usr/bin/env python3
"""Stage 3A: Multiscale Biological GBDT + Protein-HINT v2 Hybrid & Scale Ablation Suite.

Runs in ~10-20 seconds on CPU and produces:
  1. Controlled Scale Ablation Table:
       - Scale 1+5 (Molecular + Clinical Protocol — classic HINT modalities in trees)
       - + Scale 2 (ESM-2 Protein SVD + Bayesian Target Priors)
       - + Scale 3 (Reactome Pathways + STRING PPI Hubness)
       - + Scale 4 (Open Targets Organ Safety Liabilities + gnomAD LoF Intolerance)
       - + Scale 5 Genetics (Open Targets Tractability + Target-Disease Genetic Match)
  2. Multi-Seed Protein-HINT v2 Ensemble standalone
  3. Murshid804 Hybrid Ensemble (Protein-HINT v2 + Multiscale 5-Scale GBDT/ET/LogReg)
     with blend weights fitted strictly on the validation split (zero test leakage)
  4. Top permutation feature importances + exported valid/test signals for local Kev!
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_DIR = Path(__file__).resolve().parents[1]
HINT_DIR = PROJECT_DIR / "vendor" / "hint"
sys.path.insert(0, str(PROJECT_DIR / "src"))
sys.path.insert(0, str(HINT_DIR))

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from murshid804.evaluation import compute_binary_metrics_pure, evaluate_predictions_report
from murshid804.jev_classifier import apply_convex_fusion, fit_convex_fusion_weight
from murshid804.multiscale_bio import MULTISCALE_FEATURE_NAMES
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
from murshid804.protein_encode import load_trial_protein_embeddings
from murshid804.protein_hint_v2 import (
    compute_train_target_priors,
    extract_trial_prior_vector,
    select_validation_f1_threshold,
)
from murshid804.protocol_enrichment import (
    PROTOCOL_FEATURE_NAMES,
    compute_train_sponsor_priors,
    extract_protocol_feature_vector,
)


def load_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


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


def fit_tabular_ensemble(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Any]:
    """Train a calibrated 3-model tabular ensemble (HGB + ExtraTrees + L2-LogReg)."""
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

    p_va_hgb = hgb.predict_proba(X_va)[:, 1]
    p_va_et = et.predict_proba(X_va)[:, 1]
    p_va_lr = lr.predict_proba(X_va)[:, 1]

    p_te_hgb = hgb.predict_proba(X_te)[:, 1]
    p_te_et = et.predict_proba(X_te)[:, 1]
    p_te_lr = lr.predict_proba(X_te)[:, 1]

    # Fit convex blend strictly on validation Brier score
    w_tree, _ = fit_convex_fusion_weight(y_va.tolist(), p_va_hgb.tolist(), p_va_et.tolist(), objective="brier")
    p_va_tree = np.array(apply_convex_fusion(p_va_hgb.tolist(), p_va_et.tolist(), w_tree))
    p_te_tree = np.array(apply_convex_fusion(p_te_hgb.tolist(), p_te_et.tolist(), w_tree))

    w_ens, _ = fit_convex_fusion_weight(y_va.tolist(), p_va_tree.tolist(), p_va_lr.tolist(), objective="brier")
    p_va = np.array(apply_convex_fusion(p_va_tree.tolist(), p_va_lr.tolist(), w_ens))
    p_te = np.array(apply_convex_fusion(p_te_tree.tolist(), p_te_lr.tolist(), w_ens))

    return p_va, p_te, hgb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3A: Multiscale 5-Scale Hybrid + Scale Ablations.")
    parser.add_argument("--phase", choices=["I", "II", "III"], default="I")
    parser.add_argument("--data-dir", type=Path, default=HINT_DIR / "data")
    parser.add_argument(
        "--sentence-embeddings",
        type=Path,
        default=None,
        help="Defaults to vendor/hint/data/sentence2embedding_phase_<PHASE>_pubmedbert.pkl",
    )
    parser.add_argument(
        "--protein-embeddings",
        type=Path,
        default=None,
        help="Defaults to vendor/hint/data/nctid2protein_embedding_phase_<PHASE>.pkl",
    )
    parser.add_argument(
        "--protein-metadata",
        type=Path,
        default=None,
        help="Defaults to results/protein_cache/phase_<PHASE>_protein_metadata.json",
    )
    parser.add_argument(
        "--multiscale-features",
        type=Path,
        default=None,
        help="Defaults to results/multiscale_cache/phase_<PHASE>_multiscale.json",
    )
    parser.add_argument(
        "--gnn-dir",
        type=Path,
        default=None,
        help="Directory with Protein-HINT v2 valid_signals_seed*.json & test_signals_seed*.json",
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=None,
        help="Optional external held-out test CSV (e.g. Stage 4 tier1_verified_trials.csv) instead of phase_<PHASE>_test.csv",
    )
    parser.add_argument(
        "--protocol-cache",
        type=Path,
        default=None,
        help="Optional ctgov_v2_protocol_cache.json from build_protocol_enrichment.py (auto-detected if present).",
    )
    parser.add_argument(
        "--protocol-embeddings",
        type=Path,
        default=None,
        help="Optional nctid2protocol_pubmedbert.pkl from build_protocol_enrichment.py (auto-detected if present).",
    )
    parser.add_argument(
        "--protocol-mode",
        choices=["full", "immutable", "none"],
        default="full",
        help="Protocol feature mode: full (default), immutable (exclude mutable sites/countries/DMC/arms/summary), or none.",
    )
    parser.add_argument("--svd-dim", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir or (PROJECT_DIR / "results" / "multiscale_hybrid" / f"phase_{args.phase}")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = [r for r in load_rows(args.data_dir / f"phase_{args.phase}_train.csv") if str(r.get("label", "")).strip() in {"0", "1"}]
    valid_rows = [r for r in load_rows(args.data_dir / f"phase_{args.phase}_valid.csv") if str(r.get("label", "")).strip() in {"0", "1"}]
    test_path = args.test_csv or (args.data_dir / f"phase_{args.phase}_test.csv")
    test_rows = [r for r in load_rows(test_path) if str(r.get("label", "")).strip() in {"0", "1"}]

    y_tr = np.array([int(r["label"]) for r in train_rows], dtype=int)
    y_va = np.array([int(r["label"]) for r in valid_rows], dtype=int)
    y_te = np.array([int(r["label"]) for r in test_rows], dtype=int)

    sent_path = args.sentence_embeddings or (
        args.data_dir / f"sentence2embedding_phase_{args.phase}_pubmedbert.pkl"
    )
    prot_pkl = args.protein_embeddings or (
        args.data_dir / f"nctid2protein_embedding_phase_{args.phase}.pkl"
    )
    meta_path = args.protein_metadata or (
        PROJECT_DIR / "results" / "protein_cache" / f"phase_{args.phase}_protein_metadata.json"
    )
    ms_path = args.multiscale_features or (
        PROJECT_DIR / "results" / "multiscale_cache" / f"phase_{args.phase}_multiscale.json"
    )
    gnn_dir = args.gnn_dir or (
        PROJECT_DIR / "results" / "multiseed" / f"protein_hint_v2_phase_{args.phase}"
    )
    proto_cache_path = args.protocol_cache or (
        PROJECT_DIR / "results" / "protocol_cache" / "ctgov_v2_protocol_cache.json"
    )
    proto_emb_path = args.protocol_embeddings or (
        PROJECT_DIR / "results" / "protocol_cache" / "nctid2protocol_pubmedbert.pkl"
    )

    print(f"Phase {args.phase} splits: train={len(train_rows)}, valid={len(valid_rows)}, test={len(test_rows)} | protocol_mode={args.protocol_mode}")

    # Load cached embeddings & metadata
    sentence2vec = {}
    if sent_path.exists():
        with sent_path.open("rb") as stream:
            sentence2vec = pickle.load(stream)
    prot_embs, prot_dim = load_trial_protein_embeddings(prot_pkl) if prot_pkl.exists() else ({}, 0)
    protein_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    ms_data = json.loads(ms_path.read_text(encoding="utf-8")) if ms_path.exists() else {}
    protocol_cache = (
        json.loads(proto_cache_path.read_text(encoding="utf-8"))
        if (args.protocol_mode != "none" and proto_cache_path.exists())
        else {}
    )
    protocol_embs: Dict[str, Any] = {}
    if args.protocol_mode == "full" and proto_emb_path.exists():
        with proto_emb_path.open("rb") as stream:
            protocol_embs = pickle.load(stream)

    has_protocol_scale = (args.protocol_mode != "none") and bool(protocol_cache) and (
        sum(1 for r in train_rows if r["nctid"] in protocol_cache) >= 0.5 * max(len(train_rows), 1)
    )
    if has_protocol_scale:
        print(
            f"Loaded Scale 5+ pre-start protocol metadata ({args.protocol_mode}): {len(protocol_cache):,} trials | "
            f"protocol PubMedBERT embeddings: {len(protocol_embs):,}"
        )

    # Fit train-only Bayesian priors (zero test leakage)
    target_priors = compute_train_target_priors(
        [r["nctid"] for r in train_rows], y_tr.tolist(), protein_meta, smoothing_m=5.0
    )
    icd_priors = compute_train_icd_priors(train_rows, smoothing_m=10.0)
    sponsor_priors = (
        compute_train_sponsor_priors(train_rows, protocol_cache, smoothing_m=8.0)
        if has_protocol_scale
        else {}
    )

    def build_blocks(rows: List[Dict[str, str]], is_train: bool = False):
        s1_physc = np.array([extract_rdkit_physchem_features(r.get("smiless", "")) for r in rows], dtype=np.float32)
        s1_fp = np.stack([extract_morgan_fp_mean(r.get("smiless", "")) for r in rows], axis=0)
        s2_prior = np.array(
            [
                extract_trial_prior_vector(
                    r["nctid"],
                    protein_meta,
                    target_priors,
                    has_embedding=(r["nctid"] in prot_embs),
                    exclude_label=(int(r["label"]) if is_train else None),
                )
                for r in rows
            ],
            dtype=np.float32,
        )
        if prot_dim > 0:
            s2_esm = np.stack(
                [
                    prot_embs[r["nctid"]].numpy()
                    if r["nctid"] in prot_embs
                    else np.zeros(prot_dim, dtype=np.float32)
                    for r in rows
                ],
                axis=0,
            )
        else:
            s2_esm = np.zeros((len(rows), 1), dtype=np.float32)

        ms_all = np.array(
            [
                (ms_data.get(r["nctid"]) or {}).get("features", [0.0] * len(MULTISCALE_FEATURE_NAMES))
                for r in rows
            ],
            dtype=np.float32,
        )
        s3_pathway = ms_all[:, 0:3]  # pathway_count, ppi_degree, ppi_score
        s4_safety = ms_all[:, 3:5]   # safety_liabilities, lof_intolerance
        s5_genetics = ms_all[:, 5:8] # sm_tract, ab_tract, disease_genetic_match
        s5_clin = np.array(
            [
                extract_clinical_protocol_features(
                    r, icd_priors, exclude_label=(int(r["label"]) if is_train else None)
                )
                for r in rows
            ],
            dtype=np.float32,
        )
        s5_text = np.stack(
            [protocol_mean_embedding(r.get("criteria", ""), sentence2vec) for r in rows], axis=0
        )
        s5p_struct = np.array(
            [
                extract_protocol_feature_vector(
                    r["nctid"],
                    protocol_cache,
                    sponsor_priors,
                    exclude_label=(int(r["label"]) if is_train else None),
                    strict_immutable_only=(args.protocol_mode == "immutable"),
                )
                for r in rows
            ],
            dtype=np.float32,
        )
        if protocol_embs:
            sample_vec = next(iter(protocol_embs.values()))
            pdim = int(np.asarray(sample_vec).reshape(-1).shape[0])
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
        return s1_physc, s1_fp, s2_prior, s2_esm, s3_pathway, s4_safety, s5_genetics, s5_clin, s5_text, s5p_struct, s5p_text

    tr_b = build_blocks(train_rows, is_train=True)
    va_b = build_blocks(valid_rows, is_train=False)
    te_b = build_blocks(test_rows, is_train=False)

    # Train-only SVD compression for high-dim Morgan, ESM-2, PubMedBERT, and Protocol blocks
    fp_tr, (fp_va, fp_te) = fit_svd_transform(tr_b[1], [va_b[1], te_b[1]], args.svd_dim)
    esm_tr, (esm_va, esm_te) = fit_svd_transform(tr_b[3], [va_b[3], te_b[3]], args.svd_dim)
    txt_tr, (txt_va, txt_te) = fit_svd_transform(tr_b[8], [va_b[8], te_b[8]], args.svd_dim)
    ptxt_tr, (ptxt_va, ptxt_te) = fit_svd_transform(tr_b[10], [va_b[10], te_b[10]], max(args.svd_dim, 24))

    scale_blocks = {
        "S1_mol": (
            np.hstack([tr_b[0], fp_tr]),
            np.hstack([va_b[0], fp_va]),
            np.hstack([te_b[0], fp_te]),
            SCALE1_PHYSC_NAMES + [f"s1_morgan_svd_{i}" for i in range(fp_tr.shape[1])],
        ),
        "S2_prot": (
            np.hstack([tr_b[2], esm_tr]),
            np.hstack([va_b[2], esm_va]),
            np.hstack([te_b[2], esm_te]),
            ["s2_has_target", "s2_log_num_targets", "s2_target_rate_delta", "s2_target_log_freq"]
            + [f"s2_esm_svd_{i}" for i in range(esm_tr.shape[1])],
        ),
        "S3_path": (tr_b[4], va_b[4], te_b[4], MULTISCALE_FEATURE_NAMES[0:3]),
        "S4_safe": (tr_b[5], va_b[5], te_b[5], MULTISCALE_FEATURE_NAMES[3:5]),
        "S5_gen": (tr_b[6], va_b[6], te_b[6], MULTISCALE_FEATURE_NAMES[5:8]),
        "S5_clin": (
            np.hstack([tr_b[7], txt_tr]),
            np.hstack([va_b[7], txt_va]),
            np.hstack([te_b[7], txt_te]),
            SCALE5_CLINICAL_NAMES + [f"s5_pubmed_svd_{i}" for i in range(txt_tr.shape[1])],
        ),
        "S5p_proto": (
            np.hstack([tr_b[9], ptxt_tr]),
            np.hstack([va_b[9], ptxt_va]),
            np.hstack([te_b[9], ptxt_te]),
            PROTOCOL_FEATURE_NAMES + [f"s5p_proto_pubmed_svd_{i}" for i in range(ptxt_tr.shape[1])],
        ),
    }

    def concat_scales(keys: Sequence[str]):
        X_tr = np.hstack([scale_blocks[k][0] for k in keys])
        X_va = np.hstack([scale_blocks[k][1] for k in keys])
        X_te = np.hstack([scale_blocks[k][2] for k in keys])
        names = [nm for k in keys for nm in scale_blocks[k][3]]
        return X_tr, X_va, X_te, names

    ablation_configs = [
        ("GBDT Scale 1+5 (Mol + Clinical)", ["S1_mol", "S5_clin"]),
        ("GBDT + Scale 2 (+Protein ESM-2)", ["S1_mol", "S5_clin", "S2_prot"]),
        ("GBDT + Scale 3 (+Pathway/PPI)", ["S1_mol", "S5_clin", "S2_prot", "S3_path"]),
        ("GBDT + Scale 4 (+Safety/LoF)", ["S1_mol", "S5_clin", "S2_prot", "S3_path", "S4_safe"]),
        ("GBDT Scales 1-5 (All Biology)", ["S1_mol", "S5_clin", "S2_prot", "S3_path", "S4_safe", "S5_gen"]),
    ]
    if has_protocol_scale:
        ablation_configs.append(
            (
                "GBDT Scales 1-5 + Protocol Design (Scale 5+)",
                ["S1_mol", "S5_clin", "S2_prot", "S3_path", "S4_safe", "S5_gen", "S5p_proto"],
            )
        )

    reports: Dict[str, Dict[str, Any]] = {}
    ablation_test_probs: Dict[str, List[float]] = {}
    full_va_probs = None
    full_te_probs = None
    full_hgb = None
    full_X_va = None
    full_names: List[str] = []

    for label_name, keys in ablation_configs:
        X_tr, X_va, X_te, names = concat_scales(keys)
        p_va, p_te, hgb = fit_tabular_ensemble(X_tr, y_tr, X_va, y_va, X_te)
        val_thr, _ = select_validation_f1_threshold(y_va.tolist(), p_va.tolist())
        rep = evaluate_predictions_report(args.phase, y_te.tolist(), p_te.tolist(), bootstrap=args.bootstrap)
        rep["val_tuned_threshold"] = round(val_thr, 4)
        rep["test_f1_at_val_threshold"] = round(
            compute_binary_metrics_pure(y_te.tolist(), p_te.tolist(), threshold=val_thr)["f1_at_0_5"], 4
        )
        reports[label_name] = rep
        ablation_test_probs[label_name] = [round(float(x), 6) for x in p_te.tolist()]
        if label_name.startswith("GBDT Scales 1-5"):
            full_va_probs, full_te_probs, full_hgb, full_X_va, full_names = p_va, p_te, hgb, X_va, names

    # Permutation importance on validation split (zero test leakage)
    perm_top: List[Dict[str, Any]] = []
    if full_hgb is not None and full_X_va is not None:
        perm = permutation_importance(full_hgb, full_X_va, y_va, scoring="average_precision", n_repeats=10, random_state=42)
        order = np.argsort(perm.importances_mean)[::-1][:15]
        for idx in order:
            perm_top.append(
                {
                    "feature": full_names[int(idx)],
                    "mean_pr_auc_drop": round(float(perm.importances_mean[idx]), 5),
                    "std": round(float(perm.importances_std[idx]), 5),
                }
            )

    # Fuse with multi-seed Protein-HINT v2 ensemble if signals exist
    val_sig_files = sorted(gnn_dir.glob("valid_signals_seed*.json"))
    test_sig_files = sorted(gnn_dir.glob("test_signals_seed*.json"))
    hybrid_va_probs = full_va_probs
    hybrid_te_probs = full_te_probs

    fused_with_gnn = False
    if val_sig_files and test_sig_files:
        val_sigs = [json.loads(p.read_text(encoding="utf-8")) for p in val_sig_files]
        test_sigs = [json.loads(p.read_text(encoding="utf-8")) for p in test_sig_files]
        gnn_test_overlap = sum(1 for r in test_rows if any(r["nctid"] in s for s in test_sigs))
        if gnn_test_overlap >= 0.8 * max(len(test_rows), 1):
            fused_with_gnn = True
            va_agg = aggregate_multiseed_signals(val_sigs, [r["nctid"] for r in valid_rows])
            te_agg = aggregate_multiseed_signals(test_sigs, [r["nctid"] for r in test_rows])

            p_va_gnn = np.array([va_agg[r["nctid"]]["gnn_prob_mean"] for r in valid_rows])
            p_te_gnn = np.array([te_agg[r["nctid"]]["gnn_prob_mean"] for r in test_rows])

            gnn_thr, _ = select_validation_f1_threshold(y_va.tolist(), p_va_gnn.tolist())
            gnn_rep = evaluate_predictions_report(args.phase, y_te.tolist(), p_te_gnn.tolist(), bootstrap=args.bootstrap)
            gnn_rep["num_seeds"] = len(test_sig_files)
            gnn_rep["val_tuned_threshold"] = round(gnn_thr, 4)
            gnn_rep["test_f1_at_val_threshold"] = round(
                compute_binary_metrics_pure(y_te.tolist(), p_te_gnn.tolist(), threshold=gnn_thr)["f1_at_0_5"], 4
            )
            reports[f"Protein-HINT v2 ({len(test_sig_files)}-seed ens)"] = gnn_rep
            ablation_test_probs[f"Protein-HINT v2 ({len(test_sig_files)}-seed ens)"] = [
                round(float(x), 6) for x in p_te_gnn.tolist()
            ]

            # Convex fusion (strictly fitted on validation split)
            w_gnn, val_brier = fit_convex_fusion_weight(
                y_va.tolist(), p_va_gnn.tolist(), full_va_probs.tolist(), objective="brier"
            )
            hybrid_va_probs = np.array(apply_convex_fusion(p_va_gnn.tolist(), full_va_probs.tolist(), w_gnn))
            hybrid_te_probs = np.array(apply_convex_fusion(p_te_gnn.tolist(), full_te_probs.tolist(), w_gnn))

            hyb_thr, _ = select_validation_f1_threshold(y_va.tolist(), hybrid_va_probs.tolist())
            hyb_rep = evaluate_predictions_report(
                args.phase, y_te.tolist(), hybrid_te_probs.tolist(), bootstrap=args.bootstrap
            )
            hyb_rep["weight_protein_hint_v2"] = round(w_gnn, 4)
            hyb_rep["weight_multiscale_gbdt"] = round(1.0 - w_gnn, 4)
            hyb_rep["val_brier_objective"] = round(val_brier, 5)
            hyb_rep["val_tuned_threshold"] = round(hyb_thr, 4)
            hyb_rep["test_f1_at_val_threshold"] = round(
                compute_binary_metrics_pure(y_te.tolist(), hybrid_te_probs.tolist(), threshold=hyb_thr)["f1_at_0_5"], 4
            )
            reports["Murshid804 Hybrid (v2 + 5-Scale GBDT)"] = hyb_rep
            ablation_test_probs["Murshid804 Hybrid (v2 + 5-Scale GBDT)"] = [
                round(float(x), 6) for x in hybrid_te_probs.tolist()
            ]

            # Export enriched hybrid signals for local Kev / TypeSafe Jev decision layer
            def export_signals(rows, probs, agg_map, out_file: Path):
                payload = {}
                for r, p in zip(rows, probs.tolist()):
                    nid = r["nctid"]
                    g = agg_map[nid]
                    payload[nid] = {
                        "nctid": nid,
                        "label": int(r["label"]),
                        "prob_calibrated": round(float(p), 6),
                        "prob_raw": round(float(p), 6),
                        "gnn_prob_mean": round(float(g["gnn_prob_mean"]), 6),
                        "gnn_prob_std": round(float(g["gnn_prob_std"]), 6),
                        "has_protein_target": bool(nid in prot_embs),
                        "attn_dti_to_final": round(float(g["gnn_dti_cos_mean"]), 4),
                        "attn_pk_to_final": round(float(g["gnn_pk_attn_mean"]), 4),
                        "attn_protein_disease_to_aug": round(float(g["gnn_pd_cos_mean"]), 4),
                    }
                out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            export_signals(valid_rows, hybrid_va_probs, va_agg, out_dir / "valid_hybrid_signals.json")
            export_signals(test_rows, hybrid_te_probs, te_agg, out_dir / "test_hybrid_signals.json")
        else:
            print(
                f"Note: GNN signals cover {gnn_test_overlap}/{len(test_rows)} test trials (<80%); "
                "exporting 5-Scale Multiscale GBDT signals without GNN fusion."
            )

    if not fused_with_gnn and full_va_probs is not None and full_te_probs is not None:
        def export_gbdt_signals(rows, probs, out_file: Path):
            payload = {}
            for r, p in zip(rows, probs.tolist()):
                nid = r["nctid"]
                payload[nid] = {
                    "nctid": nid,
                    "label": int(r["label"]),
                    "prob_calibrated": round(float(p), 6),
                    "prob_raw": round(float(p), 6),
                    "has_protein_target": bool(nid in prot_embs),
                }
            out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        export_gbdt_signals(valid_rows, full_va_probs, out_dir / "valid_hybrid_signals.json")
        export_gbdt_signals(test_rows, full_te_probs, out_dir / "test_hybrid_signals.json")

    # Save full report, per-trial test probabilities (for DeLong tests), & markdown table
    (out_dir / "multiscale_hybrid_report.json").write_text(
        json.dumps({"reports": reports, "top_validation_features": perm_top}, indent=2), encoding="utf-8"
    )
    (out_dir / "ablation_test_probs.json").write_text(
        json.dumps(
            {
                "nctids": [r["nctid"] for r in test_rows],
                "labels": y_te.tolist(),
                "probs": ablation_test_probs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        f"# Phase {args.phase} Stage 3A: Multiscale Biological Hybrid & Scale Ablation",
        "",
        "| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | F1 (Val-Thr) | Brier | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, rep in reports.items():
        m = rep["metrics"]
        lines.append(
            f"| {name} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | "
            f"{m['f1_at_0_5']:.4f} | {rep.get('test_f1_at_val_threshold', 0.0):.4f} | "
            f"{m['brier_score']:.4f} | {m['ece']:.4f} |"
        )
    if perm_top:
        lines.extend(["", "## Top 10 Validation Features (PR-AUC Permutation Importance)", ""])
        for item in perm_top[:10]:
            lines.append(f"- `{item['feature']}`: `+{item['mean_pr_auc_drop']:.5f}` (±{item['std']:.5f})")

    md_text = "\n".join(lines) + "\n"
    (out_dir / "multiscale_hybrid_table.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text)


if __name__ == "__main__":
    main()
