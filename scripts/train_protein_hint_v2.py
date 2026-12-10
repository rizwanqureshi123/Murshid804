#!/usr/bin/env python3
"""Train and evaluate Protein-HINT v2 (Lean 13-node HINT + Gated Residual Protein/DTI Branch)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_DIR = Path(__file__).resolve().parents[1]
HINT_DIR = PROJECT_DIR / "vendor" / "hint"
sys.path.insert(0, str(PROJECT_DIR / "src"))
sys.path.insert(0, str(HINT_DIR))

import numpy as np
import torch
from torch.utils import data
from torch.utils.data.dataloader import default_collate

from murshid804.evaluation import compute_binary_metrics_pure, evaluate_predictions_report
from murshid804.protein_encode import load_trial_protein_embeddings
from murshid804.protein_hint_v2 import (
    ProteinHINTv2Model,
    compute_train_target_priors,
    extract_trial_prior_vector,
    fit_train_protein_pca,
    select_validation_f1_threshold,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_icd_ancestors_from_csvs(csv_paths: List[Path], cache_pkl: Path) -> Dict[str, List[str]]:
    if cache_pkl.exists():
        with cache_pkl.open("rb") as stream:
            return pickle.load(stream)
    from HINT.icdcode_encode import find_ancestor_for_icdcode, text_2_lst_of_lst

    all_codes = set()
    for path in csv_paths:
        with path.open("r", encoding="utf-8") as stream:
            for row in list(csv.reader(stream))[1:]:
                for group in text_2_lst_of_lst(row[6]):
                    all_codes.update(group)
    icdcode2ancestor: Dict[str, List[str]] = defaultdict(list)
    for code in sorted(all_codes):
        find_ancestor_for_icdcode(code, icdcode2ancestor)
    cache_pkl.parent.mkdir(parents=True, exist_ok=True)
    with cache_pkl.open("wb") as stream:
        pickle.dump(icdcode2ancestor, stream)
    return icdcode2ancestor


class ProteinV2Dataset(data.Dataset):
    def __init__(
        self,
        csv_path: Path,
        pca_embeddings: Dict[str, torch.Tensor],
        pca_dim: int,
        protein_metadata: Dict[str, List[Dict[str, Any]]],
        priors: Dict[str, Any],
        multiscale_features: Optional[Dict[str, Dict[str, Any]]] = None,
        multiscale_dim: int = 0,
        is_train: bool = False,
    ) -> None:
        with csv_path.open("r", encoding="utf-8") as stream:
            rows = list(csv.reader(stream))[1:]

        self.nctid_lst = [row[0] for row in rows]
        self.label_lst = [int(row[3]) for row in rows]
        self.icdcode_lst = [row[6] for row in rows]
        self.smiles_lst = [row[8] for row in rows]
        self.criteria_lst = [row[9] for row in rows]
        self.pca_embeddings = pca_embeddings
        self.pca_dim = pca_dim
        self.protein_metadata = protein_metadata
        self.priors = priors
        self.multiscale_features = multiscale_features or {}
        self.multiscale_dim = multiscale_dim
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.nctid_lst)

    def __getitem__(self, index: int):
        nctid = self.nctid_lst[index]
        has_emb = nctid in self.pca_embeddings
        pvec = self.pca_embeddings[nctid] if has_emb else torch.zeros(self.pca_dim, dtype=torch.float32)
        base_prior = extract_trial_prior_vector(
            nctid,
            self.protein_metadata,
            self.priors,
            has_embedding=has_emb,
            exclude_label=(self.label_lst[index] if self.is_train else None),
        )
        if self.multiscale_dim > 0:
            ms_rec = self.multiscale_features.get(nctid) or {}
            ms_feats = list(ms_rec.get("features") or [0.0] * self.multiscale_dim)
            if len(ms_feats) < self.multiscale_dim:
                ms_feats.extend([0.0] * (self.multiscale_dim - len(ms_feats)))
            base_prior = base_prior + ms_feats[: self.multiscale_dim]
        prior_vec = torch.tensor(base_prior, dtype=torch.float32)
        return (
            nctid,
            self.label_lst[index],
            self.smiles_lst[index],
            self.icdcode_lst[index],
            self.criteria_lst[index],
            pvec,
            prior_vec,
        )


def make_collate_fn(sentence2vec: Dict[str, torch.Tensor]):
    from HINT.dataloader import icdcode_text_2_lst_of_lst, smiles_txt_to_lst
    from HINT.protocol_encode import protocol2feature

    def collate(batch):
        nctids = [x[0] for x in batch]
        labels = default_collate([int(x[1]) for x in batch])
        smiles = [smiles_txt_to_lst(x[2]) for x in batch]
        icdcodes = [icdcode_text_2_lst_of_lst(x[3]) for x in batch]
        criteria = [protocol2feature(x[4], sentence2vec) for x in batch]
        prot_vecs = torch.stack([x[5] for x in batch], dim=0)
        prior_vecs = torch.stack([x[6] for x in batch], dim=0)
        return nctids, labels, smiles, icdcodes, criteria, prot_vecs, prior_vecs

    return collate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & evaluate Protein-HINT v2 (with optional multiscale biology).")
    parser.add_argument("--phase", choices=["I", "II", "III"], default="I")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pca-dim", type=int, default=32)
    parser.add_argument("--smoothing-m", type=float, default=5.0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--data-dir", type=Path, default=HINT_DIR / "data")
    parser.add_argument(
        "--sentence-embeddings",
        type=Path,
        default=HINT_DIR / "data" / "sentence2embedding_phase_I_pubmedbert.pkl",
    )
    parser.add_argument("--protein-embeddings", type=Path, default=None)
    parser.add_argument("--protein-metadata", type=Path, default=None)
    parser.add_argument(
        "--multiscale-features",
        type=Path,
        default=None,
        help="Optional phase_<PHASE>_multiscale.json from build_multiscale_features.py (auto-detected if present).",
    )
    parser.add_argument("--disable-multiscale", action="store_true", help="Ignore multiscale features even if cached.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "results" / "multiseed" / "protein_hint_v2_phase_I",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.device == "cpu":
        num_threads = int(os.environ.get("HINT_NUM_THREADS", "4"))
        torch.set_num_threads(max(1, num_threads))

    args.output_dir = args.output_dir.resolve()
    args.data_dir = args.data_dir.resolve()
    args.sentence_embeddings = args.sentence_embeddings.resolve()
    os.environ["HINT_SENTENCE_EMBEDDINGS"] = str(args.sentence_embeddings)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"Protein-HINT v2 | phase={args.phase} | seed={args.seed} | device={device}")

    train_csv = args.data_dir / f"phase_{args.phase}_train.csv"
    valid_csv = args.data_dir / f"phase_{args.phase}_valid.csv"
    test_csv = args.data_dir / f"phase_{args.phase}_test.csv"

    protein_pkl = (
        args.protein_embeddings.resolve()
        if args.protein_embeddings is not None
        else (args.data_dir / f"nctid2protein_embedding_phase_{args.phase}.pkl").resolve()
    )
    meta_path = (
        args.protein_metadata.resolve()
        if args.protein_metadata is not None
        else (PROJECT_DIR / "results" / "protein_cache" / f"phase_{args.phase}_protein_metadata.json").resolve()
    )
    ms_path = (
        args.multiscale_features.resolve()
        if args.multiscale_features is not None
        else (PROJECT_DIR / "results" / "multiscale_cache" / f"phase_{args.phase}_multiscale.json").resolve()
    )

    raw_protein_embeddings, raw_dim = load_trial_protein_embeddings(protein_pkl)
    protein_metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    multiscale_features: Dict[str, Dict[str, Any]] = {}
    multiscale_dim = 0
    if not args.disable_multiscale and ms_path.exists():
        multiscale_features = json.loads(ms_path.read_text(encoding="utf-8"))
        sample = next(iter(multiscale_features.values()), None)
        if sample and sample.get("features"):
            multiscale_dim = len(sample["features"])
        print(f"Loaded multiscale Scales 3-5 features: {len(multiscale_features):,} trials, dim={multiscale_dim}")
    else:
        print("Multiscale Scales 3-5 features: disabled or not built yet (running Scale 2 protein priors only)")

    with train_csv.open("r", encoding="utf-8") as stream:
        train_rows = list(csv.reader(stream))[1:]
    train_nctids = [r[0] for r in train_rows]
    train_labels = [int(r[3]) for r in train_rows]

    # Fit PCA and Bayesian target priors strictly on training split (zero test leakage)
    pca_embeddings, pca_dim = fit_train_protein_pca(
        train_nctids, raw_protein_embeddings, n_components=args.pca_dim
    )
    priors = compute_train_target_priors(
        train_nctids, train_labels, protein_metadata, smoothing_m=args.smoothing_m
    )
    print(f"Compressed ESM-2 {raw_dim}d -> {pca_dim}d (train-only SVD) | targets tracked: {len(priors['target_counts'])}")

    with args.sentence_embeddings.open("rb") as stream:
        sentence2vec = pickle.load(stream)

    orig_cwd = Path.cwd()
    os.chdir(HINT_DIR)
    try:
        from HINT.dataloader import generate_admet_dataloader_lst
        from HINT.icdcode_encode import GRAM
        from HINT.molecule_encode import ADMET, MPNN
        from HINT.protocol_encode import Protocol_Embedding

        icdcode2ancestor = build_icd_ancestors_from_csvs(
            [train_csv, valid_csv, test_csv],
            HINT_DIR / "data" / "icdcode2ancestor_dict.pkl",
        )

        collate_fn = make_collate_fn(sentence2vec)
        train_ds = ProteinV2Dataset(
            train_csv,
            pca_embeddings,
            pca_dim,
            protein_metadata,
            priors,
            multiscale_features,
            multiscale_dim,
            is_train=True,
        )
        valid_ds = ProteinV2Dataset(
            valid_csv, pca_embeddings, pca_dim, protein_metadata, priors, multiscale_features, multiscale_dim
        )
        test_ds = ProteinV2Dataset(
            test_csv, pca_embeddings, pca_dim, protein_metadata, priors, multiscale_features, multiscale_dim
        )

        train_loader = data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
        valid_loader = data.DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
        test_loader = data.DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

        mpnn_model = MPNN(mpnn_hidden_size=50, mpnn_depth=3, device=device)
        admet_path = HINT_DIR / "save_model" / "admet_model.ckpt"
        admet_path.parent.mkdir(parents=True, exist_ok=True)
        if admet_path.exists():
            admet_model = torch.load(admet_path, map_location=device, weights_only=False)
            admet_model = admet_model.to(device)
            admet_model.set_device(device)
        else:
            admet_loaders = generate_admet_dataloader_lst(batch_size=args.batch_size)
            admet_model = ADMET(
                molecule_encoder=mpnn_model,
                highway_num=2,
                device=device,
                epoch=3,
                lr=5e-4,
                weight_decay=0,
                save_name="admet_",
            )
            admet_model.train([x[0] for x in admet_loaders], [x[1] for x in admet_loaders])
            torch.save(admet_model, admet_path)

        gram_model = GRAM(embedding_dim=50, icdcode2ancestor=icdcode2ancestor, device=device)
        protocol_model = Protocol_Embedding(output_dim=50, highway_num=3, device=device)

        model = ProteinHINTv2Model(
            molecule_encoder=mpnn_model,
            disease_encoder=gram_model,
            protocol_encoder=protocol_model,
            protein_pca_dim=pca_dim,
            prior_dim=4 + multiscale_dim,
            device=device,
            epoch=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            prefix_name=f"phase_{args.phase}_protein_hint_v2_seed{args.seed}",
        )
        model.init_pretrain(admet_model)
        history = model.fit(train_loader, valid_loader)

        _, val_preds, val_signals, val_labels, val_probs = model.predict_with_signals(valid_loader)
        _, test_preds, test_signals, test_labels, test_probs = model.predict_with_signals(test_loader)

        val_thr, val_best_f1 = select_validation_f1_threshold(val_labels, val_probs)
        tuned_test = compute_binary_metrics_pure(test_labels, test_probs, threshold=val_thr)

        torch.save(model.state_dict(), args.output_dir / f"protein_hint_v2_seed{args.seed}.ckpt")
        with (args.output_dir / f"valid_predictions_seed{args.seed}.pkl").open("wb") as stream:
            pickle.dump(val_preds, stream)
        with (args.output_dir / f"test_predictions_seed{args.seed}.pkl").open("wb") as stream:
            pickle.dump(test_preds, stream)
        (args.output_dir / f"valid_signals_seed{args.seed}.json").write_text(
            json.dumps(val_signals, indent=2), encoding="utf-8"
        )
        (args.output_dir / f"test_signals_seed{args.seed}.json").write_text(
            json.dumps(test_signals, indent=2), encoding="utf-8"
        )

        report = evaluate_predictions_report(
            phase=args.phase,
            labels=test_labels,
            probs=test_probs,
            bootstrap=args.bootstrap,
            seed=20260802 + args.seed,
        )
        report["training_seed"] = args.seed
        report["fitted_temperature"] = history["fitted_temperature"][0]
        report["residual_scale_tanh"] = float(torch.tanh(model.residual_scale).detach().cpu().item())
        report["val_tuned_threshold"] = round(val_thr, 4)
        report["val_tuned_f1"] = round(val_best_f1, 4)
        report["test_f1_at_val_threshold"] = round(tuned_test["f1_at_0_5"], 4)
        report["test_precision_at_val_threshold"] = round(tuned_test["precision_at_0_5"], 4)
        report["test_recall_at_val_threshold"] = round(tuned_test["recall_at_0_5"], 4)

        eval_path = args.output_dir / f"evaluation_seed{args.seed}.json"
        eval_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report["metrics"], indent=2))
        print(
            f"Val-tuned threshold={val_thr:.3f} -> Test F1={tuned_test['f1_at_0_5']:.4f} "
            f"(P={tuned_test['precision_at_0_5']:.4f}, R={tuned_test['recall_at_0_5']:.4f}) | "
            f"residual_scale={report['residual_scale_tanh']:.4f}"
        )
    finally:
        os.chdir(orig_cwd)


if __name__ == "__main__":
    main()
