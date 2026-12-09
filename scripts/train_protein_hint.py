#!/usr/bin/env python3
"""Train and evaluate Protein-HINT (16-node Hierarchical Interaction Network).

Produces:
  - Best validation checkpoint (with fitted temperature scaling)
  - valid_predictions_seed<S>.pkl & test_predictions_seed<S>.pkl
  - valid_signals_seed<S>.json & test_signals_seed<S>.json (inputs for Jev)
  - evaluation_seed<S>.json (PR-AUC, ROC-AUC, F1, Brier, ECE + 95% bootstrap CIs)
"""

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
from typing import Dict, List, Optional, Tuple

PROJECT_DIR = Path(__file__).resolve().parents[1]
HINT_DIR = PROJECT_DIR / "vendor" / "hint"
sys.path.insert(0, str(PROJECT_DIR / "src"))
sys.path.insert(0, str(HINT_DIR))

import numpy as np
import torch
from torch.utils import data
from torch.utils.data.dataloader import default_collate

from murshid804.evaluation import evaluate_predictions_report
from murshid804.protein_encode import ProteinEmbeddingEncoder, load_trial_protein_embeddings
from murshid804.protein_hint_model import ProteinHINTModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_icd_ancestors_from_csvs(csv_paths: List[Path], cache_pkl: Path) -> Dict[str, List[str]]:
    """Build or load icdcode2ancestor dict without requiring raw_data.csv."""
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


class ProteinTrialDataset(data.Dataset):
    """Dataset returning HINT's 3 modalities + ESM-2 target protein vector & mask."""

    def __init__(
        self,
        csv_path: Path,
        protein_embeddings: Dict[str, torch.Tensor],
        protein_dim: int,
    ) -> None:
        with csv_path.open("r", encoding="utf-8") as stream:
            rows = list(csv.reader(stream))[1:]

        self.nctid_lst = [row[0] for row in rows]
        self.label_lst = [int(row[3]) for row in rows]
        self.icdcode_lst = [row[6] for row in rows]
        self.smiles_lst = [row[8] for row in rows]
        self.criteria_lst = [row[9] for row in rows]
        self.protein_embeddings = protein_embeddings
        self.protein_dim = protein_dim

    def __len__(self) -> int:
        return len(self.nctid_lst)

    def __getitem__(self, index: int):
        nctid = self.nctid_lst[index]
        if nctid in self.protein_embeddings:
            pvec = self.protein_embeddings[nctid]
            pmask = 1.0
        else:
            pvec = torch.zeros(self.protein_dim, dtype=torch.float32)
            pmask = 0.0
        return (
            nctid,
            self.label_lst[index],
            self.smiles_lst[index],
            self.icdcode_lst[index],
            self.criteria_lst[index],
            pvec,
            pmask,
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
        prot_masks = torch.tensor([x[6] for x in batch], dtype=torch.float32)
        return nctids, labels, smiles, icdcodes, criteria, prot_vecs, prot_masks

    return collate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & evaluate Protein-HINT.")
    parser.add_argument("--phase", choices=["I", "II", "III"], default="I")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--impute-loss-weight", type=float, default=0.1)
    parser.add_argument("--global-embed-size", type=int, default=50)
    parser.add_argument("--gnn-hidden-size", type=int, default=50)
    parser.add_argument("--gnn-dropout", type=float, default=0.4)
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=HINT_DIR / "data",
    )
    parser.add_argument(
        "--sentence-embeddings",
        type=Path,
        default=HINT_DIR / "data" / "sentence2embedding_phase_I_pubmedbert.pkl",
    )
    parser.add_argument(
        "--protein-embeddings",
        type=Path,
        default=None,
        help="Path to nctid2protein_embedding_phase_<PHASE>.pkl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "results" / "protein_hint" / "phase_I",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    args.output_dir = args.output_dir.resolve()
    args.data_dir = args.data_dir.resolve()
    args.sentence_embeddings = args.sentence_embeddings.resolve()
    os.environ["HINT_SENTENCE_EMBEDDINGS"] = str(args.sentence_embeddings)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"Protein-HINT | phase={args.phase} | seed={args.seed} | device={device}")

    train_csv = args.data_dir / f"phase_{args.phase}_train.csv"
    valid_csv = args.data_dir / f"phase_{args.phase}_valid.csv"
    test_csv = args.data_dir / f"phase_{args.phase}_test.csv"

    protein_pkl = (
        args.protein_embeddings.resolve()
        if args.protein_embeddings is not None
        else (args.data_dir / f"nctid2protein_embedding_phase_{args.phase}.pkl").resolve()
    )
    protein_embeddings, protein_dim = load_trial_protein_embeddings(protein_pkl)
    print(f"Loaded protein embeddings: {len(protein_embeddings):,} trials, dim={protein_dim}")

    with args.sentence_embeddings.open("rb") as stream:
        sentence2vec = pickle.load(stream)
    print(f"Loaded sentence embeddings: {len(sentence2vec):,} sentences")

    # Change working directory to vendor/hint so upstream relative paths (ADMET, save_model) work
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
        train_ds = ProteinTrialDataset(train_csv, protein_embeddings, protein_dim)
        valid_ds = ProteinTrialDataset(valid_csv, protein_embeddings, protein_dim)
        test_ds = ProteinTrialDataset(test_csv, protein_embeddings, protein_dim)

        train_loader = data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
        valid_loader = data.DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
        test_loader = data.DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

        mpnn_model = MPNN(mpnn_hidden_size=args.global_embed_size, mpnn_depth=3, device=device)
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

        gram_model = GRAM(embedding_dim=args.global_embed_size, icdcode2ancestor=icdcode2ancestor, device=device)
        protocol_model = Protocol_Embedding(output_dim=args.global_embed_size, highway_num=3, device=device)
        protein_model = ProteinEmbeddingEncoder(
            input_dim=protein_dim,
            output_dim=args.global_embed_size,
            molecule_dim=args.global_embed_size,
            disease_dim=args.global_embed_size,
            highway_num=2,
            device=device,
        )

        model = ProteinHINTModel(
            molecule_encoder=mpnn_model,
            disease_encoder=gram_model,
            protocol_encoder=protocol_model,
            protein_encoder=protein_model,
            device=device,
            global_embed_size=args.global_embed_size,
            highway_num_layer=2,
            gnn_hidden_size=args.gnn_hidden_size,
            gnn_dropout=args.gnn_dropout,
            epoch=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            impute_loss_weight=args.impute_loss_weight,
            prefix_name=f"phase_{args.phase}_protein_hint_seed{args.seed}",
        )
        model.init_pretrain(admet_model)
        history = model.fit(train_loader, valid_loader)

        _, val_preds, val_signals, _, _ = model.predict_with_signals(valid_loader)
        _, test_preds, test_signals, test_labels, test_probs = model.predict_with_signals(test_loader)

        ckpt_path = args.output_dir / f"protein_hint_seed{args.seed}.ckpt"
        torch.save(model.state_dict(), ckpt_path)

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
        report["protein_coverage_test"] = sum(
            1 for s in test_signals.values() if s["has_protein_target"]
        ) / max(len(test_signals), 1)

        eval_path = args.output_dir / f"evaluation_seed{args.seed}.json"
        eval_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report["metrics"], indent=2))
        print(f"Saved evaluation report: {eval_path}")
    finally:
        os.chdir(orig_cwd)


if __name__ == "__main__":
    main()
