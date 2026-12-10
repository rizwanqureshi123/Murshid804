#!/usr/bin/env python3
"""Build ESM-2 protein target embeddings & metadata for clinical trials.

Maps each trial's drug intervention(s) to target protein UniProt sequences via
ChEMBL + UniProt (cached incrementally so interrupted runs resume cleanly), then
embeds every unique sequence with ESM-2 and saves:
  - vendor/hint/data/nctid2protein_embedding_phase_<PHASE>.pkl
  - results/protein_cache/phase_<PHASE>_protein_metadata.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from murshid804.protein_encode import DEFAULT_ESM_MODEL, embed_protein_sequences_esm2
from murshid804.protein_mapping import (
    ProteinTarget,
    ProteinTargetMapper,
    collect_trial_rows,
    load_custom_protein_map,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ESM-2 target protein embeddings for HINT trials.")
    parser.add_argument("--phase", choices=["I", "II", "III"], default="I")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_DIR / "vendor" / "hint" / "data",
        help="Directory containing phase_<PHASE>_{train,valid,test}.csv",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT_DIR / "results" / "protein_cache",
        help="Directory for ChEMBL/UniProt JSON caches and metadata.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .pkl path (defaults to <data-dir>/nctid2protein_embedding_phase_<PHASE>.pkl).",
    )
    parser.add_argument("--esm-model", type=str, default=DEFAULT_ESM_MODEL)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto if omitted)")
    parser.add_argument("--max-targets-per-drug", type=int, default=8)
    parser.add_argument("--request-delay", type=float, default=0.05)
    parser.add_argument("--api-batch-size", type=int, default=40)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--custom-protein-map",
        type=Path,
        default=None,
        help="Optional local TSV/CSV with columns drug_name/smiles/nctid, uniprot_id, sequence.",
    )
    parser.add_argument("--offline", action="store_true", help="Only use cached/custom mappings.")
    parser.add_argument("--limit", type=int, default=0, help="Optional trial cap for quick smoke tests.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.time()

    csv_files = [
        args.data_dir / f"phase_{args.phase}_train.csv",
        args.data_dir / f"phase_{args.phase}_valid.csv",
        args.data_dir / f"phase_{args.phase}_test.csv",
    ]
    for path in csv_files:
        if not path.exists():
            raise FileNotFoundError(f"Expected split CSV not found: {path}")

    rows = collect_trial_rows(csv_files)
    if args.limit > 0:
        rows = rows[: args.limit]

    custom_map = load_custom_protein_map(args.custom_protein_map) if args.custom_protein_map else None
    mapper = ProteinTargetMapper(
        cache_dir=args.cache_dir,
        request_delay=args.request_delay,
        max_targets_per_drug=args.max_targets_per_drug,
        batch_size=args.api_batch_size,
        max_workers=args.workers,
        custom_map=custom_map,
    )

    # Bulk-prefetch all unique InChIKeys, drug names, and UniProt sequences in parallel batches
    mapper.prefetch_dataset_targets(rows, offline=args.offline, verbose=True)

    from tqdm import tqdm

    trial_targets: Dict[str, List[ProteinTarget]] = {}
    unique_sequences: Dict[str, str] = {}

    for row in tqdm(rows, desc=f"Assembling Phase {args.phase} drug targets"):
        nctid = row["nctid"]
        if nctid in trial_targets:
            continue
        targets = mapper.resolve_trial_targets(
            nctid=nctid,
            raw_drugs=row.get("drugs", ""),
            raw_smiles=row.get("smiless", ""),
            offline=True,
        )
        trial_targets[nctid] = targets
        for tgt in targets:
            if tgt.sequence and tgt.uniprot_id not in unique_sequences:
                unique_sequences[tgt.uniprot_id] = tgt.sequence

    mapper.save_caches()

    mapped_trials = sum(1 for tgts in trial_targets.values() if tgts)
    total_trials = len(trial_targets)
    coverage = 100.0 * mapped_trials / max(total_trials, 1)
    print(f"Trials processed: {total_trials:,}")
    print(f"Trials with >=1 mapped protein target: {mapped_trials:,} ({coverage:.1f}%)")
    print(f"Unique UniProt protein sequences: {len(unique_sequences):,}")

    # Save metadata (without raw FASTA sequences to keep JSON compact for Jev)
    metadata_out = args.cache_dir / f"phase_{args.phase}_protein_metadata.json"
    metadata_payload = {
        nctid: [
            {
                "uniprot_id": t.uniprot_id,
                "gene_symbol": t.gene_symbol,
                "protein_name": t.protein_name,
                "mechanism_of_action": t.mechanism_of_action,
                "sequence_length": len(t.sequence),
                "source": t.source,
            }
            for t in tgts
        ]
        for nctid, tgts in trial_targets.items()
    }
    metadata_out.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")
    print(f"Saved protein metadata: {metadata_out}")

    if not unique_sequences:
        raise RuntimeError(
            "No protein sequences were mapped. Check internet connectivity or provide --custom-protein-map."
        )

    import torch

    seq_embeddings = embed_protein_sequences_esm2(
        sequences=unique_sequences,
        model_name=args.esm_model,
        batch_size=args.batch_size,
        device=args.device,
    )
    emb_dim = int(next(iter(seq_embeddings.values())).numel())

    nctid_embeddings: Dict[str, torch.Tensor] = {}
    for nctid, tgts in trial_targets.items():
        vecs = [seq_embeddings[t.uniprot_id] for t in tgts if t.uniprot_id in seq_embeddings]
        if vecs:
            nctid_embeddings[nctid] = torch.stack(vecs, dim=0).mean(dim=0).contiguous()

    output_path = args.output or (args.data_dir / f"nctid2protein_embedding_phase_{args.phase}.pkl")
    tmp_path = output_path.with_suffix(".pkl.tmp")
    payload = {
        "embeddings": nctid_embeddings,
        "embedding_dim": emb_dim,
        "esm_model": args.esm_model,
        "phase": args.phase,
        "mapped_trials": len(nctid_embeddings),
        "total_trials": total_trials,
    }
    with tmp_path.open("wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.replace(output_path)

    elapsed = (time.time() - started) / 60.0
    print(f"Saved trial protein embeddings: {output_path}")
    print(f"Embedding dim: {emb_dim}, mapped trials: {len(nctid_embeddings):,}/{total_trials:,}")
    print(f"Elapsed: {elapsed:.2f} min")


if __name__ == "__main__":
    main()
