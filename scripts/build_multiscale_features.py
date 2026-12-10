#!/usr/bin/env python3
"""Build multiscale biological features & dossiers (Scales 3-5) for clinical trials.

Reads cached UniProt target metadata from `results/protein_cache/phase_<PHASE>_protein_metadata.json`,
queries Open Targets Platform GraphQL + STRING DB in bulk (~20-40s total, free/keyless),
and saves `results/multiscale_cache/phase_<PHASE>_multiscale.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from murshid804.multiscale_bio import MultiscaleBioFetcher
from murshid804.protein_mapping import collect_trial_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Scales 3-5 multiscale biological features.")
    parser.add_argument("--phase", choices=["I", "II", "III"], default="I")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "vendor" / "hint" / "data")
    parser.add_argument(
        "--protein-metadata",
        type=Path,
        default=None,
        help="Defaults to results/protein_cache/phase_<PHASE>_protein_metadata.json",
    )
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_DIR / "results" / "multiscale_cache")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.time()

    meta_path = args.protein_metadata or (
        PROJECT_DIR / "results" / "protein_cache" / f"phase_{args.phase}_protein_metadata.json"
    )
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Protein metadata not found at {meta_path}. Run build_protein_embeddings.py first."
        )

    protein_metadata: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    csv_files = [
        args.data_dir / f"phase_{args.phase}_train.csv",
        args.data_dir / f"phase_{args.phase}_valid.csv",
        args.data_dir / f"phase_{args.phase}_test.csv",
    ]
    rows = collect_trial_rows(csv_files)

    all_uniprots = sorted(
        {
            item.get("uniprot_id", "")
            for targets in protein_metadata.values()
            for item in targets
            if item.get("uniprot_id")
        }
    )
    print(f"Phase {args.phase}: {len(rows):,} trials, {len(all_uniprots):,} unique UniProt targets")

    fetcher = MultiscaleBioFetcher(cache_dir=args.cache_dir, max_workers=args.workers)
    fetcher.prefetch_for_uniprot_ids(all_uniprots, offline=args.offline, verbose=True)

    trial_multiscale: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        nctid = row["nctid"]
        if nctid in trial_multiscale:
            continue
        trial_multiscale[nctid] = fetcher.build_trial_multiscale_record(
            nctid=nctid,
            diseases_text=row.get("diseases", ""),
            protein_targets=protein_metadata.get(nctid, []),
        )

    out_path = args.cache_dir / f"phase_{args.phase}_multiscale.json"
    out_path.write_text(json.dumps(trial_multiscale, indent=2), encoding="utf-8")

    covered = sum(1 for r in trial_multiscale.values() if r["has_multiscale"])
    genetic_hits = sum(
        1 for r in trial_multiscale.values() if r["dossier"].get("scale5_genetic_disease_match", 0) > 0
    )
    safety_hits = sum(
        1 for r in trial_multiscale.values() if r["dossier"].get("scale4_safety_liability_count", 0) > 0
    )
    print(f"Saved multiscale features: {out_path}")
    print(
        f"Coverage: {covered:,}/{len(trial_multiscale):,} ({100.0 * covered / max(len(trial_multiscale), 1):.1f}%) | "
        f"Disease-genetic matches: {genetic_hits:,} | Safety-liability annotations: {safety_hits:,} | "
        f"Elapsed: {(time.time() - started):.1f}s"
    )


if __name__ == "__main__":
    main()
