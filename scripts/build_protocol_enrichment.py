#!/usr/bin/env python3
"""Fetch strictly pre-start CT.gov v2 protocol metadata and build PubMedBERT protocol embeddings.

Safe, leak-free (never reads status/results/whyStopped), cached incrementally under
`results/protocol_cache/`, and works across TOP Phases I/II/III + Stage 4 prospective CSVs.
"""

from __future__ import annotations

import argparse
import csv
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from murshid804.protocol_enrichment import (
    ProtocolEnrichmentFetcher,
    build_prestart_protocol_text,
)

MODEL_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build pre-start CT.gov v2 protocol cache & PubMedBERT embeddings.")
    parser.add_argument("--phases", nargs="+", choices=["I", "II", "III"], default=["I", "II", "III"])
    parser.add_argument("--extra-csvs", type=Path, nargs="*", default=[], help="Optional Stage 4 prospective CSVs.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "vendor" / "hint" / "data")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_DIR / "results" / "protocol_cache")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--skip-embed", action="store_true")
    parser.add_argument("--offline", action="store_true")
    return parser.parse_args()


def collect_nctids(paths: List[Path]) -> List[str]:
    seen = set()
    out: List[str] = []
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                nid = (row.get("nctid") or "").strip()
                if nid and nid not in seen:
                    seen.add(nid)
                    out.append(nid)
    return out


def main() -> None:
    args = parse_args()
    started = time.time()
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    csv_paths: List[Path] = []
    for phase in args.phases:
        for split in ("train", "valid", "test"):
            csv_paths.append(args.data_dir / f"phase_{phase}_{split}.csv")
    csv_paths.extend(args.extra_csvs)

    nctids = collect_nctids(csv_paths)
    print(f"Collected {len(nctids):,} unique NCT IDs across {len(csv_paths)} CSVs")

    cache_json = args.cache_dir / "ctgov_v2_protocol_cache.json"
    fetcher = ProtocolEnrichmentFetcher(cache_path=cache_json, max_workers=args.workers)
    fetcher.fetch_missing(nctids, offline=args.offline)
    covered = sum(1 for nid in nctids if fetcher.cache.get(nid))
    print(f"Pre-start protocol coverage: {covered:,}/{len(nctids):,} ({100.0*covered/max(len(nctids),1):.1f}%)")

    if args.skip_embed:
        return

    emb_path = args.cache_dir / "nctid2protocol_pubmedbert.pkl"
    emb_map: Dict[str, object] = {}
    if emb_path.exists():
        with emb_path.open("rb") as stream:
            emb_map = pickle.load(stream)

    to_embed = [
        (nid, build_prestart_protocol_text(fetcher.cache[nid]))
        for nid in nctids
        if nid not in emb_map and fetcher.cache.get(nid)
    ]
    to_embed = [(nid, txt) for nid, txt in to_embed if txt.strip()]
    print(f"Protocol PubMedBERT embeddings: {len(emb_map):,} cached + {len(to_embed):,} to encode")

    if to_embed:
        import torch
        from transformers import AutoModel, AutoTokenizer

        device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        mdl = AutoModel.from_pretrained(MODEL_NAME).to(device)
        mdl.eval()
        with torch.no_grad():
            for i in range(0, len(to_embed), args.batch_size):
                batch = to_embed[i : i + args.batch_size]
                texts = [t for _, t in batch]
                enc = tok(texts, padding=True, truncation=True, max_length=384, return_tensors="pt").to(device)
                out = mdl(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                for (nid, _), vec in zip(batch, pooled.cpu().numpy()):
                    emb_map[nid] = vec.astype("float32")
        tmp = emb_path.with_suffix(".pkl.tmp")
        with tmp.open("wb") as stream:
            pickle.dump(emb_map, stream, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(emb_path)

    print(f"Saved {len(emb_map):,} pre-start protocol embeddings -> {emb_path} ({(time.time()-started)/60:.2f} min)")


if __name__ == "__main__":
    main()
