#!/usr/bin/env python3
"""End-to-end Stage 4 Prospective Evaluation on post-2021 labeled clinical trials.

Trains strictly on pre-2014 TOP splits (`phase_<PHASE>_train.csv` / `_valid.csv`),
backfills leak-free train-only ICD-10 mappings onto the post-2021 prospective CSV,
incrementally builds PubMedBERT + ESM-2 + Open Targets/STRING multiscale features
for the new trials (without mutating existing TOP caches), and runs:
  1. Stage 3A 5-Scale Multiscale Biological Hybrid & Scale Ablation
  2. Stage 3B Local Kev-4B 5-Scale Decision Stack + Triage Curve + Risk Attribution
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from download_extended_ctgov import load_top_existing_nctids_and_dicts, lookup_icd_codes_for_disease
from murshid804.multiscale_bio import MultiscaleBioFetcher
from murshid804.protein_encode import (
    DEFAULT_ESM_MODEL,
    embed_protein_sequences_esm2,
    load_trial_protein_embeddings,
)
from murshid804.protein_mapping import ProteinTarget, ProteinTargetMapper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4 prospective evaluation on post-2021 labeled trials.")
    parser.add_argument("--phase", choices=["I", "II", "III"], required=True)
    parser.add_argument("--prospective-csv", type=Path, required=True, help="Labeled post-2021 CSV (e.g. labeled_for_eval.csv).")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "vendor" / "hint" / "data")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--kev-base-url", type=str, default="http://127.0.0.1:8009")
    parser.add_argument("--kev-model", type=str, default="kev-latest")
    parser.add_argument("--skip-kev", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def _safe_eval_list(raw: str) -> List[Any]:
    if not raw:
        return []
    try:
        v = ast.literal_eval(raw)
        return v if isinstance(v, list) else []
    except Exception:
        return []


def backfill_icdcodes(
    prospective_csv: Path,
    out_csv: Path,
    data_dir: Path,
) -> List[Dict[str, str]]:
    """Backfill train-only disease->ICD10 mappings onto prospective trials (zero leakage)."""
    _, _, disease_to_icds = load_top_existing_nctids_and_dicts(data_dir)
    print(f"Loaded train-only disease->ICD10 dictionary: {len(disease_to_icds):,} diseases")

    with prospective_csv.open("r", encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if str(r.get("label", "")).strip() in {"0", "1"}]

    mapped_trials = 0
    for r in rows:
        diseases = _safe_eval_list(r.get("diseases", ""))
        existing = _safe_eval_list(r.get("icdcodes", ""))
        has_any = any(bool(x) for x in existing)
        if not has_any and diseases:
            icds = [lookup_icd_codes_for_disease(str(d), disease_to_icds) for d in diseases]
            r["icdcodes"] = repr(icds)
            if any(icds):
                mapped_trials += 1
        elif has_any:
            mapped_trials += 1

    print(f"Prospective labeled trials: {len(rows):,} | ICD-10 mapped: {mapped_trials:,}/{len(rows):,}")
    if rows:
        with out_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def build_merged_pubmedbert(
    rows: List[Dict[str, str]],
    base_pkl: Path,
    out_pkl: Path,
    device: str,
) -> Path:
    import torch
    from transformers import AutoModel, AutoTokenizer

    sent2vec: Dict[str, Any] = {}
    if base_pkl.exists():
        with base_pkl.open("rb") as stream:
            sent2vec = pickle.load(stream)

    new_sents = sorted(
        {
            ln.strip()
            for r in rows
            for ln in (r.get("criteria") or "").lower().split("\n")
            if ln.strip() and ln.strip() not in sent2vec
        }
    )
    print(f"PubMedBERT: {len(sent2vec):,} cached sentences + {len(new_sents):,} new prospective sentences")
    if new_sents:
        model_name = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
        tok = AutoTokenizer.from_pretrained(model_name)
        mdl = AutoModel.from_pretrained(model_name).to(device)
        mdl.eval()
        bs = 128
        with torch.no_grad():
            for i in range(0, len(new_sents), bs):
                batch = new_sents[i : i + bs]
                enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
                out = mdl(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                for s, vec in zip(batch, pooled.cpu()):
                    sent2vec[s] = vec
    with out_pkl.open("wb") as stream:
        pickle.dump(sent2vec, stream)
    return out_pkl


def build_merged_protein_and_multiscale(
    rows: List[Dict[str, str]],
    phase: str,
    data_dir: Path,
    out_dir: Path,
    device: str,
) -> tuple[Path, Path, Path]:
    import torch

    base_prot_pkl = data_dir / f"nctid2protein_embedding_phase_{phase}.pkl"
    base_meta_json = PROJECT_DIR / "results" / "protein_cache" / f"phase_{phase}_protein_metadata.json"
    base_ms_json = PROJECT_DIR / "results" / "multiscale_cache" / f"phase_{phase}_multiscale.json"

    prot_embs, emb_dim = load_trial_protein_embeddings(base_prot_pkl) if base_prot_pkl.exists() else ({}, 0)
    protein_meta = json.loads(base_meta_json.read_text(encoding="utf-8")) if base_meta_json.exists() else {}
    ms_data = json.loads(base_ms_json.read_text(encoding="utf-8")) if base_ms_json.exists() else {}

    mapper = ProteinTargetMapper(cache_dir=PROJECT_DIR / "results" / "protein_cache", max_workers=4)
    mapper.prefetch_dataset_targets(rows, offline=False, verbose=True)

    prosp_targets: Dict[str, List[ProteinTarget]] = {}
    unique_seqs: Dict[str, str] = {}
    for r in rows:
        nid = r["nctid"]
        tgts = mapper.resolve_trial_targets(
            nctid=nid,
            raw_drugs=r.get("drugs", ""),
            raw_smiles=r.get("smiless", ""),
            offline=True,
        )
        prosp_targets[nid] = tgts
        protein_meta[nid] = [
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
        for t in tgts:
            if t.sequence and t.uniprot_id not in unique_seqs:
                unique_seqs[t.uniprot_id] = t.sequence
    mapper.save_caches()

    mapped = sum(1 for tgts in prosp_targets.values() if tgts)
    print(f"Prospective protein targets mapped: {mapped:,}/{len(rows):,} | unique UniProt seqs: {len(unique_seqs):,}")

    if unique_seqs:
        seq_embs = embed_protein_sequences_esm2(
            sequences=unique_seqs,
            model_name=DEFAULT_ESM_MODEL,
            batch_size=16,
            device=device,
        )
        emb_dim = int(next(iter(seq_embs.values())).numel())
        for nid, tgts in prosp_targets.items():
            vecs = [seq_embs[t.uniprot_id] for t in tgts if t.uniprot_id in seq_embs]
            if vecs:
                prot_embs[nid] = torch.stack(vecs, dim=0).mean(dim=0).contiguous()

    merged_prot_pkl = out_dir / f"nctid2protein_embedding_phase_{phase}_merged.pkl"
    payload = {
        "embeddings": prot_embs,
        "embedding_dim": emb_dim,
        "esm_model": DEFAULT_ESM_MODEL,
        "phase": phase,
        "mapped_trials": len(prot_embs),
    }
    with merged_prot_pkl.open("wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)

    merged_meta_json = out_dir / f"phase_{phase}_protein_metadata_merged.json"
    merged_meta_json.write_text(json.dumps(protein_meta, indent=2), encoding="utf-8")

    prosp_uniprots = sorted(
        {t.uniprot_id for tgts in prosp_targets.values() for t in tgts if t.uniprot_id}
    )
    fetcher = MultiscaleBioFetcher(cache_dir=PROJECT_DIR / "results" / "multiscale_cache", max_workers=4)
    fetcher.prefetch_for_uniprot_ids(prosp_uniprots, offline=False, verbose=True)
    for r in rows:
        nid = r["nctid"]
        ms_data[nid] = fetcher.build_trial_multiscale_record(
            nctid=nid,
            diseases_text=r.get("diseases", ""),
            protein_targets=protein_meta.get(nid, []),
        )
    merged_ms_json = out_dir / f"phase_{phase}_multiscale_merged.json"
    merged_ms_json.write_text(json.dumps(ms_data, indent=2), encoding="utf-8")

    return merged_prot_pkl, merged_meta_json, merged_ms_json


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir or (PROJECT_DIR / "results" / "stage4_prospective" / f"phase_{args.phase}")
    out_dir.mkdir(parents=True, exist_ok=True)

    enriched_csv = out_dir / f"phase_{args.phase}_prospective_enriched.csv"
    rows = backfill_icdcodes(args.prospective_csv, enriched_csv, args.data_dir)
    if not rows:
        raise RuntimeError(f"No binary-labeled rows found in {args.prospective_csv}")

    base_sent = args.data_dir / f"sentence2embedding_phase_{args.phase}_pubmedbert.pkl"
    merged_sent = build_merged_pubmedbert(
        rows, base_sent, out_dir / f"sentence2embedding_phase_{args.phase}_merged.pkl", args.device
    )
    merged_prot, merged_meta, merged_ms = build_merged_protein_and_multiscale(
        rows, args.phase, args.data_dir, out_dir, args.device
    )

    hybrid_out = out_dir / "stage3a_hybrid"
    print("\n=== Stage 4 Step 1: Frozen 5-Scale Multiscale Biological Model on Post-2021 Trials ===")
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "run_multiscale_hybrid.py"),
            "--phase",
            args.phase,
            "--data-dir",
            str(args.data_dir),
            "--test-csv",
            str(enriched_csv),
            "--sentence-embeddings",
            str(merged_sent),
            "--protein-embeddings",
            str(merged_prot),
            "--protein-metadata",
            str(merged_meta),
            "--multiscale-features",
            str(merged_ms),
            "--output-dir",
            str(hybrid_out),
        ],
        check=True,
    )

    if not args.skip_kev:
        kev_out = out_dir / "stage3b_kev_stack"
        seed_cache = PROJECT_DIR / "results" / "kev_local" / f"phase_{args.phase}" / "jev_responses_cache.jsonl"
        print("\n=== Stage 4 Step 2: Frozen 5-Scale Kev-4B Decision Stack on Post-2021 Trials ===")
        cmd = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "run_jev_decision_layer.py"),
            "--phase",
            args.phase,
            "--data-dir",
            str(args.data_dir),
            "--test-csv",
            str(enriched_csv),
            "--protein-metadata",
            str(merged_meta),
            "--multiscale-features",
            str(merged_ms),
            "--valid-signals",
            str(hybrid_out / "valid_hybrid_signals.json"),
            "--test-signals",
            str(hybrid_out / "test_hybrid_signals.json"),
            "--provider",
            "local",
            "--base-url",
            args.kev_base_url,
            "--model",
            args.kev_model,
            "--output-dir",
            str(kev_out),
        ]
        if seed_cache.exists():
            cmd.extend(["--seed-cache", str(seed_cache)])
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
