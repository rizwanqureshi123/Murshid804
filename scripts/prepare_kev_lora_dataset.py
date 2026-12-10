#!/usr/bin/env python3
"""Export strictly pre-2014 TOP train/valid splits to jaredpalmer/kev LoRA JSONL format.

Builds `Clinical-Kev-4B` training records enriched with:
  - Clinical trial metadata (phase, diseases, drugs, compact eligibility criteria)
  - Scale 2 mapped protein targets (gene symbol, protein name, mechanism of action)
  - Scales 3-5 Open Targets + STRING DB multiscale biological dossier
  - Scale 5+ strictly pre-start CT.gov v2 protocol design (if cached)

Zero test-set leakage: ONLY reads `phase_{I,II,III}_train.csv` and `_valid.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from murshid804.jev_classifier import build_trial_state
from murshid804.protocol_enrichment import build_prestart_protocol_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare JSONL dataset for LoRA fine-tuning Clinical-Kev-4B.")
    parser.add_argument("--phases", nargs="+", choices=["I", "II", "III"], default=["I", "II", "III"])
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "vendor" / "hint" / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "results" / "clinical_kev_data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-criteria-chars", type=int, default=650)
    return parser.parse_args()


def load_optional_json(path: Path) -> Dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def build_kev_record(
    row: Dict[str, str],
    protein_meta: List[Dict[str, Any]],
    ms_dossier: Dict[str, Any],
    protocol_rec: Dict[str, Any],
    max_criteria_chars: int = 650,
) -> Dict[str, Any]:
    """Create one jaredpalmer/kev training record matching exact System One API schema."""
    state = build_trial_state(
        trial_row=row,
        protein_meta=protein_meta,
        hint_signal=None,
        multiscale_dossier=ms_dossier if ms_dossier else None,
        max_criteria_chars=max_criteria_chars,
    )
    if protocol_rec:
        proto_text = build_prestart_protocol_text(protocol_rec)
        if proto_text:
            state["scale5_prestart_protocol"] = proto_text[:900]

    passed = int(str(row["label"]).strip()) == 1
    return {
        "state": state,
        "questions": {
            "trial_pass": {
                "type": "noul",
                "instructions": (
                    "Will this clinical trial successfully meet its primary endpoint and advance to the next phase, "
                    "considering molecular properties, target protein biology, pathways/PPI, organ safety liabilities, "
                    "target-disease genetics, and pre-start clinical protocol design?"
                ),
                "label": passed,
            },
            "decision": {
                "type": "choice",
                "instructions": "Classify the predicted clinical trial outcome.",
                "criteria": {
                    "PASS": "Trial is likely to meet primary endpoint and advance.",
                    "FAIL": "Trial is likely to fail due to efficacy, safety/toxicity, or enrollment barriers.",
                },
                "label": "PASS" if passed else "FAIL",
            },
        },
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    protocol_cache = load_optional_json(
        PROJECT_DIR / "results" / "protocol_cache" / "ctgov_v2_protocol_cache.json"
    )
    if protocol_cache:
        print(f"Enriching Clinical-Kev states with {len(protocol_cache):,} pre-start CT.gov protocol records.")

    split_records: Dict[str, List[Dict[str, Any]]] = {"train": [], "valid": []}
    counts_by_phase: Dict[str, Dict[str, int]] = {}

    for phase in args.phases:
        prot_meta = load_optional_json(
            PROJECT_DIR / "results" / "protein_cache" / f"phase_{phase}_protein_metadata.json"
        )
        ms_data = load_optional_json(
            PROJECT_DIR / "results" / "multiscale_cache" / f"phase_{phase}_multiscale.json"
        )
        counts_by_phase[phase] = {}
        for split in ("train", "valid"):
            csv_path = args.data_dir / f"phase_{phase}_{split}.csv"
            if not csv_path.exists():
                continue
            with csv_path.open("r", encoding="utf-8") as stream:
                rows = [r for r in csv.DictReader(stream) if str(r.get("label", "")).strip() in {"0", "1"}]
            n_added = 0
            for row in rows:
                nid = row["nctid"]
                rec = build_kev_record(
                    row=row,
                    protein_meta=prot_meta.get(nid, []),
                    ms_dossier=(ms_data.get(nid) or {}).get("dossier") or {},
                    protocol_rec=protocol_cache.get(nid) or {},
                    max_criteria_chars=args.max_criteria_chars,
                )
                split_records[split].append(rec)
                n_added += 1
            counts_by_phase[phase][split] = n_added

    rng = random.Random(args.seed)
    rng.shuffle(split_records["train"])

    for split in ("train", "valid"):
        out_path = args.output_dir / f"clinical_kev_{split}.jsonl"
        with out_path.open("w", encoding="utf-8") as stream:
            for rec in split_records[split]:
                stream.write(json.dumps(rec) + "\n")
        print(f"Wrote {len(split_records[split]):,} records -> {out_path}")

    summary = {
        "counts_by_phase": counts_by_phase,
        "total_train": len(split_records["train"]),
        "total_valid": len(split_records["valid"]),
        "protocol_enriched": bool(protocol_cache),
    }
    (args.output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
