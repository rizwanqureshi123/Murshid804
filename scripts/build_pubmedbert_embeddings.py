#!/usr/bin/env python3
"""Generalized PubMedBERT protocol embedding builder for Phase I, II, or III."""

from __future__ import annotations

import argparse
import csv
import pickle
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"


def clean_protocol(protocol: str):
    return [line.strip() for line in (protocol or "").lower().split("\n") if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build PubMedBERT protocol sentence embeddings for Phase I/II/III.")
    parser.add_argument("--phase", choices=["I", "II", "III"], required=True)
    parser.add_argument("--model-name", type=str, default=MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "vendor" / "hint" / "data",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    input_files = [
        data_dir / f"phase_{args.phase}_train.csv",
        data_dir / f"phase_{args.phase}_valid.csv",
        data_dir / f"phase_{args.phase}_test.csv",
    ]
    output_file = data_dir / f"sentence2embedding_phase_{args.phase}_pubmedbert.pkl"
    temporary_file = output_file.with_suffix(".pkl.tmp")

    sentences = set()
    for input_file in input_files:
        with input_file.open("r", encoding="utf-8") as stream:
            rows = list(csv.reader(stream))[1:]
        for row in rows:
            sentences.update(clean_protocol(row[9]))

    sentences = sorted(sentences)
    print(f"Unique Phase {args.phase} sentences: {len(sentences):,}")
    print(f"Model: {args.model_name} | Output: {output_file}")

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name)
    model.to(device)
    model.eval()

    sentence_embeddings = {}
    started = time.time()

    with torch.inference_mode():
        for start in tqdm(range(0, len(sentences), args.batch_size), desc=f"Embedding Phase {args.phase}"):
            batch_sentences = sentences[start : start + args.batch_size]
            encoded = tokenizer(
                batch_sentences,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            output = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1)
            batch_embeddings = ((output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)).float().cpu()

            for sentence, embedding in zip(batch_sentences, batch_embeddings):
                sentence_embeddings[sentence] = embedding.contiguous().clone()

    with temporary_file.open("wb") as stream:
        pickle.dump(sentence_embeddings, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary_file.replace(output_file)

    elapsed = (time.time() - started) / 60.0
    print(f"Saved {len(sentence_embeddings):,} embeddings in {elapsed:.1f} min -> {output_file}")


if __name__ == "__main__":
    main()
