#!/usr/bin/env python3

import csv
import pickle
import time
from pathlib import Path
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
MODEL_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
BATCH_SIZE = 128
MAX_LENGTH = 256


project_dir = Path(__file__).resolve().parents[1]
hint_dir = project_dir / "vendor" / "hint"
data_dir = hint_dir / "data"

input_files = [
    data_dir / "phase_I_train.csv",
    data_dir / "phase_I_valid.csv",
    data_dir / "phase_I_test.csv",
]

output_file = data_dir / "sentence2embedding_phase_I_pubmedbert.pkl"
temporary_file = output_file.with_suffix(".pkl.tmp")


def clean_protocol(protocol):
    return [
        line.strip()
        for line in protocol.lower().split("\n")
        if line.strip()
    ]


sentences = set()

for input_file in input_files:
    with input_file.open("r", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))[1:]

    for row in rows:
        sentences.update(clean_protocol(row[9]))

sentences = sorted(sentences)

print(f"Unique Phase I sentences: {len(sentences):,}")
print(f"Model: {MODEL_NAME}")
print(f"Output: {output_file}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.to(device)
model.eval()

sentence_embeddings = {}
started = time.time()

with torch.inference_mode():
    for start in tqdm(
        range(0, len(sentences), BATCH_SIZE),
        desc="Embedding sentences",
    ):
        batch_sentences = sentences[start : start + BATCH_SIZE]

        encoded = tokenizer(
            batch_sentences,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        encoded = {
            key: value.to(device)
            for key, value in encoded.items()
        }

        output = model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1)
        summed = (output * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        batch_embeddings = (summed / counts).float().cpu()

        for sentence, embedding in zip(
            batch_sentences,
            batch_embeddings,
        ):
            sentence_embeddings[sentence] = embedding.contiguous().clone()

elapsed = time.time() - started

with temporary_file.open("wb") as stream:
    pickle.dump(
        sentence_embeddings,
        stream,
        protocol=pickle.HIGHEST_PROTOCOL,
    )

temporary_file.replace(output_file)

print(f"Saved embeddings: {len(sentence_embeddings):,}")
print(f"Embedding dimension: {next(iter(sentence_embeddings.values())).shape}")
print(f"Elapsed minutes: {elapsed / 60:.1f}")
print(f"File size GB: {output_file.stat().st_size / 1e9:.2f}")
