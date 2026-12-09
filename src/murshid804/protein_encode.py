"""Protein sequence embedding (ESM-2) and neural Protein_Embedding + Imputation module.

Provides:
1. Offline ESM-2 sequence embedder (mean-pooled over non-special residues)
2. `ProteinEmbeddingEncoder`: projects observed ESM-2 trial protein embeddings into
   HINT's global latent space AND imputes missing protein targets from
   (molecule_embed, disease_embed) with an auxiliary MSE reconstruction loss.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


DEFAULT_ESM_MODEL = "facebook/esm2_t12_35M_UR50D"
ESM_MAX_RESIDUES = 1022  # ESM-2 max context is 1024 including BOS & EOS


def embed_protein_sequences_esm2(
    sequences: Dict[str, str],
    model_name: str = DEFAULT_ESM_MODEL,
    batch_size: int = 16,
    max_length: int = 1024,
    device: Optional[str] = None,
) -> Dict[str, "torch.Tensor"]:
    """Embed a dict of {uniprot_id: amino_acid_sequence} with a HuggingFace ESM-2 model."""
    if torch is None:
        raise RuntimeError("PyTorch is required to embed protein sequences.")
    from transformers import AutoModel, AutoTokenizer
    from tqdm import tqdm

    resolved_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(resolved_device)
    model.eval()

    ids = sorted(sequences.keys())
    seq_embeddings: Dict[str, torch.Tensor] = {}

    with torch.inference_mode():
        for start in tqdm(range(0, len(ids), batch_size), desc=f"Embedding proteins ({model_name})"):
            batch_ids = ids[start : start + batch_size]
            batch_seqs = [sequences[uid][:ESM_MAX_RESIDUES] for uid in batch_ids]

            encoded = tokenizer(
                batch_seqs,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(resolved_device) for k, v in encoded.items()}
            hidden = model(**encoded).last_hidden_state  # [B, L, D]

            # Mask out padding plus BOS/EOS tokens where possible
            attn_mask = encoded["attention_mask"].clone()
            seq_lengths = attn_mask.sum(dim=1)
            for row_idx, seq_len in enumerate(seq_lengths.tolist()):
                if seq_len > 2:
                    attn_mask[row_idx, 0] = 0
                    attn_mask[row_idx, seq_len - 1] = 0

            mask = attn_mask.unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            pooled = pooled.float().cpu()

            for uid, vec in zip(batch_ids, pooled):
                seq_embeddings[uid] = vec.contiguous().clone()

    return seq_embeddings


def load_trial_protein_embeddings(path: Path) -> Tuple[Dict[str, "torch.Tensor"], int]:
    """Load cached {nctid: Tensor[D]} mapping and infer embedding dimension."""
    if torch is None:
        raise RuntimeError("PyTorch is required to load protein embeddings.")
    with Path(path).open("rb") as stream:
        raw = pickle.load(stream)

    if isinstance(raw, dict) and "embeddings" in raw and "embedding_dim" in raw:
        emb_map = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in raw["embeddings"].items()}
        return emb_map, int(raw["embedding_dim"])

    emb_map = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in raw.items()}
    if not emb_map:
        raise ValueError(f"Protein embedding file {path} is empty.")
    dim = int(next(iter(emb_map.values())).numel())
    return emb_map, dim


if nn is not None:

    class _HighwayBlock(nn.Module):
        """Self-contained Highway network matching HINT's Highway formulation."""

        def __init__(self, size: int, num_layers: int = 2) -> None:
            super().__init__()
            self.num_layers = num_layers
            self.nonlinear = nn.ModuleList([nn.Linear(size, size) for _ in range(num_layers)])
            self.linear = nn.ModuleList([nn.Linear(size, size) for _ in range(num_layers)])
            self.gate = nn.ModuleList([nn.Linear(size, size) for _ in range(num_layers)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in range(self.num_layers):
                g = torch.sigmoid(self.gate[layer](x))
                h = F.relu(self.nonlinear[layer](x))
                t = self.linear[layer](x)
                x = g * h + (1.0 - g) * t
            return x

    class ProteinEmbeddingEncoder(nn.Module):
        """Projects ESM-2 protein embeddings into HINT latent space with imputation.

        For trials with observed UniProt targets, encodes the ESM-2 vector directly.
        For trials lacking mapped targets, imputes the target embedding from
        `(molecule_embed, disease_embed)`. During training, returns an auxiliary
        imputation MSE loss computed on observed-target trials so the imputer
        stays aligned with the observed protein embedding space.
        """

        def __init__(
            self,
            input_dim: int,
            output_dim: int,
            molecule_dim: int,
            disease_dim: int,
            highway_num: int = 2,
            dropout: float = 0.1,
            device: Optional[torch.device] = None,
        ) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.output_dim = output_dim
            self.device = device or torch.device("cpu")

            self.proj_fc = nn.Linear(input_dim, output_dim)
            self.proj_norm = nn.LayerNorm(output_dim)
            self.proj_dropout = nn.Dropout(dropout)
            self.proj_highway = _HighwayBlock(output_dim, num_layers=highway_num)

            # Cross-modal missing-protein imputation head: (molecule, disease) -> protein
            self.impute_fc = nn.Linear(molecule_dim + disease_dim, output_dim)
            self.impute_norm = nn.LayerNorm(output_dim)
            self.impute_highway = _HighwayBlock(output_dim, num_layers=highway_num)

            self.to(self.device)

        @property
        def embedding_size(self) -> int:
            return self.output_dim

        def encode_observed(self, raw_protein_vec: torch.Tensor) -> torch.Tensor:
            h = self.proj_fc(raw_protein_vec)
            h = self.proj_norm(h)
            h = F.relu(h)
            h = self.proj_dropout(h)
            h = F.relu(self.proj_highway(h))
            return h

        def impute_from_context(
            self,
            molecule_embed: torch.Tensor,
            disease_embed: torch.Tensor,
        ) -> torch.Tensor:
            ctx = torch.cat([molecule_embed, disease_embed], dim=1)
            h = F.relu(self.impute_norm(self.impute_fc(ctx)))
            h = F.relu(self.impute_highway(h))
            return h

        def forward(
            self,
            raw_protein_vec: torch.Tensor,
            has_protein_mask: torch.Tensor,
            molecule_embed: torch.Tensor,
            disease_embed: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Return `(protein_embed [B, D], imputation_loss scalar)`."""
            raw_protein_vec = raw_protein_vec.to(self.device)
            has_protein_mask = has_protein_mask.to(self.device).float()

            observed_embed = self.encode_observed(raw_protein_vec)
            imputed_embed = self.impute_from_context(molecule_embed, disease_embed)

            mask_col = has_protein_mask.unsqueeze(1)
            protein_embed = mask_col * observed_embed + (1.0 - mask_col) * imputed_embed

            if has_protein_mask.sum() > 0:
                obs_idx = has_protein_mask > 0.5
                impute_loss = F.mse_loss(imputed_embed[obs_idx], observed_embed[obs_idx].detach())
            else:
                impute_loss = torch.zeros((), device=self.device)

            return protein_embed, impute_loss
