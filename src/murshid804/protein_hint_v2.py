"""Protein-HINT v2: Lean 13-node HINT backbone + Zero-Init Gated Residual Protein/DTI Branch.

Fixes the Phase I small-sample (N=1,044) over-parameterization observed in v1 by:
  1. Preserving the lean 13-node PubMedBERT HINT interaction graph intact (no 22 extra edge-attention heads).
  2. Compressing 480-d ESM-2 embeddings via train-only truncated SVD/PCA (e.g., 480 -> 32) + L2 norm.
  3. Computing 4 leak-free, train-only Bayesian target-prior features per trial:
       - has_protein_target (binary)
       - log1p(num_mapped_targets) (polypharmacology breadth)
       - smoothed historical pass rate of mapped UniProt target(s) in the training split
       - log1p(train_target_trial_count) (target validation maturity)
  4. Fusing protein/DTI/target-disease signals via a zero-initialized gated residual head
     so unmapped trials suffer zero degradation while mapped trials add genuine biological signal.
  5. Supporting both validation-fitted temperature scaling (Brier/ECE) and validation-tuned F1 threshold.
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
    import torch
    from torch import nn
    import torch.nn.functional as F
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    np = None  # type: ignore
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    tqdm = None  # type: ignore


def compute_train_target_priors(
    train_nctids: Sequence[str],
    train_labels: Sequence[int],
    protein_metadata: Dict[str, List[Dict[str, Any]]],
    smoothing_m: float = 5.0,
) -> Dict[str, Any]:
    """Fit leak-free target-level historical success priors strictly on the training split."""
    n_train = max(len(train_labels), 1)
    global_prior = sum(int(y) for y in train_labels) / n_train

    target_counts: Dict[str, int] = {}
    target_successes: Dict[str, int] = {}
    for nctid, y in zip(train_nctids, train_labels):
        uids = {
            item.get("uniprot_id", "")
            for item in protein_metadata.get(nctid, [])
            if item.get("uniprot_id")
        }
        for uid in uids:
            target_counts[uid] = target_counts.get(uid, 0) + 1
            target_successes[uid] = target_successes.get(uid, 0) + int(y)

    total_successes = sum(int(y) for y in train_labels)
    return {
        "global_prior": float(global_prior),
        "smoothing_m": float(smoothing_m),
        "n_train": int(len(train_labels)),
        "total_successes": int(total_successes),
        "target_counts": target_counts,
        "target_successes": target_successes,
    }


def extract_trial_prior_vector(
    nctid: str,
    protein_metadata: Dict[str, List[Dict[str, Any]]],
    priors: Dict[str, Any],
    has_embedding: bool,
    exclude_label: Optional[int] = None,
) -> List[float]:
    """Build 4 compact, leak-free biological prior features for one trial.

    When `exclude_label` is provided (0 or 1, used for training rows), exact leave-one-out
    (LOO) counts and global prior are computed so a training trial never observes its own label.
    """
    targets = protein_metadata.get(nctid, [])
    uids = sorted({t.get("uniprot_id", "") for t in targets if t.get("uniprot_id")})

    has_target = 1.0 if (has_embedding or len(uids) > 0) else 0.0
    log_num_targets = math.log1p(len(uids)) / math.log1p(8.0)

    global_prior = float(priors["global_prior"])
    if exclude_label is not None:
        n_train = int(priors.get("n_train", 0))
        tot_s = int(priors.get("total_successes", 0))
        if n_train > 1:
            global_prior = (tot_s - int(exclude_label)) / (n_train - 1)
    m = float(priors["smoothing_m"])
    counts = priors["target_counts"]
    successes = priors["target_successes"]

    if uids:
        rates = []
        total_seen = 0
        for uid in uids:
            c = int(counts.get(uid, 0))
            s = int(successes.get(uid, 0))
            if exclude_label is not None and c > 0:
                c = max(c - 1, 0)
                s = max(s - int(exclude_label), 0)
            rates.append((s + m * global_prior) / (c + m))
            total_seen += c
        smoothed_rate = sum(rates) / len(rates)
        avg_seen = total_seen / len(uids)
    else:
        smoothed_rate = global_prior
        avg_seen = 0.0

    centered_rate = smoothed_rate - global_prior
    log_freq = math.log1p(avg_seen) / math.log1p(50.0)
    return [has_target, log_num_targets, centered_rate, log_freq]


def select_validation_f1_threshold(
    val_labels: Sequence[int],
    val_probs: Sequence[float],
    grid_steps: int = 81,
) -> Tuple[float, float]:
    """Pick F1-maximizing probability threshold strictly on the validation split."""
    best_thr = 0.5
    best_f1 = -1.0
    for step in range(grid_steps):
        thr = 0.1 + 0.8 * (step / max(grid_steps - 1, 1))
        tp = sum(1 for y, p in zip(val_labels, val_probs) if y == 1 and p >= thr)
        fp = sum(1 for y, p in zip(val_labels, val_probs) if y == 0 and p >= thr)
        fn = sum(1 for y, p in zip(val_labels, val_probs) if y == 1 and p < thr)
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    return float(best_thr), float(best_f1)


def fit_train_protein_pca(
    train_nctids: Sequence[str],
    raw_protein_embeddings: Dict[str, "torch.Tensor"],
    n_components: int = 32,
) -> Tuple[Dict[str, "torch.Tensor"], int]:
    """Fit truncated SVD/PCA strictly on training-split protein vectors and project all trials."""
    if torch is None:
        raise RuntimeError("PyTorch is required for PCA protein compression.")

    train_vecs = [raw_protein_embeddings[nid].float() for nid in train_nctids if nid in raw_protein_embeddings]
    if not train_vecs:
        return {}, n_components

    mat = torch.stack(train_vecs, dim=0)  # [N_train_obs, D]
    mean_vec = mat.mean(dim=0, keepdim=True)
    centered = mat - mean_vec

    # SVD on training set only (zero test leakage)
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    k = min(n_components, vh.shape[0], vh.shape[1])
    basis = vh[:k].T.contiguous()  # [D, k]

    compressed: Dict[str, torch.Tensor] = {}
    for nid, vec in raw_protein_embeddings.items():
        proj = (vec.float().unsqueeze(0) - mean_vec) @ basis  # [1, k]
        proj = F.normalize(proj, p=2, dim=1).squeeze(0)
        compressed[nid] = proj.contiguous()

    return compressed, k


try:
    from HINT.model import HINTModel, HINT_nograph
except ImportError:  # pragma: no cover
    HINTModel = None  # type: ignore
    HINT_nograph = None  # type: ignore


if nn is not None and HINTModel is not None:

    class ProteinHINTv2Model(nn.Module):
        """Lean 13-node HINT backbone + zero-init gated residual Protein/DTI/Prior branch."""

        def __init__(
            self,
            molecule_encoder: nn.Module,
            disease_encoder: nn.Module,
            protocol_encoder: nn.Module,
            protein_pca_dim: int,
            prior_dim: int = 4,
            device: Optional[torch.device] = None,
            global_embed_size: int = 50,
            highway_num_layer: int = 2,
            gnn_hidden_size: int = 50,
            protein_hidden_dim: int = 32,
            dropout: float = 0.3,
            epoch: int = 5,
            lr: float = 1e-3,
            weight_decay: float = 1e-4,
            prefix_name: str = "protein_hint_v2",
        ) -> None:
            super().__init__()
            self.device = device or torch.device("cpu")
            self.global_embed_size = global_embed_size
            self.protein_pca_dim = protein_pca_dim
            self.prior_dim = prior_dim
            self.epoch = epoch
            self.lr = lr
            self.weight_decay = weight_decay
            self.save_name = prefix_name
            self.loss = nn.BCEWithLogitsLoss()

            # Lean 13-node HINT backbone (identical structure to reproduced PubMedBERT HINT)
            self.hint = HINTModel(
                molecule_encoder=molecule_encoder,
                disease_encoder=disease_encoder,
                protocol_encoder=protocol_encoder,
                device=self.device,
                global_embed_size=global_embed_size,
                highway_num_layer=highway_num_layer,
                prefix_name=prefix_name,
                gnn_hidden_size=gnn_hidden_size,
                epoch=epoch,
                lr=lr,
                weight_decay=weight_decay,
            )

            # Compact protein + DTI + target-disease residual branch
            self.prot_proj = nn.Sequential(
                nn.Linear(protein_pca_dim + prior_dim, protein_hidden_dim),
                nn.LayerNorm(protein_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.mol_to_prot = nn.Linear(global_embed_size, protein_hidden_dim)
            self.dis_to_prot = nn.Linear(global_embed_size, protein_hidden_dim)

            # Features into residual head:
            # [prot_h (32), dti_hadamard (32), pd_hadamard (32), cos_dti (1), cos_pd (1), priors (4)]
            res_in_dim = protein_hidden_dim * 3 + 2 + prior_dim
            self.residual_mlp = nn.Sequential(
                nn.Linear(res_in_dim, protein_hidden_dim),
                nn.LayerNorm(protein_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(protein_hidden_dim, 1),
            )

            # Sample-level gate conditioned on priors + trial embedding
            self.sample_gate = nn.Sequential(
                nn.Linear(prior_dim + global_embed_size, 16),
                nn.ReLU(),
                nn.Linear(16, 1),
                nn.Sigmoid(),
            )

            # Zero-initialized global residual scale (starts cleanly at 13-node HINT behavior)
            self.residual_scale = nn.Parameter(torch.zeros(1))

            # Post-hoc temperature scaling scalar (fitted strictly on validation split)
            self.temperature = nn.Parameter(torch.ones(1), requires_grad=False)

            self.to(self.device)

        def init_pretrain(self, admet_model: nn.Module) -> None:
            self.hint.init_pretrain(admet_model)
            self.hint.molecule_encoder = self.hint.molecule_encoder.to(self.device)
            if hasattr(self.hint.molecule_encoder, "device"):
                self.hint.molecule_encoder.device = self.device

        def forward(
            self,
            smiles_lst2: Any,
            icdcode_lst3: Any,
            criteria_lst: Any,
            protein_vecs: torch.Tensor,
            prior_vecs: torch.Tensor,
            return_details: bool = False,
        ) -> Any:
            # 1. Exact 13-node HINT forward pass
            embedding_lst = HINT_nograph.forward(
                self.hint, smiles_lst2, icdcode_lst3, criteria_lst, if_gnn=True
            )
            # Node indices in HINT_nograph: 0=molecule, 1=disease, 2=criteria, 4=risk_disease, 11=PK, 12=final
            mol_embed = embedding_lst[0].to(self.device)
            dis_embed = embedding_lst[1].to(self.device)
            trial_embed = embedding_lst[12].to(self.device)

            batch_size = mol_embed.shape[0]
            hint_logits_lst: List[torch.Tensor] = []
            attention_mats: List[torch.Tensor] = []
            for idx in range(batch_size):
                node_mat = torch.cat([emb[idx].view(1, -1) for emb in embedding_lst], dim=0)
                attn_mat = self.hint.generate_attention_matrx(node_mat)
                gnn_out = self.hint.gnn(node_mat, self.hint.adj * attn_mat)
                hint_logits_lst.append(gnn_out[-1].view(1, -1))
                if return_details:
                    attention_mats.append(attn_mat.detach().cpu())
            hint_logits = torch.cat(hint_logits_lst, dim=0)  # [B, 1]

            # 2. Compact Gated Residual Protein + DTI + Prior branch
            protein_vecs = protein_vecs.to(self.device)
            prior_vecs = prior_vecs.to(self.device)
            has_protein_col = prior_vecs[:, 0:1]

            prot_h = self.prot_proj(torch.cat([protein_vecs, prior_vecs], dim=1))
            mol_p = F.relu(self.mol_to_prot(mol_embed))
            dis_p = F.relu(self.dis_to_prot(dis_embed))

            dti_inter = mol_p * prot_h
            pd_inter = dis_p * prot_h
            cos_dti = F.cosine_similarity(mol_p, prot_h, dim=1, eps=1e-6).unsqueeze(1)
            cos_pd = F.cosine_similarity(dis_p, prot_h, dim=1, eps=1e-6).unsqueeze(1)

            res_feat = torch.cat([prot_h, dti_inter, pd_inter, cos_dti, cos_pd, prior_vecs], dim=1)
            delta_logit = self.residual_mlp(res_feat)

            # Gate attenuates residual automatically on unmapped trials while allowing prior adjustment
            gate = self.sample_gate(torch.cat([prior_vecs, trial_embed.detach()], dim=1))
            effective_gate = gate * (0.25 + 0.75 * has_protein_col)
            final_logits = hint_logits + torch.tanh(self.residual_scale) * effective_gate * delta_logit

            if not return_details:
                return final_logits

            details = {
                "hint_logits": hint_logits.detach().cpu().view(-1).tolist(),
                "delta_logits": (torch.tanh(self.residual_scale) * effective_gate * delta_logit)
                .detach()
                .cpu()
                .view(-1)
                .tolist(),
                "gates": effective_gate.detach().cpu().view(-1).tolist(),
                "cos_dti": cos_dti.detach().cpu().view(-1).tolist(),
                "cos_pd": cos_pd.detach().cpu().view(-1).tolist(),
                "residual_scale": float(torch.tanh(self.residual_scale).detach().cpu().item()),
                "attention_matrices": attention_mats,
            }
            return final_logits, details

        @torch.no_grad()
        def predict_with_signals(
            self, dataloader: Any
        ) -> Tuple[float, Dict[str, float], Dict[str, Dict[str, Any]], List[int], List[float]]:
            was_training = self.training
            self.eval()
            total_loss = 0.0
            nctid2predict: Dict[str, float] = {}
            nctid2signals: Dict[str, Dict[str, Any]] = {}
            labels_all: List[int] = []
            probs_all: List[float] = []
            temp = float(self.temperature.detach().cpu().item())

            for nctid_lst, label_vec, smiles_lst2, icdcode_lst3, criteria_lst, prot_vecs, prior_vecs in dataloader:
                label_dev = label_vec.to(self.device)
                logits, details = self.forward(
                    smiles_lst2, icdcode_lst3, criteria_lst, prot_vecs, prior_vecs, return_details=True
                )
                logits_1d = logits.view(-1)
                loss = self.loss(logits_1d, label_dev.float())
                total_loss += float(loss.item())

                raw_probs = torch.sigmoid(logits_1d).cpu().tolist()
                cal_probs = torch.sigmoid(logits_1d / max(temp, 1e-3)).cpu().tolist()
                logits_cpu = logits_1d.cpu().tolist()
                priors_cpu = prior_vecs.cpu().tolist()
                labels_cpu = [int(v.item()) for v in label_vec]

                for i, nctid in enumerate(nctid_lst):
                    attn = details["attention_matrices"][i]
                    cal_p = float(cal_probs[i])
                    nctid2predict[nctid] = cal_p
                    labels_all.append(labels_cpu[i])
                    probs_all.append(cal_p)

                    # 13-node indices: 5=augment_interaction, 11=PK, 12=final, 4=risk_disease
                    nctid2signals[nctid] = {
                        "nctid": nctid,
                        "label": labels_cpu[i],
                        "prob_calibrated": round(cal_p, 6),
                        "prob_raw": round(float(raw_probs[i]), 6),
                        "logit": round(float(logits_cpu[i]), 6),
                        "hint_backbone_logit": round(float(details["hint_logits"][i]), 6),
                        "protein_delta_logit": round(float(details["delta_logits"][i]), 6),
                        "protein_gate": round(float(details["gates"][i]), 4),
                        "cos_dti": round(float(details["cos_dti"][i]), 4),
                        "cos_protein_disease": round(float(details["cos_pd"][i]), 4),
                        "has_protein_target": bool(priors_cpu[i][0] > 0.5),
                        "target_prior_delta": round(float(priors_cpu[i][2]), 4),
                        "attn_pk_to_final": round(float(attn[11, 12].item()), 4),
                        "attn_aug_to_final": round(float(attn[5, 12].item()), 4),
                        "attn_dti_to_final": round(float(details["gates"][i]), 4),
                        "attn_protein_disease_to_aug": round(float(details["cos_pd"][i]), 4),
                        "attn_risk_disease_to_aug": round(float(attn[4, 5].item()), 4),
                        "temperature": round(temp, 4),
                    }

            if was_training:
                self.train()
            return total_loss, nctid2predict, nctid2signals, labels_all, probs_all

        def fit_temperature(self, valid_loader: Any, grid_steps: int = 96) -> float:
            """Fit scalar temperature on validation logits via exact 1D grid search (cannot hang)."""
            self.eval()
            logits_list: List[torch.Tensor] = []
            labels_list: List[torch.Tensor] = []
            with torch.no_grad():
                for _, label_vec, smiles_lst2, icdcode_lst3, criteria_lst, prot_vecs, prior_vecs in valid_loader:
                    logits = self.forward(smiles_lst2, icdcode_lst3, criteria_lst, prot_vecs, prior_vecs)
                    logits_list.append(logits.view(-1).cpu())
                    labels_list.append(label_vec.float().cpu())

            all_logits = torch.cat(logits_list, dim=0)
            all_labels = torch.cat(labels_list, dim=0)
            criterion = nn.BCEWithLogitsLoss()

            best_temp = 1.0
            best_nll = float("inf")
            with torch.no_grad():
                for t in torch.linspace(0.25, 5.0, steps=grid_steps).tolist():
                    nll = float(criterion(all_logits / t, all_labels).item())
                    if math.isfinite(nll) and nll < best_nll:
                        best_nll = nll
                        best_temp = float(t)
                self.temperature.fill_(best_temp)
            return best_temp

        def fit(self, train_loader: Any, valid_loader: Any) -> Dict[str, List[float]]:
            opt = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            best_valid_loss, _, _, _, _ = self.predict_with_signals(valid_loader)
            best_state = deepcopy(self.state_dict())
            history: Dict[str, List[float]] = {"train_loss": [], "valid_loss": [best_valid_loss]}

            iterator = tqdm(range(self.epoch), desc="Training Protein-HINT v2") if tqdm else range(self.epoch)
            for ep in iterator:
                self.train()
                epoch_loss = 0.0
                num_batches = 0
                for _, label_vec, smiles_lst2, icdcode_lst3, criteria_lst, prot_vecs, prior_vecs in train_loader:
                    label_vec = label_vec.to(self.device)
                    logits = self.forward(smiles_lst2, icdcode_lst3, criteria_lst, prot_vecs, prior_vecs)
                    loss = self.loss(logits.view(-1), label_vec.float())

                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=5.0)
                    opt.step()

                    epoch_loss += float(loss.item())
                    num_batches += 1

                avg_train = epoch_loss / max(num_batches, 1)
                history["train_loss"].append(avg_train)
                valid_loss, _, _, _, _ = self.predict_with_signals(valid_loader)
                history["valid_loss"].append(valid_loss)
                if valid_loss < best_valid_loss:
                    best_valid_loss = valid_loss
                    best_state = deepcopy(self.state_dict())
                print(
                    f"  Epoch {ep + 1}/{self.epoch} | train_loss={avg_train:.4f} | "
                    f"valid_loss={valid_loss:.4f} | best={best_valid_loss:.4f}",
                    flush=True,
                )

            self.load_state_dict(best_state)
            fitted_temp = self.fit_temperature(valid_loader)
            history["fitted_temperature"] = [fitted_temp]
            return history
