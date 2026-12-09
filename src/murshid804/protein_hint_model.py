"""Protein-HINT: 16-node Hierarchical Interaction Network with Protein & DTI pathways.

Extends HINT's 13-node interaction graph with three biologically grounded nodes:
  - `protein`: ESM-2 target-protein representation (with cross-modal imputation)
  - `DTI`: Drug-Target Interaction module over [molecule, protein, molecule * protein]
  - `protein_disease`: Target-Disease Association over [protein, disease, protein * disease]

Also provides:
  - Auxiliary missing-protein imputation loss
  - Post-hoc temperature scaling fitted strictly on the validation set
  - Structured per-trial signal export (calibrated probability, attention weights,
    DTI/PK/disease-risk norms) for downstream TypeSafe Jev decision-making.
"""

from __future__ import annotations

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


PROTEIN_HINT_NODES: List[str] = [
    "molecule",
    "disease",
    "criteria",
    "protein",
    "DTI",
    "protein_disease",
    "INTERACTION",
    "risk_disease",
    "augment_interaction",
    "A",
    "D",
    "M",
    "E",
    "T",
    "PK",
    "final",
]

PROTEIN_HINT_EDGES: List[Tuple[str, str]] = [
    # 4-modal input clique
    ("disease", "molecule"),
    ("disease", "criteria"),
    ("molecule", "criteria"),
    ("molecule", "protein"),
    ("disease", "protein"),
    ("criteria", "protein"),
    # 4-modal core interaction
    ("disease", "INTERACTION"),
    ("molecule", "INTERACTION"),
    ("criteria", "INTERACTION"),
    ("protein", "INTERACTION"),
    # Biological protein pathways
    ("molecule", "DTI"),
    ("protein", "DTI"),
    ("protein", "protein_disease"),
    ("disease", "protein_disease"),
    # Disease risk & augmented interaction
    ("disease", "risk_disease"),
    ("risk_disease", "augment_interaction"),
    ("INTERACTION", "augment_interaction"),
    ("DTI", "augment_interaction"),
    ("protein_disease", "augment_interaction"),
    # Pharmacokinetics (ADMET -> PK)
    ("molecule", "A"),
    ("molecule", "D"),
    ("molecule", "M"),
    ("molecule", "E"),
    ("molecule", "T"),
    ("A", "PK"),
    ("D", "PK"),
    ("M", "PK"),
    ("E", "PK"),
    ("T", "PK"),
    # Trial outcome node
    ("augment_interaction", "final"),
    ("PK", "final"),
    ("DTI", "final"),
]


def build_protein_hint_adjacency_spec() -> Tuple[List[str], List[List[float]], Dict[str, int]]:
    """Pure-Python adjacency matrix specification for Protein-HINT (testable without torch)."""
    n = len(PROTEIN_HINT_NODES)
    str2num = {name: idx for idx, name in enumerate(PROTEIN_HINT_NODES)}
    adj = [[float(n) if i == j else 0.0 for j in range(n)] for i in range(n)]
    for u, v in PROTEIN_HINT_EDGES:
        i, j = str2num[u], str2num[v]
        adj[i][j] = 1.0
        adj[j][i] = 1.0
    return PROTEIN_HINT_NODES, adj, str2num


if nn is not None:
    from HINT.module import GCN, Highway

    class ProteinHINTModel(nn.Module):
        """16-node Protein-augmented Hierarchical Interaction Network."""

        def __init__(
            self,
            molecule_encoder: nn.Module,
            disease_encoder: nn.Module,
            protocol_encoder: nn.Module,
            protein_encoder: nn.Module,
            device: torch.device,
            global_embed_size: int = 50,
            highway_num_layer: int = 2,
            gnn_hidden_size: int = 50,
            gnn_dropout: float = 0.4,
            epoch: int = 10,
            lr: float = 1e-3,
            weight_decay: float = 1e-4,
            impute_loss_weight: float = 0.1,
            prefix_name: str = "protein_hint",
        ) -> None:
            super().__init__()
            self.molecule_encoder = molecule_encoder
            self.disease_encoder = disease_encoder
            self.protocol_encoder = protocol_encoder
            self.protein_encoder = protein_encoder

            self.device = device
            self.global_embed_size = global_embed_size
            self.highway_num_layer = highway_num_layer
            self.gnn_hidden_size = gnn_hidden_size
            self.epoch = epoch
            self.lr = lr
            self.weight_decay = weight_decay
            self.impute_loss_weight = impute_loss_weight
            self.save_name = prefix_name

            self.f = F.relu
            self.loss = nn.BCEWithLogitsLoss()

            mol_dim = molecule_encoder.embedding_size
            dis_dim = disease_encoder.embedding_size
            prot_dim = protein_encoder.embedding_size
            crit_dim = protocol_encoder.embedding_size

            # 4-modal core interaction
            self.encoder2interaction_fc = nn.Linear(
                mol_dim + dis_dim + crit_dim + prot_dim, global_embed_size
            )
            self.encoder2interaction_highway = Highway(global_embed_size, highway_num_layer)

            # Drug-Target Interaction (DTI): [mol, prot, mol * prot]
            dti_in_dim = mol_dim + prot_dim + min(mol_dim, prot_dim)
            self.dti_fc = nn.Linear(dti_in_dim, global_embed_size)
            self.dti_highway = Highway(global_embed_size, highway_num_layer)

            # Target-Disease Association: [prot, dis, prot * dis]
            pd_in_dim = prot_dim + dis_dim + min(prot_dim, dis_dim)
            self.protein_disease_fc = nn.Linear(pd_in_dim, global_embed_size)
            self.protein_disease_highway = Highway(global_embed_size, highway_num_layer)

            # Risk of disease
            self.risk_disease_fc = nn.Linear(dis_dim, global_embed_size)
            self.risk_disease_highway = Highway(global_embed_size, highway_num_layer)

            # Augmented interaction: [INTERACTION, risk_disease, DTI, protein_disease]
            self.augment_interaction_fc = nn.Linear(global_embed_size * 4, global_embed_size)
            self.augment_interaction_highway = Highway(global_embed_size, highway_num_layer)

            # ADMET & PK
            self.admet_model = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            nn.Linear(mol_dim, global_embed_size),
                            Highway(global_embed_size, highway_num_layer),
                        ]
                    )
                    for _ in range(5)
                ]
            )
            self.pk_fc = nn.Linear(global_embed_size * 5, global_embed_size)
            self.pk_highway = Highway(global_embed_size, highway_num_layer)

            # Trial final node: [PK, augment_interaction, DTI]
            self.trial_fc = nn.Linear(global_embed_size * 3, global_embed_size)
            self.trial_highway = Highway(global_embed_size, highway_num_layer)

            # Graph structure & attentive GCN
            nodes, adj_list, str2num = build_protein_hint_adjacency_spec()
            self.node_names = nodes
            self.str2num = str2num
            self.node_size = len(nodes)
            self.register_buffer("adj", torch.tensor(adj_list, dtype=torch.float32))

            self.gnn = GCN(
                nfeat=global_embed_size,
                nhid=gnn_hidden_size,
                nclass=1,
                dropout=gnn_dropout,
                init="uniform",
            )

            self.graph_attention_model_mat = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            self._make_attention_head() if adj_list[i][j] == 1.0 else None
                            for j in range(self.node_size)
                        ]
                    )
                    for i in range(self.node_size)
                ]
            )

            # Post-hoc temperature scaling scalar (fitted on validation split)
            self.temperature = nn.Parameter(torch.ones(1), requires_grad=False)

            self.to(device)

        def _make_attention_head(self) -> nn.ModuleList:
            return nn.ModuleList(
                [
                    Highway(size=self.global_embed_size * 2, num_layers=self.highway_num_layer),
                    nn.Linear(self.global_embed_size * 2, 1),
                ]
            )

        def _feed_modules(self, x: torch.Tensor, modules: Sequence[nn.Module]) -> torch.Tensor:
            for mod in modules:
                x = self.f(mod(x))
            return x

        def init_pretrain(self, admet_model: nn.Module) -> None:
            self.molecule_encoder = admet_model.molecule_encoder.to(self.device)
            if hasattr(self.molecule_encoder, "device"):
                self.molecule_encoder.device = self.device

        def _build_node_embeddings(
            self,
            smiles_lst2: Any,
            icdcode_lst3: Any,
            criteria_lst: Any,
            protein_vecs: torch.Tensor,
            protein_masks: torch.Tensor,
        ) -> Tuple[List[torch.Tensor], torch.Tensor]:
            molecule_embed = self.molecule_encoder.forward_smiles_lst_lst(smiles_lst2).to(self.device)
            icd_embed = self.disease_encoder.forward_code_lst3(icdcode_lst3).to(self.device)
            protocol_embed = self.protocol_encoder.forward(criteria_lst).to(self.device)
            protein_embed, impute_loss = self.protein_encoder(
                protein_vecs, protein_masks, molecule_embed, icd_embed
            )

            # Multiplicative + concatenated Drug-Target Interaction
            d_mp = min(molecule_embed.shape[1], protein_embed.shape[1])
            dti_in = torch.cat(
                [molecule_embed, protein_embed, molecule_embed[:, :d_mp] * protein_embed[:, :d_mp]],
                dim=1,
            )
            dti_embed = self._feed_modules(dti_in, [self.dti_fc, self.dti_highway])

            # Multiplicative + concatenated Target-Disease Association
            d_pd = min(protein_embed.shape[1], icd_embed.shape[1])
            pd_in = torch.cat(
                [protein_embed, icd_embed, protein_embed[:, :d_pd] * icd_embed[:, :d_pd]],
                dim=1,
            )
            protein_disease_embed = self._feed_modules(
                pd_in, [self.protein_disease_fc, self.protein_disease_highway]
            )

            # 4-modal interaction
            inter_in = torch.cat([molecule_embed, icd_embed, protocol_embed, protein_embed], dim=1)
            interaction_embed = self._feed_modules(
                inter_in, [self.encoder2interaction_fc, self.encoder2interaction_highway]
            )

            # Disease risk
            risk_disease_embed = self._feed_modules(
                icd_embed, [self.risk_disease_fc, self.risk_disease_highway]
            )

            # Augmented interaction
            aug_in = torch.cat(
                [interaction_embed, risk_disease_embed, dti_embed, protein_disease_embed],
                dim=1,
            )
            augment_interaction_embed = self._feed_modules(
                aug_in, [self.augment_interaction_fc, self.augment_interaction_highway]
            )

            # ADMET & PK
            admet_embeds = [
                self._feed_modules(molecule_embed, self.admet_model[idx]) for idx in range(5)
            ]
            pk_embed = self._feed_modules(torch.cat(admet_embeds, dim=1), [self.pk_fc, self.pk_highway])

            # Trial final node
            trial_in = torch.cat([pk_embed, augment_interaction_embed, dti_embed], dim=1)
            trial_embed = self._feed_modules(trial_in, [self.trial_fc, self.trial_highway])

            # Order matches PROTEIN_HINT_NODES exactly
            embedding_lst = [
                molecule_embed,
                icd_embed,
                protocol_embed,
                protein_embed,
                dti_embed,
                protein_disease_embed,
                interaction_embed,
                risk_disease_embed,
                augment_interaction_embed,
                *admet_embeds,
                pk_embed,
                trial_embed,
            ]
            return embedding_lst, impute_loss

        def _compute_attention_matrix(self, node_feature_mat: torch.Tensor) -> torch.Tensor:
            attention_mat = torch.zeros(self.node_size, self.node_size, device=self.device)
            for i in range(self.node_size):
                for j in range(self.node_size):
                    head = self.graph_attention_model_mat[i][j]
                    if head is None:
                        continue
                    pair = torch.cat(
                        [node_feature_mat[i].view(1, -1), node_feature_mat[j].view(1, -1)], dim=1
                    )
                    score = head[1](self.f(head[0](pair)))
                    attention_mat[i, j] = torch.sigmoid(score).squeeze()
            return attention_mat

        def forward(
            self,
            smiles_lst2: Any,
            icdcode_lst3: Any,
            criteria_lst: Any,
            protein_vecs: torch.Tensor,
            protein_masks: torch.Tensor,
            return_details: bool = False,
        ) -> Any:
            embedding_lst, impute_loss = self._build_node_embeddings(
                smiles_lst2, icdcode_lst3, criteria_lst, protein_vecs, protein_masks
            )
            batch_size = embedding_lst[0].shape[0]
            output_lst: List[torch.Tensor] = []
            attention_mats: List[torch.Tensor] = []

            for idx in range(batch_size):
                node_mat = torch.cat([emb[idx].view(1, -1) for emb in embedding_lst], dim=0)
                attn_mat = self._compute_attention_matrix(node_mat)
                # Preserve self-loop weights along diagonal; modulate off-diagonal edges by attention
                weighted_adj = self.adj * (
                    attn_mat + torch.eye(self.node_size, device=self.device)
                )
                gnn_out = self.gnn(node_mat, weighted_adj)
                output_lst.append(gnn_out[-1].view(1, -1))
                if return_details:
                    attention_mats.append(attn_mat.detach().cpu())

            logits = torch.cat(output_lst, dim=0)
            if not return_details:
                return logits, impute_loss

            details = {
                "impute_loss": impute_loss,
                "attention_matrices": attention_mats,
                "dti_norms": embedding_lst[self.str2num["DTI"]].detach().norm(dim=1).cpu().tolist(),
                "pk_norms": embedding_lst[self.str2num["PK"]].detach().norm(dim=1).cpu().tolist(),
                "protein_disease_norms": (
                    embedding_lst[self.str2num["protein_disease"]].detach().norm(dim=1).cpu().tolist()
                ),
                "risk_disease_norms": (
                    embedding_lst[self.str2num["risk_disease"]].detach().norm(dim=1).cpu().tolist()
                ),
            }
            return logits, details

        @torch.no_grad()
        def predict_with_signals(
            self, dataloader: Any
        ) -> Tuple[float, Dict[str, float], Dict[str, Dict[str, Any]], List[int], List[float]]:
            """Evaluate a dataloader and return calibrated predictions + Jev-ready signals."""
            was_training = self.training
            self.eval()
            total_loss = 0.0
            nctid2predict: Dict[str, float] = {}
            nctid2signals: Dict[str, Dict[str, Any]] = {}
            labels_all: List[int] = []
            probs_all: List[float] = []

            idx_final = self.str2num["final"]
            idx_pk = self.str2num["PK"]
            idx_dti = self.str2num["DTI"]
            idx_aug = self.str2num["augment_interaction"]
            idx_pd = self.str2num["protein_disease"]
            idx_rd = self.str2num["risk_disease"]
            temp = float(self.temperature.detach().cpu().item())

            for nctid_lst, label_vec, smiles_lst2, icdcode_lst3, criteria_lst, prot_vecs, prot_masks in dataloader:
                label_vec_dev = label_vec.to(self.device)
                logits, details = self.forward(
                    smiles_lst2,
                    icdcode_lst3,
                    criteria_lst,
                    prot_vecs,
                    prot_masks,
                    return_details=True,
                )
                logits_1d = logits.view(-1)
                loss = self.loss(logits_1d, label_vec_dev.float())
                total_loss += float(loss.item())

                raw_probs = torch.sigmoid(logits_1d).cpu().tolist()
                cal_probs = torch.sigmoid(logits_1d / max(temp, 1e-3)).cpu().tolist()
                logits_cpu = logits_1d.cpu().tolist()
                masks_cpu = prot_masks.cpu().tolist()
                labels_cpu = [int(v.item()) for v in label_vec]

                for i, nctid in enumerate(nctid_lst):
                    attn = details["attention_matrices"][i]
                    cal_p = float(cal_probs[i])
                    nctid2predict[nctid] = cal_p
                    labels_all.append(labels_cpu[i])
                    probs_all.append(cal_p)

                    nctid2signals[nctid] = {
                        "nctid": nctid,
                        "label": labels_cpu[i],
                        "prob_calibrated": round(cal_p, 6),
                        "prob_raw": round(float(raw_probs[i]), 6),
                        "logit": round(float(logits_cpu[i]), 6),
                        "temperature": round(temp, 4),
                        "has_protein_target": bool(masks_cpu[i] > 0.5),
                        "attn_pk_to_final": round(float(attn[idx_pk, idx_final].item()), 4),
                        "attn_dti_to_final": round(float(attn[idx_dti, idx_final].item()), 4),
                        "attn_aug_to_final": round(float(attn[idx_aug, idx_final].item()), 4),
                        "attn_dti_to_aug": round(float(attn[idx_dti, idx_aug].item()), 4),
                        "attn_protein_disease_to_aug": round(float(attn[idx_pd, idx_aug].item()), 4),
                        "attn_risk_disease_to_aug": round(float(attn[idx_rd, idx_aug].item()), 4),
                        "dti_signal_norm": round(float(details["dti_norms"][i]), 4),
                        "pk_signal_norm": round(float(details["pk_norms"][i]), 4),
                        "protein_disease_norm": round(float(details["protein_disease_norms"][i]), 4),
                        "risk_disease_norm": round(float(details["risk_disease_norms"][i]), 4),
                    }

            if was_training:
                self.train()
            return total_loss, nctid2predict, nctid2signals, labels_all, probs_all

        def fit_temperature(self, valid_loader: Any, max_iter: int = 50) -> float:
            """Fit a single scalar temperature parameter on validation logits (NLL minimization)."""
            self.eval()
            logits_list: List[torch.Tensor] = []
            labels_list: List[torch.Tensor] = []
            with torch.no_grad():
                for _, label_vec, smiles_lst2, icdcode_lst3, criteria_lst, prot_vecs, prot_masks in valid_loader:
                    logits, _ = self.forward(
                        smiles_lst2, icdcode_lst3, criteria_lst, prot_vecs, prot_masks
                    )
                    logits_list.append(logits.view(-1).cpu())
                    labels_list.append(label_vec.float().cpu())

            all_logits = torch.cat(logits_list, dim=0)
            all_labels = torch.cat(labels_list, dim=0)

            log_temp = torch.zeros(1, requires_grad=True)
            optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=max_iter)
            criterion = nn.BCEWithLogitsLoss()

            def closure() -> torch.Tensor:
                optimizer.zero_grad()
                t = torch.exp(log_temp).clamp(min=0.25, max=5.0)
                loss = criterion(all_logits / t, all_labels)
                loss.backward()
                return loss

            optimizer.step(closure)
            best_temp = float(torch.exp(log_temp).clamp(min=0.25, max=5.0).item())
            with torch.no_grad():
                self.temperature.fill_(best_temp)
            return best_temp

        def fit(
            self,
            train_loader: Any,
            valid_loader: Any,
        ) -> Dict[str, List[float]]:
            """Train Protein-HINT with best-validation-loss checkpointing + temperature scaling."""
            opt = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            best_valid_loss, _, _, _, _ = self.predict_with_signals(valid_loader)
            best_state = deepcopy(self.state_dict())
            history: Dict[str, List[float]] = {"train_loss": [], "valid_loss": [best_valid_loss]}

            iterator = tqdm(range(self.epoch), desc="Training Protein-HINT") if tqdm else range(self.epoch)
            for _ in iterator:
                self.train()
                epoch_loss = 0.0
                num_batches = 0
                for _, label_vec, smiles_lst2, icdcode_lst3, criteria_lst, prot_vecs, prot_masks in train_loader:
                    label_vec = label_vec.to(self.device)
                    logits, impute_loss = self.forward(
                        smiles_lst2, icdcode_lst3, criteria_lst, prot_vecs, prot_masks
                    )
                    bce_loss = self.loss(logits.view(-1), label_vec.float())
                    total_loss = bce_loss + self.impute_loss_weight * impute_loss

                    opt.zero_grad()
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=5.0)
                    opt.step()

                    epoch_loss += float(total_loss.item())
                    num_batches += 1

                history["train_loss"].append(epoch_loss / max(num_batches, 1))
                valid_loss, _, _, _, _ = self.predict_with_signals(valid_loader)
                history["valid_loss"].append(valid_loss)
                if valid_loss < best_valid_loss:
                    best_valid_loss = valid_loss
                    best_state = deepcopy(self.state_dict())

            self.load_state_dict(best_state)
            fitted_temp = self.fit_temperature(valid_loader)
            history["fitted_temperature"] = [fitted_temp]
            return history
