"""Faithful PyTorch and scikit-learn implementations of all 9 locally reproducible
Task 1 baselines under the strict Train/Val/Test protocol.

Neural end-to-end / chunked models:
- LRPPIModel        (LR_PPI: Stacked Autoencoder + pair MLP over 553-D AC+CT)
- DPPIModel         (DPPI: 4-layer Siamese 1D-CNN + symmetric dual-linear head)
- PIPRModel         (PIPR: 5-stage Siamese Residual Conv1d+BiGRU RCNN over vec5_CTC)
- VectorizedKGFGNN  (KGF-GNN: dual-branch sum-aggregation GNN over PAN+PPI + Softmax MLP)
- ESM2PredictorNet  (ESM-2: 3-layer MLP over frozen ESM-2 3B 2560-D embeddings)

Classical / hybrid fold runners (all strictly fit on Train, select on Val, eval Test once):
- run_lppi_fold     (LPPI: Train-only PPI DeepWalk + Logistic Regression)
- run_mtv_ppi_fold  (MTV-PPI: CTriad + Train-only PPI DeepWalk + Random Forest)
- run_hnsppi_fold   (HNSPPI: 3-mer W2V + Train-only PPI Node2Vec + Nystrom RBF-SVM/Logistic)
- run_erescnn_fold  (EResCNN: Residual 1D-CNN feature extractor + RF/ET/HistGB ensemble)
"""

from copy import deepcopy
from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from strict_eval_utils import compute_binary_metrics, train_and_validate_fold


def _init_weights(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


# ---------------------------------------------------------------------------
# 1. LR_PPI: Stacked Autoencoder + Pair MLP
# ---------------------------------------------------------------------------
class LRPPIModel(nn.Module):
    def __init__(self, protein_features: torch.Tensor, dropout: float = 0.3):
        super().__init__()
        self.register_buffer("prot_feat", protein_features.float(), persistent=False)
        in_dim = int(protein_features.size(1))
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, in_dim),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        _init_weights(self)

    def pretrain_sae(self, device: torch.device, epochs: int = 15, lr: float = 1e-3) -> None:
        self.to(device)
        opt = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()), lr=lr
        )
        mse = nn.MSELoss()
        self.train()
        x_all = self.prot_feat.to(device)
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            recon = self.decoder(self.encoder(x_all))
            loss = mse(recon, x_all)
            loss.backward()
            opt.step()

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        z = self.encoder(self.prot_feat)
        p = pairs.long()
        pair_repr = torch.cat([z[p[:, 0]], z[p[:, 1]]], dim=1)
        return self.classifier(pair_repr)


# ---------------------------------------------------------------------------
# 2. DPPI: Siamese 1D-CNN + Symmetric Dual-Linear Projection
# ---------------------------------------------------------------------------
class DPPIModel(nn.Module):
    def __init__(
        self,
        onehot_seqs: torch.Tensor,
        chunk_size: int = 512,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        self.register_buffer("seq_tensor", onehot_seqs.float(), persistent=False)
        self.chunk_size = int(chunk_size)
        self.use_checkpoint = bool(use_checkpoint)

        self.conv = nn.Sequential(
            nn.Conv1d(20, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AvgPool1d(4),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AvgPool1d(4),
            nn.Conv1d(128, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.AvgPool1d(4),
            nn.Conv1d(256, 512, kernel_size=5, padding=2),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(1),
        )
        self.lin1 = nn.Sequential(
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
        )
        self.lin2 = nn.Sequential(
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(1024, 1),
            nn.Sigmoid(),
        )
        _init_weights(self)

    def _encode_chunk(self, x_chunk: torch.Tensor) -> torch.Tensor:
        if x_chunk.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return self.conv(x_chunk).float()
        return self.conv(x_chunk)

    def encode_proteins(self) -> torch.Tensor:
        outs = []
        n = self.seq_tensor.size(0)
        for start in range(0, n, self.chunk_size):
            c = self.seq_tensor[start : start + self.chunk_size]
            if self.training and self.use_checkpoint and c.is_cuda:
                outs.append(checkpoint(self._encode_chunk, c, use_reentrant=False))
            else:
                outs.append(self._encode_chunk(c))
        return torch.cat(outs, dim=0)

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        h = self.encode_proteins()
        r1 = torch.cat([self.lin1(h), self.lin2(h)], dim=1)
        r2 = torch.cat([self.lin2(h), self.lin1(h)], dim=1)
        p = pairs.long()
        return self.head(r1[p[:, 0]] * r2[p[:, 1]])


# ---------------------------------------------------------------------------
# 3. PIPR: 5-Stage Siamese Residual RCNN (Conv1d + MaxPool1d + BiGRU)
# ---------------------------------------------------------------------------
class _PIPRStage(nn.Module):
    def __init__(self, in_ch: int, hidden_dim: int):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, hidden_dim, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(3)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]
        c = self.pool(self.conv(x))  # [B, H, L//3]
        g, _ = self.gru(c.transpose(1, 2))  # [B, L//3, 2H]
        return torch.cat([g.transpose(1, 2), c], dim=1)  # [B, 3H, L//3]


class PIPRModel(nn.Module):
    def __init__(
        self,
        vec5_ctc_tensor: torch.Tensor,
        hidden_dim: int = 25,
        chunk_size: int = 512,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        # Store as [N, C=13, L=512]
        self.register_buffer("seq_tensor", vec5_ctc_tensor.float().transpose(1, 2).contiguous(), persistent=False)
        in_dim = int(self.seq_tensor.size(1))
        self.chunk_size = int(chunk_size)
        self.use_checkpoint = bool(use_checkpoint)

        self.stage1 = _PIPRStage(in_dim, hidden_dim)
        self.stage2 = _PIPRStage(hidden_dim * 3, hidden_dim)
        self.stage3 = _PIPRStage(hidden_dim * 3, hidden_dim)
        self.stage4 = _PIPRStage(hidden_dim * 3, hidden_dim)
        self.stage5 = _PIPRStage(hidden_dim * 3, hidden_dim)
        self.final_conv = nn.Conv1d(hidden_dim * 3, hidden_dim, kernel_size=3, padding=1)
        self.gap = nn.AdaptiveAvgPool1d(1)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 100),
            nn.LeakyReLU(0.3),
            nn.Linear(100, 16),
            nn.LeakyReLU(0.3),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
        _init_weights(self)

    def _encode_chunk(self, x_chunk: torch.Tensor) -> torch.Tensor:
        if x_chunk.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                h = self.stage1(x_chunk)
                h = self.stage2(h)
                h = self.stage3(h)
                h = self.stage4(h)
                h = self.stage5(h)
                h = self.gap(self.final_conv(h)).squeeze(-1)
            return h.float()
        h = self.stage1(x_chunk)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        h = self.stage5(h)
        return self.gap(self.final_conv(h)).squeeze(-1)

    def encode_proteins(self) -> torch.Tensor:
        outs = []
        n = self.seq_tensor.size(0)
        for start in range(0, n, self.chunk_size):
            c = self.seq_tensor[start : start + self.chunk_size]
            if self.training and self.use_checkpoint and c.is_cuda:
                outs.append(checkpoint(self._encode_chunk, c, use_reentrant=False))
            else:
                outs.append(self._encode_chunk(c))
        return torch.cat(outs, dim=0)

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        s = self.encode_proteins()
        p = pairs.long()
        return self.head(s[p[:, 0]] * s[p[:, 1]])


# ---------------------------------------------------------------------------
# 4. KGF-GNN: Exact Dual-Branch Sum-Aggregation GNN + Softmax MLP Fusion
# ---------------------------------------------------------------------------
class VectorizedSumGNNLayer(nn.Module):
    def __init__(
        self,
        dimension: int,
        sample_size: int,
        dkg: torch.Tensor,
        num_nodes: int = 4283,
        is_ppi: bool = False,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        dkg_long = dkg.long().cpu()
        self.sample_size = int(sample_size)
        self.dimension = int(dimension)
        self.is_ppi = bool(is_ppi)
        self.use_checkpoint = bool(use_checkpoint)

        self.num_nodes = max(int(num_nodes), int(dkg_long[:, 0].max().item()) + 1)
        self.relation_number = int(dkg_long[:, 2].max().item()) + 1
        self.tail_number = max(
            self.num_nodes if self.is_ppi else 0,
            int(dkg_long[:, 1].max().item()) + 1,
        )

        self.drug_embedding = nn.Embedding(self.num_nodes, self.dimension)
        self.relation_embedding = nn.Embedding(self.relation_number, self.dimension)
        self.tail_embedding = nn.Embedding(self.tail_number, self.dimension)
        self.fc_sem = nn.Linear(self.dimension, self.dimension)
        self.fc_out = nn.Sequential(
            nn.Linear(self.dimension * 2, self.dimension),
            nn.BatchNorm1d(self.dimension),
        )
        _init_weights(self)
        nn.init.xavier_uniform_(self.drug_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)
        nn.init.xavier_uniform_(self.tail_embedding.weight)

        self.register_buffer("edge_sources", dkg_long[:, 0])
        self.register_buffer("edge_tails", dkg_long[:, 1])
        self.register_buffer("edge_relations", dkg_long[:, 2])

        node_edge_lists = [[] for _ in range(self.num_nodes)]
        for idx, src in enumerate(dkg_long[:, 0].tolist()):
            node_edge_lists[src].append(idx)

        low_edges = []
        high_lists = []
        for edge_list in node_edge_lists:
            if not edge_list:
                continue
            if self.sample_size <= 0 or len(edge_list) <= self.sample_size:
                low_edges.extend(edge_list)
            else:
                high_lists.append(edge_list)

        self.register_buffer(
            "low_deg_edges",
            torch.tensor(low_edges, dtype=torch.long)
            if low_edges
            else torch.empty(0, dtype=torch.long),
        )
        if high_lists and self.sample_size > 0:
            max_deg = max(len(lst) for lst in high_lists)
            table = torch.zeros((len(high_lists), max_deg), dtype=torch.long)
            mask = torch.zeros((len(high_lists), max_deg), dtype=torch.bool)
            for row_idx, lst in enumerate(high_lists):
                table[row_idx, : len(lst)] = torch.tensor(lst, dtype=torch.long)
                mask[row_idx, : len(lst)] = True
            self.register_buffer("high_edge_table", table)
            self.register_buffer("high_valid_mask", mask)
        else:
            self.register_buffer("high_edge_table", torch.empty((0, 0), dtype=torch.long))
            self.register_buffer("high_valid_mask", torch.empty((0, 0), dtype=torch.bool))

    def _sample_edge_indices(self) -> torch.Tensor:
        if self.high_edge_table.numel() == 0 or self.sample_size <= 0:
            return self.low_deg_edges
        rand = torch.rand(
            self.high_valid_mask.shape, device=self.high_edge_table.device, dtype=torch.float32
        ).masked_fill(~self.high_valid_mask, -1.0)
        topk_pos = torch.topk(rand, k=self.sample_size, dim=1, largest=True).indices
        sampled_high = torch.gather(self.high_edge_table, 1, topk_pos).reshape(-1)
        if self.low_deg_edges.numel() == 0:
            return sampled_high
        return torch.cat([self.low_deg_edges, sampled_high], dim=0)

    def aggregate_neighbors(
        self,
        h_drug: torch.Tensor,
        h_tail: torch.Tensor,
        h_rel: torch.Tensor,
        src_nodes: torch.Tensor,
        dst_nodes: torch.Tensor,
        rel_ids: torch.Tensor,
    ) -> torch.Tensor:
        if src_nodes.numel() == 0:
            return torch.zeros_like(h_drug)
        hadamard = h_drug[src_nodes] * h_rel[rel_ids]
        sem_score = torch.sum(self.fc_sem(hadamard), dim=1, keepdim=True)
        temp_emb = sem_score * h_tail[dst_nodes]
        neigh_emb = torch.zeros_like(h_drug)
        neigh_emb.index_add_(0, src_nodes, temp_emb)
        return neigh_emb

    def forward(self) -> torch.Tensor:
        selected = self._sample_edge_indices()
        src_nodes = self.edge_sources[selected]
        dst_nodes = self.edge_tails[selected]
        rel_ids = self.edge_relations[selected]
        h_drug = self.drug_embedding.weight
        h_tail = self.tail_embedding.weight
        h_rel = self.relation_embedding.weight

        if self.training and self.use_checkpoint:
            neigh_emb = checkpoint(
                self.aggregate_neighbors,
                h_drug,
                h_tail,
                h_rel,
                src_nodes,
                dst_nodes,
                rel_ids,
                use_reentrant=False,
            )
        else:
            neigh_emb = self.aggregate_neighbors(
                h_drug, h_tail, h_rel, src_nodes, dst_nodes, rel_ids
            )
        return self.fc_out(torch.cat([h_drug, neigh_emb], dim=1))


class VectorizedKGFGNN(nn.Module):
    def __init__(
        self,
        kg1: torch.Tensor,
        kg2: torch.Tensor,
        num_proteins: int = 4283,
        kg_dim: int = 256,
        ppi_dim: int = 1024,
        sample_number: int = 20,
        dropout: float = 0.3,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        self.gnn_pan = VectorizedSumGNNLayer(
            dimension=kg_dim,
            sample_size=sample_number,
            dkg=kg1,
            num_nodes=num_proteins,
            is_ppi=False,
            use_checkpoint=use_checkpoint,
        )
        self.gnn_ppi = VectorizedSumGNNLayer(
            dimension=ppi_dim,
            sample_size=sample_number,
            dkg=kg2,
            num_nodes=num_proteins,
            is_ppi=True,
            use_checkpoint=use_checkpoint,
        )
        dim = kg_dim + ppi_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.BatchNorm1d(dim),
            nn.Softmax(dim=1),
            nn.Dropout(dropout),
            nn.Linear(dim, dim // 2),
            nn.BatchNorm1d(dim // 2),
            nn.Softmax(dim=1),
            nn.Linear(dim // 2, 1),
            nn.BatchNorm1d(1),
            nn.Sigmoid(),
        )
        _init_weights(self.fusion_mlp)

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        emb = torch.cat([self.gnn_pan(), self.gnn_ppi()], dim=1)
        p = pairs.long()
        pair_repr = torch.cat([emb[p[:, 0]], emb[p[:, 1]]], dim=1).float()
        return self.fusion_mlp(pair_repr)


# ---------------------------------------------------------------------------
# 5. ESM-2: MLP Classifier over Precomputed ESM-2 3B (2560-D) Embeddings
# ---------------------------------------------------------------------------
class ESM2PredictorNet(nn.Module):
    def __init__(self, esm_embeddings: torch.Tensor, dropout: float = 0.5):
        super().__init__()
        self.register_buffer("seq_embeddings", esm_embeddings.float(), persistent=False)
        dim = int(esm_embeddings.size(1))
        self.classifier = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim // 2),
            nn.BatchNorm1d(dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, 1),
            nn.Sigmoid(),
        )
        _init_weights(self)

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        p = pairs.long()
        pair_repr = torch.cat([self.seq_embeddings[p[:, 0]], self.seq_embeddings[p[:, 1]]], dim=1)
        return self.classifier(pair_repr)


# ---------------------------------------------------------------------------
# 6. EResCNN Stage-1 Residual 1D-CNN Descriptor Extractor
# ---------------------------------------------------------------------------
class _ResBlock1D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(ch),
            nn.ReLU(inplace=True),
            nn.Conv1d(ch, ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.net(x))


class EResCNNSeqNet(nn.Module):
    def __init__(self, prot_desc: torch.Tensor, dropout: float = 0.3):
        super().__init__()
        # prot_desc: [N, 573]
        self.register_buffer("prot_desc", prot_desc.float(), persistent=False)
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )
        self.res1 = _ResBlock1D(32)
        self.res2 = _ResBlock1D(32)
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool1d(16),
            nn.Flatten(1),
            nn.Linear(32 * 16, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        _init_weights(self)

    def extract_pair_features(self, pairs: torch.Tensor) -> torch.Tensor:
        x = self.prot_desc.unsqueeze(1)  # [N, 1, 573]
        h = self.proj(self.res2(self.res1(self.stem(x))))  # [N, 64]
        p = pairs.long()
        return torch.cat([h[p[:, 0]], h[p[:, 1]]], dim=1)  # [B, 128]

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_pair_features(pairs))


# ---------------------------------------------------------------------------
# 7. Classical & Hybrid Fold Runners (Strict Train -> Val -> Sealed Test)
# ---------------------------------------------------------------------------
def _pair_concat(node_feat: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    return np.concatenate([node_feat[pairs[:, 0]], node_feat[pairs[:, 1]]], axis=1)


def run_lppi_fold(
    train_pairs: np.ndarray,
    train_y: np.ndarray,
    val_pairs: np.ndarray,
    val_y: np.ndarray,
    test_pairs: np.ndarray,
    test_y: np.ndarray,
    graph_emb_128: np.ndarray,
    seed: int = 42,
) -> Dict[str, object]:
    x_tr = _pair_concat(graph_emb_128, train_pairs)
    x_va = _pair_concat(graph_emb_128, val_pairs)
    x_te = _pair_concat(graph_emb_128, test_pairs)

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_va_s = scaler.transform(x_va)
    x_te_s = scaler.transform(x_te)

    best_score = -1.0
    best_c = None
    best_clf = None
    best_val_metrics = None

    for c_val in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs", random_state=seed)
        clf.fit(x_tr_s, train_y)
        val_prob = clf.predict_proba(x_va_s)[:, 1]
        vm = compute_binary_metrics(val_y, val_prob)
        if vm["ACC"] > best_score:
            best_score = vm["ACC"]
            best_c = c_val
            best_clf = clf
            best_val_metrics = vm

    test_prob = best_clf.predict_proba(x_te_s)[:, 1]
    test_metrics = compute_binary_metrics(test_y, test_prob)
    return {
        "best_epoch": f"C={best_c}",
        "best_val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
    }


def run_mtv_ppi_fold(
    train_pairs: np.ndarray,
    train_y: np.ndarray,
    val_pairs: np.ndarray,
    val_y: np.ndarray,
    test_pairs: np.ndarray,
    test_y: np.ndarray,
    ct_343: np.ndarray,
    graph_emb_128: np.ndarray,
    seed: int = 42,
) -> Dict[str, object]:
    node_feat = np.concatenate([ct_343, graph_emb_128], axis=1)
    x_tr = _pair_concat(node_feat, train_pairs)
    x_va = _pair_concat(node_feat, val_pairs)
    x_te = _pair_concat(node_feat, test_pairs)

    best_score = -1.0
    best_depth = None
    best_clf = None
    best_val_metrics = None

    for max_depth in (15, 25, None):
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=max_depth,
            n_jobs=-1,
            random_state=seed,
        )
        clf.fit(x_tr, train_y)
        val_prob = clf.predict_proba(x_va)[:, 1]
        vm = compute_binary_metrics(val_y, val_prob)
        if vm["ACC"] > best_score:
            best_score = vm["ACC"]
            best_depth = max_depth
            best_clf = clf
            best_val_metrics = vm

    test_prob = best_clf.predict_proba(x_te)[:, 1]
    test_metrics = compute_binary_metrics(test_y, test_prob)
    return {
        "best_epoch": f"depth={best_depth}",
        "best_val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
    }


def run_hnsppi_fold(
    train_pairs: np.ndarray,
    train_y: np.ndarray,
    val_pairs: np.ndarray,
    val_y: np.ndarray,
    test_pairs: np.ndarray,
    test_y: np.ndarray,
    w2v_100: np.ndarray,
    node2vec_100: np.ndarray,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, object]:
    raw_node = np.concatenate([node2vec_100, w2v_100], axis=1).astype(np.float32)
    norms = np.linalg.norm(raw_node, axis=1, keepdims=True)
    node_feat = np.divide(raw_node, np.maximum(norms, 1e-12), dtype=np.float32)

    x_tr = _pair_concat(node_feat, train_pairs)
    x_va = _pair_concat(node_feat, val_pairs)
    x_te = _pair_concat(node_feat, test_pairs)

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_va_s = scaler.transform(x_va)
    x_te_s = scaler.transform(x_te)

    best_score = -1.0
    best_cfg = None
    best_val_metrics = None
    best_bundle = None

    y_tr_t = torch.tensor(train_y, dtype=torch.float32, device=device).unsqueeze(1)
    loss_fn = nn.BCELoss()

    for gamma, wd in ((0.0025, 1e-4), (0.01, 1e-4), (0.05, 1e-4), (0.01, 1e-3)):
        nys = Nystroem(kernel="rbf", n_components=1500, gamma=gamma, random_state=seed)
        z_tr = torch.tensor(nys.fit_transform(x_tr_s), dtype=torch.float32, device=device)
        z_va = torch.tensor(nys.transform(x_va_s), dtype=torch.float32, device=device)

        clf = nn.Sequential(nn.Linear(1500, 1), nn.Sigmoid()).to(device)
        opt = torch.optim.Adam(clf.parameters(), lr=1e-2, weight_decay=wd)
        n_tr = z_tr.size(0)
        for _ in range(30):
            clf.train()
            perm = torch.randperm(n_tr, device=device)
            for start in range(0, n_tr, 8192):
                idx = perm[start : start + 8192]
                opt.zero_grad(set_to_none=True)
                l = loss_fn(clf(z_tr[idx]), y_tr_t[idx])
                l.backward()
                opt.step()

        clf.eval()
        with torch.no_grad():
            val_prob = clf(z_va).detach().cpu().numpy().reshape(-1)
        vm = compute_binary_metrics(val_y, val_prob)
        if vm["ACC"] > best_score:
            best_score = vm["ACC"]
            best_cfg = (gamma, wd)
            best_val_metrics = vm
            best_bundle = (nys, deepcopy(clf.state_dict()))

    nys_best, clf_state = best_bundle
    z_te = torch.tensor(nys_best.transform(x_te_s), dtype=torch.float32, device=device)
    clf_best = nn.Sequential(nn.Linear(1500, 1), nn.Sigmoid()).to(device)
    clf_best.load_state_dict(clf_state)
    clf_best.eval()
    with torch.no_grad():
        test_prob = clf_best(z_te).detach().cpu().numpy().reshape(-1)
    test_metrics = compute_binary_metrics(test_y, test_prob)

    return {
        "best_epoch": f"g={best_cfg[0]},wd={best_cfg[1]}",
        "best_val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
    }


def run_erescnn_fold(
    train_pairs: np.ndarray,
    train_y: np.ndarray,
    val_pairs: np.ndarray,
    val_y: np.ndarray,
    test_pairs: np.ndarray,
    test_y: np.ndarray,
    desc_573: np.ndarray,
    device: torch.device,
    epochs: int = 30,
    seed: int = 42,
) -> Dict[str, object]:
    scaler = StandardScaler()
    desc_std = scaler.fit_transform(desc_573).astype(np.float32)

    x_tr_t = torch.tensor(train_pairs, dtype=torch.long)
    y_tr_t = torch.tensor(train_y, dtype=torch.float32).unsqueeze(1)
    x_va_t = torch.tensor(val_pairs, dtype=torch.long)
    y_va_t = torch.tensor(val_y, dtype=torch.float32)
    x_te_t = torch.tensor(test_pairs, dtype=torch.long, device=device)

    model = EResCNNSeqNet(torch.tensor(desc_std, dtype=torch.float32), dropout=0.3)
    # Train Stage-1 RCNN with Val-only checkpointing (no test evaluation inside loop)
    model_dev = model.to(device)
    opt = torch.optim.Adam(model_dev.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCELoss()
    x_tr_dev = x_tr_t.to(device)
    y_tr_dev = y_tr_t.to(device)
    x_va_dev = x_va_t.to(device)
    n_tr = x_tr_dev.size(0)

    best_rcnn_score = -1.0
    best_state = None
    best_epoch = 0
    for ep in range(1, epochs + 1):
        model_dev.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, 8192):
            idx = perm[start : start + 8192]
            opt.zero_grad(set_to_none=True)
            l = loss_fn(model_dev(x_tr_dev[idx]), y_tr_dev[idx])
            l.backward()
            opt.step()
        model_dev.eval()
        with torch.no_grad():
            vp = model_dev(x_va_dev).detach().cpu().numpy().reshape(-1)
        vm = compute_binary_metrics(val_y, vp)
        if vm["ACC"] > best_rcnn_score:
            best_rcnn_score = vm["ACC"]
            best_state = deepcopy(model_dev.state_dict())
            best_epoch = ep

    model_dev.load_state_dict(best_state)
    model_dev.eval()
    with torch.no_grad():
        z_tr = model_dev.extract_pair_features(x_tr_dev).detach().cpu().numpy()
        z_va = model_dev.extract_pair_features(x_va_dev).detach().cpu().numpy()
        z_te = model_dev.extract_pair_features(x_te_t).detach().cpu().numpy()
        p_va_rcnn = model_dev(x_va_dev).detach().cpu().numpy().reshape(-1)
        p_te_rcnn = model_dev(x_te_t).detach().cpu().numpy().reshape(-1)

    rf = RandomForestClassifier(n_estimators=200, max_depth=25, n_jobs=-1, random_state=seed)
    et = ExtraTreesClassifier(n_estimators=200, max_depth=25, n_jobs=-1, random_state=seed)
    hgb = HistGradientBoostingClassifier(max_iter=200, random_state=seed)

    rf.fit(z_tr, train_y)
    et.fit(z_tr, train_y)
    hgb.fit(z_tr, train_y)

    p_va_rf = rf.predict_proba(z_va)[:, 1]
    p_va_et = et.predict_proba(z_va)[:, 1]
    p_va_hgb = hgb.predict_proba(z_va)[:, 1]

    p_te_rf = rf.predict_proba(z_te)[:, 1]
    p_te_et = et.predict_proba(z_te)[:, 1]
    p_te_hgb = hgb.predict_proba(z_te)[:, 1]

    candidates = [
        ("RCNN", p_va_rcnn, p_te_rcnn),
        ("RF", p_va_rf, p_te_rf),
        ("ET", p_va_et, p_te_et),
        ("HistGB", p_va_hgb, p_te_hgb),
        ("Ens3", (p_va_rf + p_va_et + p_va_hgb) / 3.0, (p_te_rf + p_te_et + p_te_hgb) / 3.0),
        ("Ens4", 0.25 * (p_va_rcnn + p_va_rf + p_va_et + p_va_hgb), 0.25 * (p_te_rcnn + p_te_rf + p_te_et + p_te_hgb)),
    ]

    best_ens_score = -1.0
    best_name = None
    best_val_metrics = None
    best_test_prob = None
    for name, vp, tp in candidates:
        vm = compute_binary_metrics(val_y, vp)
        if vm["ACC"] > best_ens_score:
            best_ens_score = vm["ACC"]
            best_name = name
            best_val_metrics = vm
            best_test_prob = tp

    test_metrics = compute_binary_metrics(test_y, best_test_prob)
    return {
        "best_epoch": f"ep{best_epoch}+{best_name}",
        "best_val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
    }
