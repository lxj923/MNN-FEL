"""Clean, parameterized, GPU-vectorized MNN-FEL model for strict Task 1 experiments.

Faithfully implements MNN-FEL.tex Eqs. (1)-(14):
- VectorizedGATLayer (PAN & PPI branches, configurable dim, sample_size, num_layers)
- ESMLSTMAttentionEncoder (frozen ESM-2 token embeddings + linear proj + BiLSTM + attention)
- GOEncoderLayer (3-branch BP/MF/CC encoder with proportional output dimensions)
- AnchorAttentionFusionLayer (PPI-anchored scalar attention weighting + pair MLP)
"""

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class MNNFELConfig:
    pan_dim: int = 32
    ppi_dim: int = 512
    seq_dim: int = 64
    go_dim: int = 64
    sample_number: int = 90
    gat_layers: int = 1
    dropout: float = 0.3
    num_proteins: int = 4283
    esm_proj_dim: int = 256
    lstm_hidden_dim: int = 64
    esm_chunk_size: int = 512
    use_checkpoint: bool = True
    use_seq_fp16: bool = True


class _GATMessagePassingBlock(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.fc_sem = nn.Linear(dimension, dimension)
        self.fc_q = nn.Linear(dimension, dimension, bias=False)
        self.fc_k = nn.Linear(dimension, dimension, bias=False)
        self.fc_att = nn.Linear(dimension * 2, 1, bias=False)
        self.fc_out = nn.Sequential(
            nn.Linear(dimension * 2, dimension),
            nn.BatchNorm1d(dimension),
        )

    def aggregate_neighbors(
        self,
        h_curr: torch.Tensor,
        h_tail_all: torch.Tensor,
        h_rel_all: torch.Tensor,
        src_nodes: torch.Tensor,
        dst_nodes: torch.Tensor,
        rel_ids: torch.Tensor,
        num_nodes: int,
        is_ppi: bool,
        layer_idx: int,
    ) -> torch.Tensor:
        if src_nodes.numel() == 0:
            return torch.zeros_like(h_curr)

        h_src = h_curr[src_nodes]
        h_dst = (h_curr if (is_ppi and layer_idx > 0) else h_tail_all)[dst_nodes]
        h_rel = h_rel_all[rel_ids]

        att = F.leaky_relu(
            self.fc_att(torch.cat([self.fc_q(h_src), self.fc_k(h_dst)], dim=1))
        ).squeeze(-1)

        # Numerically stable per-source-node softmax
        max_per_node = torch.full(
            (num_nodes,), float("-inf"), device=h_curr.device, dtype=att.dtype
        )
        max_per_node.scatter_reduce_(0, src_nodes, att, reduce="amax", include_self=True)
        att_exp = torch.exp(att - max_per_node[src_nodes])
        denom = torch.zeros(num_nodes, device=h_curr.device, dtype=att.dtype)
        denom.scatter_add_(0, src_nodes, att_exp)
        alpha = att_exp / denom[src_nodes].clamp_min(1e-12)

        sem_score = torch.sum(self.fc_sem(h_src * h_rel), dim=1)
        weighted_emb = (sem_score.unsqueeze(1) * h_dst) * alpha.unsqueeze(1)

        neigh_emb = torch.zeros_like(h_curr)
        neigh_emb.index_add_(0, src_nodes, weighted_emb)
        return neigh_emb

    def forward(
        self,
        h_curr: torch.Tensor,
        h_tail_all: torch.Tensor,
        h_rel_all: torch.Tensor,
        src_nodes: torch.Tensor,
        dst_nodes: torch.Tensor,
        rel_ids: torch.Tensor,
        num_nodes: int,
        is_ppi: bool,
        layer_idx: int,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        if self.training and use_checkpoint:
            neigh_emb = checkpoint(
                self.aggregate_neighbors,
                h_curr,
                h_tail_all,
                h_rel_all,
                src_nodes,
                dst_nodes,
                rel_ids,
                num_nodes,
                is_ppi,
                layer_idx,
                use_reentrant=False,
            )
        else:
            neigh_emb = self.aggregate_neighbors(
                h_curr,
                h_tail_all,
                h_rel_all,
                src_nodes,
                dst_nodes,
                rel_ids,
                num_nodes,
                is_ppi,
                layer_idx,
            )
        return self.fc_out(torch.cat([h_curr, neigh_emb], dim=1))


class VectorizedGATLayer(nn.Module):
    def __init__(
        self,
        dimension: int,
        sample_size: int,
        dkg: torch.Tensor,
        num_nodes: int = 4283,
        num_layers: int = 1,
        is_ppi: bool = False,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        dkg_long = dkg.long().cpu()
        self.sample_size = int(sample_size)
        self.dimension = int(dimension)
        self.num_layers = int(num_layers)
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

        self.layers = nn.ModuleList(
            [_GATMessagePassingBlock(self.dimension) for _ in range(self.num_layers)]
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m.bias is not None:
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
                else:
                    gain = nn.init.calculate_gain("relu")
                    nn.init.xavier_normal_(m.weight, gain=gain)
            elif isinstance(m, nn.Embedding):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

        self.register_buffer("edge_sources", dkg_long[:, 0])
        self.register_buffer("edge_tails", dkg_long[:, 1])
        self.register_buffer("edge_relations", dkg_long[:, 2])

        # Pre-partition edges into low-degree (always kept) and high-degree (vectorized sampling)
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
                l_len = len(lst)
                table[row_idx, :l_len] = torch.tensor(lst, dtype=torch.long)
                mask[row_idx, :l_len] = True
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
        )
        rand = rand.masked_fill(~self.high_valid_mask, -1.0)
        topk_pos = torch.topk(rand, k=self.sample_size, dim=1, largest=True).indices
        sampled_high = torch.gather(self.high_edge_table, 1, topk_pos).reshape(-1)
        if self.low_deg_edges.numel() == 0:
            return sampled_high
        return torch.cat([self.low_deg_edges, sampled_high], dim=0)

    def forward(self) -> torch.Tensor:
        selected = self._sample_edge_indices()
        src_nodes = self.edge_sources[selected]
        dst_nodes = self.edge_tails[selected]
        rel_ids = self.edge_relations[selected]

        h_curr = self.drug_embedding.weight
        h_tail_all = self.tail_embedding.weight
        h_rel_all = self.relation_embedding.weight

        for l_idx, block in enumerate(self.layers):
            h_next = block(
                h_curr=h_curr,
                h_tail_all=h_tail_all,
                h_rel_all=h_rel_all,
                src_nodes=src_nodes,
                dst_nodes=dst_nodes,
                rel_ids=rel_ids,
                num_nodes=self.num_nodes,
                is_ppi=self.is_ppi,
                layer_idx=l_idx,
                use_checkpoint=self.use_checkpoint,
            )
            h_curr = F.relu(h_next) if l_idx < self.num_layers - 1 else h_next
        return h_curr


class ESMLSTMAttentionEncoder(nn.Module):
    def __init__(
        self,
        esm_embeddings: torch.Tensor,
        output_dim: int = 64,
        lstm_hidden_dim: int = 64,
        proj_dim: int = 256,
        chunk_size: int = 512,
        use_checkpoint: bool = True,
        use_seq_fp16: bool = True,
    ):
        super().__init__()
        self.register_buffer("seq_embeddings", esm_embeddings, persistent=False)
        raw_mask = (esm_embeddings.abs().sum(dim=-1) > 0).unsqueeze(-1)
        self.register_buffer("raw_mask", raw_mask, persistent=False)
        token_hidden_dim = esm_embeddings.shape[-1]

        self.proj = nn.Linear(token_hidden_dim, proj_dim)
        self.lstm = nn.LSTM(
            input_size=proj_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attn_fc = nn.Linear(lstm_hidden_dim * 2, 1)
        self.fc_out = nn.Linear(lstm_hidden_dim * 2, output_dim)
        self.chunk_size = int(chunk_size)
        self.use_checkpoint = bool(use_checkpoint)
        self.use_seq_fp16 = bool(use_seq_fp16)

    def _encode_chunk(self, chunk_fp16: torch.Tensor, mask_chunk: torch.Tensor) -> torch.Tensor:
        if self.use_seq_fp16 and chunk_fp16.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                x = self.proj(chunk_fp16)
                lstm_out, _ = self.lstm(x)
            lstm_out = lstm_out.float()
        else:
            chunk = chunk_fp16.float()
            x = self.proj(chunk)
            lstm_out, _ = self.lstm(x)
        scores = self.attn_fc(lstm_out).masked_fill(~mask_chunk, -1e9)
        attn_weights = torch.softmax(scores, dim=1)
        attn_output = torch.sum(lstm_out * attn_weights, dim=1)
        return self.fc_out(attn_output)

    def forward(self) -> torch.Tensor:
        n_proteins = self.seq_embeddings.size(0)
        outputs = []
        for start in range(0, n_proteins, self.chunk_size):
            chunk = self.seq_embeddings[start : start + self.chunk_size]
            mask_chunk = self.raw_mask[start : start + self.chunk_size]
            if self.training and self.use_checkpoint:
                out = checkpoint(self._encode_chunk, chunk, mask_chunk, use_reentrant=False)
            else:
                out = self._encode_chunk(chunk, mask_chunk)
            outputs.append(out)
        return torch.cat(outputs, dim=0)


class GOEncoderLayer(nn.Module):
    def __init__(
        self,
        go_matrices: tuple,
        output_dim: int = 64,
        hidden_dims: tuple = (256, 128),
    ):
        super().__init__()
        input_r1, input_r2, input_r3 = go_matrices
        self.register_buffer("input_r1", input_r1, persistent=False)
        self.register_buffer("input_r2", input_r2, persistent=False)
        self.register_buffer("input_r3", input_r3, persistent=False)

        d_bp = output_dim // 2
        d_mf = output_dim // 4
        d_cc = output_dim - d_bp - d_mf

        self.encoder1 = self._build_branch(input_r1.size(1), hidden_dims, d_bp)
        self.encoder2 = self._build_branch(input_r2.size(1), hidden_dims, d_mf)
        self.encoder3 = self._build_branch(input_r3.size(1), hidden_dims, d_cc)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _build_branch(in_dim: int, hidden_dims: tuple, out_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], out_dim),
        )

    def forward(self) -> torch.Tensor:
        e1 = self.encoder1(self.input_r1)
        e2 = self.encoder2(self.input_r2)
        e3 = self.encoder3(self.input_r3)
        return torch.cat([e1, e2, e3], dim=1)


class AnchorAttentionFusionLayer(nn.Module):
    def __init__(
        self,
        pan_dim: int,
        ppi_dim: int,
        seq_dim: int,
        go_dim: int,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.proj_pan = nn.Linear(pan_dim, ppi_dim)
        self.proj_seq = nn.Linear(seq_dim, ppi_dim)
        self.proj_go = nn.Linear(go_dim, ppi_dim)

        total_dim = pan_dim + ppi_dim + seq_dim + go_dim
        self.classifier = nn.Sequential(
            nn.Linear(total_dim * 2, total_dim),
            nn.BatchNorm1d(total_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(total_dim, total_dim // 2),
            nn.BatchNorm1d(total_dim // 2),
            nn.ReLU(),
            nn.Linear(total_dim // 2, 1),
            nn.BatchNorm1d(1),
            nn.Sigmoid(),
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(
        self,
        e_pan: torch.Tensor,
        e_ppi: torch.Tensor,
        e_seq: torch.Tensor,
        e_go: torch.Tensor,
        pairs: torch.Tensor,
        return_attention: bool = False,
    ):
        att_pan = torch.abs(torch.einsum("ij,ij->i", self.proj_pan(e_pan), e_ppi))
        att_seq = torch.abs(torch.einsum("ij,ij->i", self.proj_seq(e_seq), e_ppi))
        att_go = torch.abs(torch.einsum("ij,ij->i", self.proj_go(e_go), e_ppi))

        att_score = F.softmax(torch.stack([att_pan, att_seq, att_go], dim=1), dim=1)

        fused_nodes = torch.cat(
            [
                e_pan * att_score[:, 0:1],
                e_ppi,
                e_seq * att_score[:, 1:2],
                e_go * att_score[:, 2:3],
            ],
            dim=1,
        )

        pairs_long = pairs.long()
        pair_repr = torch.cat(
            [fused_nodes[pairs_long[:, 0]], fused_nodes[pairs_long[:, 1]]], dim=1
        ).float()
        probs = self.classifier(pair_repr)
        if return_attention:
            return probs, att_score
        return probs


class MNNFELModel(nn.Module):
    def __init__(
        self,
        kg1: torch.Tensor,
        kg2: torch.Tensor,
        go_matrices: tuple,
        esm_embeddings: torch.Tensor,
        cfg: MNNFELConfig,
    ):
        super().__init__()
        self.cfg = cfg
        self.gat_pan = VectorizedGATLayer(
            dimension=cfg.pan_dim,
            sample_size=cfg.sample_number,
            dkg=kg1,
            num_nodes=cfg.num_proteins,
            num_layers=cfg.gat_layers,
            is_ppi=False,
            use_checkpoint=cfg.use_checkpoint,
        )
        self.gat_ppi = VectorizedGATLayer(
            dimension=cfg.ppi_dim,
            sample_size=cfg.sample_number,
            dkg=kg2,
            num_nodes=cfg.num_proteins,
            num_layers=cfg.gat_layers,
            is_ppi=True,
            use_checkpoint=cfg.use_checkpoint,
        )
        self.seq_encoder = ESMLSTMAttentionEncoder(
            esm_embeddings=esm_embeddings,
            output_dim=cfg.seq_dim,
            lstm_hidden_dim=cfg.lstm_hidden_dim,
            proj_dim=cfg.esm_proj_dim,
            chunk_size=cfg.esm_chunk_size,
            use_checkpoint=cfg.use_checkpoint,
            use_seq_fp16=cfg.use_seq_fp16,
        )
        self.go_encoder = GOEncoderLayer(
            go_matrices=go_matrices,
            output_dim=cfg.go_dim,
        )
        self.fusion = AnchorAttentionFusionLayer(
            pan_dim=cfg.pan_dim,
            ppi_dim=cfg.ppi_dim,
            seq_dim=cfg.seq_dim,
            go_dim=cfg.go_dim,
            dropout=cfg.dropout,
        )

    def forward(self, pairs: torch.Tensor, return_attention: bool = False):
        e_pan = self.gat_pan()
        e_ppi = self.gat_ppi()
        e_seq = self.seq_encoder()
        e_go = self.go_encoder()
        return self.fusion(e_pan, e_ppi, e_seq, e_go, pairs, return_attention=return_attention)
