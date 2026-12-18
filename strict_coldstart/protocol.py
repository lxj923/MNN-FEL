"""Cold-start (Tasks 2 & 3) model wrapper, ESM-2 similarity retrieval, and evaluation helpers.

Reuses the exact encoders and metric functions from `strict_task1/` without accessing any
Task 1 split or result files.
"""

from pathlib import Path
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
DATA = (
    (HERE.parent / "data")
    if (HERE.parent / "data").exists()
    else (HERE.parent / "CodeAndDataSets" / "dataset")
)
STRICT = HERE.parent / "strict_task1"
if str(STRICT) not in sys.path:
    sys.path.insert(0, str(STRICT))

from strict_model import (  # noqa: E402
    AnchorAttentionFusionLayer,
    ESMLSTMAttentionEncoder,
    GOEncoderLayer,
    MNNFELConfig,
    VectorizedGATLayer,
)
from strict_eval_utils import (  # noqa: E402
    _encode_kg_dataframe,
    compute_binary_metrics,
    set_seed,
)

# Frozen protocol hyperparameters (Main Manuscript Section 5.1 & 5.3; Supp. Section 5.2)
SEED = 20261215
PERM_BASE_SEED = 42
N_FOLDS = 5
EPOCHS = 40
BATCH = 8192
LR = 5e-4
WD = 1e-4
ALPHAS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
TASKS = ["T2", "T3"]

# Cold-start ESM-2 cosine retrieval & training-norm scale matching hyperparameters (Eq. 19)
K = 20
MIN_SIMILARITY = 0.05
TEMPERATURE = 0.1
POWER = 1.5
MEAN_SHARE = 0.1
REPEATS = 20


def sha(path: Path) -> str:
    with Path(path).open("rb") as stream:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(stream, "sha256").hexdigest()
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def save_json(path: Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def tables(data_dir: Path = DATA):
    """Load 4,283 protein IDs and deduplicated canonical unordered PPI pairs (p_i < p_j)."""
    proteins = pd.read_csv(data_dir / "ProteinNumber.csv")
    ids = dict(zip(proteins.iloc[:, 0], proteins.iloc[:, 1]))
    assert sorted(ids.values()) == list(range(len(proteins)))

    raw = pd.read_csv(data_dir / "event_encode.csv").iloc[:, :3].to_numpy(np.int64)
    assert raw[:, :2].min() >= 0 and raw[:, :2].max() < len(ids)
    assert set(raw[:, 2]) == {0, 1} and np.all(raw[:, 0] != raw[:, 1])
    raw[:, :2] = np.sort(raw[:, :2], axis=1)
    edges = np.unique(raw, axis=0)
    assert len(edges) == len(np.unique(edges[:, :2], axis=0)), "Conflicting labels on unordered pair"
    return ids, edges


def inputs(ids: dict, data_dir: Path = DATA):
    """Load auxiliary modalities (PAN knowledge graph, GO matrices, and frozen ESM-2 tensor)."""
    esm_path = data_dir / "esm_token_embeddings512-640.pt"
    if not esm_path.is_file():
        raise FileNotFoundError(
            f"Missing offline ESM-2 tensor: {esm_path}\n"
            "Generate it first with: python scripts/generate_esm2_embeddings.py"
        )

    kg = torch.from_numpy(_encode_kg_dataframe(pd.read_csv(data_dir / "KnowledgeGraph.csv"), ids))
    go = pd.read_csv(data_dir / "Protein_Go.csv")
    matrices = []
    for cat in ("BP", "MF", "CC"):
        arr = _encode_kg_dataframe(go.loc[go["GO_Category"] == cat], ids)
        m = torch.zeros((len(ids), int(arr[:, 1].max()) + 1))
        m[arr[:, 0], arr[:, 1]] = 1
        matrices.append(m)

    esm = torch.load(esm_path, map_location="cpu", weights_only=True, mmap=True)
    assert esm.ndim == 3 and esm.size(0) == len(ids) and esm.dtype in (torch.float16, torch.float32)
    return kg, tuple(matrices), esm


def local_pairs(arr: np.ndarray, known: np.ndarray, n: int) -> np.ndarray:
    """Map global protein IDs of Known-Known training pairs to compact [0, len(known)-1] indices."""
    lut = np.full(n, -1, dtype=np.int64)
    lut[known] = np.arange(len(known))
    x = lut[arr[:, :2]]
    assert x.min() >= 0
    return np.column_stack((x, arr[:, 2]))


def bidirectional(rows: np.ndarray) -> np.ndarray:
    """Reverse-order augmentation (applied exclusively to training pairs)."""
    return np.vstack((rows, rows[:, [1, 0, 2]]))


class ColdModel(nn.Module):
    """MNN-FEL cold-start module: compact Known-only PPI graph; global PAN/GO/ESM-2 encoders."""

    def __init__(self, data, parts, device: torch.device, chunk: int, gpu_cache: int):
        super().__init__()
        kg, go, esm = data
        known = parts["known"]
        self.cfg = c = MNNFELConfig(
            num_proteins=len(esm),
            esm_chunk_size=chunk,
            use_seq_fp16=(device.type == "cuda"),
        )
        self.register_buffer("known", torch.tensor(known, dtype=torch.long), persistent=False)
        kg2 = bidirectional(local_pairs(parts["train"], known, len(esm)))
        self.pan = VectorizedGATLayer(
            c.pan_dim, c.sample_number, kg, len(esm), c.gat_layers, False, c.use_checkpoint
        )
        self.ppi = VectorizedGATLayer(
            c.ppi_dim,
            c.sample_number,
            torch.from_numpy(kg2),
            len(known),
            c.gat_layers,
            True,
            c.use_checkpoint,
        )
        # Shape template; sequence chunks are streamed explicitly to bound GPU memory.
        self.seq = ESMLSTMAttentionEncoder(
            esm[:1],
            c.seq_dim,
            c.lstm_hidden_dim,
            c.esm_proj_dim,
            chunk,
            c.use_checkpoint,
            c.use_seq_fp16,
        )
        self.go = GOEncoderLayer(go, c.go_dim)
        self.fusion = AnchorAttentionFusionLayer(
            c.pan_dim, c.ppi_dim, c.seq_dim, c.go_dim, c.dropout
        )
        self.to(device)
        self.chunks = self.make_chunks(esm, known, gpu_cache)

    def make_chunks(self, esm: torch.Tensor, ids: np.ndarray, gpu_cache: int):
        result = []
        for start in range(0, len(ids), self.cfg.esm_chunk_size):
            index = torch.as_tensor(ids[start : start + self.cfg.esm_chunk_size], dtype=torch.long)
            dest = self.known.device if start < gpu_cache else torch.device("cpu")
            x = esm.index_select(0, index).to(dest)
            mask = x.ne(0).any(-1, keepdim=True)
            assert mask.any(dim=1).all()
            result.append((x, mask))
        return result

    def _stream(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        device = self.known.device
        return self.seq._encode_chunk(
            x.to(device, non_blocking=True), mask.to(device, non_blocking=True)
        )

    def sequences(self, chunks) -> torch.Tensor:
        return torch.cat(
            [
                checkpoint(self._stream, x, mask, use_reentrant=False)
                if self.training
                else self._stream(x, mask)
                for x, mask in chunks
            ]
        )

    def known_features(self):
        return (
            self.pan()[self.known],
            self.ppi(),
            self.sequences(self.chunks),
            self.go()[self.known],
        )

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        return self.fusion(*self.known_features(), pairs).view(-1)


def both_scores(fusion: nn.Module, features, pairs: torch.Tensor) -> torch.Tensor:
    """Symmetric prediction per unordered pair by averaging (p_i, p_j) and (p_j, p_i)."""
    m = len(pairs)
    scores = fusion(*features, torch.cat([pairs, pairs.flip(1)])).view(-1)
    return (scores[:m] + scores[m:]) * 0.5


def esm_vectors(esm: torch.Tensor) -> torch.Tensor:
    """L2-normalized masked mean-pooled frozen ESM-2 (150M) protein representations [4283, 640]."""
    pooled = []
    for chunk in esm.split(64):
        mask = chunk.ne(0).any(-1)
        assert mask.any(dim=1).all()
        pooled.append(chunk.float().sum(1) / mask.sum(1, keepdim=True))
    features = F.normalize(torch.cat(pooled, dim=0), dim=1)
    assert torch.isfinite(features).all()
    return features


def replacements(esm_means: torch.Tensor, known: np.ndarray, new: np.ndarray, ppi: torch.Tensor):
    """Retrieve Top-K training proteins by pooled ESM-2 cosine similarity (no test labels used)."""
    assert len(known) == len(ppi) and not np.intersect1d(new, known).size
    similarity = (esm_means[new] @ esm_means[known].T + 1.0) * 0.5
    values, indices = similarity.topk(min(K, len(known)), dim=1, largest=True, sorted=True)

    eligible = values >= MIN_SIMILARITY
    eligible[:, 0] = True
    logits = (values / TEMPERATURE).masked_fill(~eligible, -torch.inf)
    w = F.normalize(torch.softmax(logits, 1).pow(POWER), p=1, dim=1)
    assert torch.allclose(w.sum(1), torch.ones(len(new)), atol=1e-6)

    center = F.normalize(ppi.mean(0), dim=0)
    estimate = F.normalize(
        (ppi[indices.to(ppi.device)] * w.to(ppi.device)[:, :, None]).sum(1), dim=1
    )
    full = F.normalize((1.0 - MEAN_SHARE) * estimate + MEAN_SHARE * center, dim=1)
    return (
        dict(Zero=torch.zeros_like(full), Mean=center.expand_as(full), Full=full),
        indices,
        w,
    )


def derangements(n: int, fold: int, repeats: int = REPEATS) -> np.ndarray:
    """Generate fixed-point-free random permutations across unseen protein IDs."""
    assert n > 1
    rng = np.random.default_rng(PERM_BASE_SEED + 10000 + fold)
    result = []
    for _ in range(repeats):
        while True:
            perm = rng.permutation(n)
            if np.all(perm != np.arange(n)):
                result.append(perm)
                break
    return np.stack(result)
