"""Deterministic feature extractors and cache loaders for strict Task 1 baselines.

All features fall into two categories:
1. Intrinsic protein-level sequence descriptors (no PPI label information):
   - AAC (20-D), Conjoint Triad CT (343-D), Auto-Covariance AC (210-D)
   - One-hot residue sequence tensor [4283, 20, 512] (for DPPI)
   - PIPR vec5_CTC sequence tensor [4283, 512, 13] (for PIPR)
   - Unsupervised 3-mer Word2Vec sequence embeddings [4283, 100] (for HNSPPI)
   - Precomputed frozen ESM-2 3B sequence embeddings [4283, 2560] (for ESM-2)
2. Fold-specific Train-only positive PPI graph embeddings (zero Val/Test leakage):
   - Random-walk Word2Vec (DeepWalk/Node2Vec) computed strictly from fold_{k}_train
     positive edges only (for LPPI, MTV-PPI, and HNSPPI).
"""

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec


AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA20_IDX = {aa: idx for idx, aa in enumerate(AA20)}

# Exact 7-group Conjoint Triad alphabet from EResCNN/Code/Feature_extraction/CTriad.py
CT_GROUPS = {
    "g1": "AGV",
    "g2": "ILFP",
    "g3": "YMTS",
    "g4": "HNQW",
    "g5": "RK",
    "g6": "DE",
    "g7": "C",
}
CT_AA_MAP = {aa: g_idx for g_idx, g_key in enumerate(sorted(CT_GROUPS.keys())) for aa in CT_GROUPS[g_key]}

# Standard 7 physicochemical properties for 20 amino acids (Guo et al., NAR 2008):
# [H1 (hydrophobicity), H2 (hydrophilicity), V (side-chain volume), P1 (polarity),
#  P2 (polarizability), SASA, NCI (net charge index)]
_RAW_AA_PHYS = {
    "A": [0.62, -0.5, 27.5, 8.1, 0.046, 1.181, 0.007187],
    "C": [0.29, -1.0, 44.6, 5.5, 0.128, 1.461, -0.03661],
    "D": [-0.90, 3.0, 40.0, 13.0, 0.105, 1.587, -0.02382],
    "E": [-0.74, 3.0, 62.0, 12.3, 0.151, 1.862, 0.006802],
    "F": [1.19, -2.5, 115.5, 5.2, 0.290, 2.228, 0.037552],
    "G": [0.48, 0.0, 0.0, 9.0, 0.000, 0.881, 0.179052],
    "H": [-0.40, -0.5, 79.0, 10.4, 0.230, 2.025, -0.01069],
    "I": [1.38, -1.8, 93.5, 5.2, 0.186, 1.810, 0.021631],
    "K": [-1.50, 3.0, 100.0, 11.3, 0.219, 2.258, 0.017708],
    "L": [1.06, -1.8, 93.5, 4.9, 0.186, 1.931, 0.051672],
    "M": [0.64, -1.3, 94.1, 5.7, 0.221, 2.034, 0.002683],
    "N": [-0.78, 0.2, 58.7, 11.6, 0.134, 1.655, 0.005392],
    "P": [0.12, 0.0, 41.9, 8.0, 0.131, 1.468, 0.239531],
    "Q": [-0.85, 0.2, 80.7, 10.5, 0.180, 1.932, 0.049211],
    "R": [-2.53, 3.0, 105.0, 10.5, 0.291, 2.560, 0.043587],
    "S": [-0.18, 0.3, 29.3, 9.2, 0.062, 1.298, 0.004627],
    "T": [-0.05, -0.4, 51.3, 8.6, 0.108, 1.525, 0.003352],
    "V": [1.08, -1.5, 71.5, 5.9, 0.140, 1.645, 0.057004],
    "W": [0.81, -3.4, 145.5, 5.4, 0.409, 2.663, 0.037977],
    "Y": [0.26, -2.3, 117.3, 6.2, 0.298, 2.368, 0.023599],
}
_PHYS_MAT = np.array([_RAW_AA_PHYS[aa] for aa in AA20], dtype=np.float64)
_PHYS_NORM = (_PHYS_MAT - _PHYS_MAT.mean(axis=0, keepdims=True)) / _PHYS_MAT.std(axis=0, keepdims=True)


def load_aligned_sequences(data_dir: Path) -> List[str]:
    """Load sequences aligned strictly to integer IDs 0..N-1 in ProteinNumber.csv."""
    pn_df = pd.read_csv(data_dir / "ProteinNumber.csv")
    seq_df = pd.read_csv(data_dir / "protein_sequences.csv")

    pn_map = dict(zip(pn_df.iloc[:, 0].astype(str).tolist(), pn_df.iloc[:, 1].astype(int).tolist()))
    seq_map = dict(zip(seq_df.iloc[:, 0].astype(str).tolist(), seq_df.iloc[:, 1].astype(str).tolist()))

    num_proteins = len(pn_df)
    ordered_seqs = [""] * num_proteins
    for pid, idx in pn_map.items():
        if pid not in seq_map:
            raise ValueError(f"ProteinID {pid} missing from protein_sequences.csv")
        ordered_seqs[idx] = seq_map[pid].strip().upper()

    if any(len(s) == 0 for s in ordered_seqs):
        raise ValueError("Empty sequence found after alignment.")
    return ordered_seqs


def _compute_aac(seq: str) -> np.ndarray:
    vec = np.zeros(20, dtype=np.float32)
    valid = 0
    for ch in seq:
        idx = AA20_IDX.get(ch)
        if idx is not None:
            vec[idx] += 1.0
            valid += 1
    if valid > 0:
        vec /= float(valid)
    return vec


def _compute_ctriad(seq: str) -> np.ndarray:
    g_seq = [CT_AA_MAP[ch] for ch in seq if ch in CT_AA_MAP]
    counts = np.zeros(343, dtype=np.float32)
    if len(g_seq) >= 3:
        for i in range(len(g_seq) - 2):
            code = g_seq[i] * 49 + g_seq[i + 1] * 7 + g_seq[i + 2]
            counts[code] += 1.0
        min_v = float(counts.min())
        max_v = float(counts.max())
        if max_v > min_v:
            counts = (counts - min_v) / (max_v - min_v)
    return counts


def _compute_ac(seq: str, max_lag: int = 30) -> np.ndarray:
    idxs = [AA20_IDX[ch] for ch in seq if ch in AA20_IDX]
    out = np.zeros(7 * max_lag, dtype=np.float32)
    n = len(idxs)
    if n <= 1:
        return out
    mat = _PHYS_NORM[idxs]  # [n, 7]
    centered = mat - mat.mean(axis=0, keepdims=True)
    for lag in range(1, max_lag + 1):
        if n <= lag:
            break
        cov = (centered[:-lag] * centered[lag:]).mean(axis=0)
        out[(lag - 1) * 7 : lag * 7] = cov.astype(np.float32)
    return out


def extract_sequence_descriptors(sequences: List[str], cache_dir: Path) -> Dict[str, np.ndarray]:
    """Compute/load cached AAC (20D), CTriad (343D), AC (210D), and combined descriptors."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "seq_descriptors.npz"
    if cache_file.exists():
        data = np.load(cache_file)
        aac_20 = data["aac_20"].astype(np.float32)
        ct_343 = data["ct_343"].astype(np.float32)
        ac_210 = data["ac_210"].astype(np.float32)
    else:
        n = len(sequences)
        aac_20 = np.zeros((n, 20), dtype=np.float32)
        ct_343 = np.zeros((n, 343), dtype=np.float32)
        ac_210 = np.zeros((n, 210), dtype=np.float32)
        for i, seq in enumerate(sequences):
            aac_20[i] = _compute_aac(seq)
            ct_343[i] = _compute_ctriad(seq)
            ac_210[i] = _compute_ac(seq, max_lag=30)
        np.savez(cache_file, aac_20=aac_20, ct_343=ct_343, ac_210=ac_210)

    return {
        "aac_20": aac_20,
        "ct_343": ct_343,
        "ac_210": ac_210,
        "ac_ct_553": np.concatenate([ac_210, ct_343], axis=1),
        "erescnn_573": np.concatenate([ct_343, aac_20, ac_210], axis=1),
    }


def extract_onehot_sequences(
    sequences: List[str], cache_dir: Path, max_len: int = 512
) -> np.ndarray:
    """One-hot [4283, 20, max_len] float32 array for DPPI (cached as uint8)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"onehot_20x{max_len}.npy"
    if cache_file.exists():
        return np.load(cache_file).astype(np.float32)

    n = len(sequences)
    arr = np.zeros((n, 20, max_len), dtype=np.uint8)
    for i, seq in enumerate(sequences):
        for pos, ch in enumerate(seq[:max_len]):
            aa_idx = AA20_IDX.get(ch)
            if aa_idx is not None:
                arr[i, aa_idx, pos] = 1
    np.save(cache_file, arr)
    return arr.astype(np.float32)


def extract_pipr_vec5_ctc(
    sequences: List[str], vec5_path: Path, cache_dir: Path, max_len: int = 512
) -> np.ndarray:
    """PIPR vec5_CTC [4283, max_len, 13] float32 array (cached as float16)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"pipr_vec5_ctc_{max_len}.npy"
    if cache_file.exists():
        return np.load(cache_file).astype(np.float32)

    t2v = {}
    dim = None
    with open(vec5_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            aa = parts[0].strip()
            vals = np.array([float(x) for x in parts[1].split()], dtype=np.float32)
            if dim is None:
                dim = len(vals)
            t2v[aa] = vals[:dim]

    n = len(sequences)
    arr = np.zeros((n, max_len, dim), dtype=np.float16)
    fallback = t2v.get("X", np.zeros(dim, dtype=np.float32))
    for i, seq in enumerate(sequences):
        for pos, ch in enumerate(seq[:max_len]):
            arr[i, pos] = t2v.get(ch, fallback).astype(np.float16)
    np.save(cache_file, arr)
    return arr.astype(np.float32)


def extract_3mer_word2vec(
    sequences: List[str], cache_dir: Path, dim: int = 100, seed: int = 42
) -> np.ndarray:
    """Train/load non-overlapping 3-mer Word2Vec embeddings [4283, dim] for HNSPPI."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"seq_3mer_w2v_{dim}_seed{seed}.npy"
    if cache_file.exists():
        return np.load(cache_file).astype(np.float32)

    corpus = []
    for seq in sequences:
        kmers = [seq[j : j + 3] for j in range(0, len(seq) - 2, 3)]
        if not kmers:
            kmers = [seq]
        corpus.append(kmers)

    w2v = Word2Vec(
        sentences=corpus,
        vector_size=dim,
        window=5,
        min_count=1,
        sg=1,
        workers=4,
        seed=seed,
        epochs=10,
    )
    out = np.zeros((len(sequences), dim), dtype=np.float32)
    for i, kmers in enumerate(corpus):
        vecs = [w2v.wv[k] for k in kmers if k in w2v.wv]
        if vecs:
            out[i] = np.mean(vecs, axis=0)
    np.save(cache_file, out)
    return out


def extract_fold_train_graph_embeddings(
    ppi_df: pd.DataFrame,
    train_idx: np.ndarray,
    num_proteins: int,
    cache_dir: Path,
    fold: int,
    dim: int = 128,
    num_walks: int = 20,
    walk_length: int = 40,
    seed: int = 42,
) -> np.ndarray:
    """Generate/load strictly Train-only positive PPI random-walk Word2Vec embeddings."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"train_graph_emb_fold{fold}_dim{dim}_seed{seed}.npy"
    if cache_file.exists():
        return np.load(cache_file).astype(np.float32)

    pairs = ppi_df.iloc[train_idx, :2].to_numpy(dtype=np.int64)
    labels = ppi_df.iloc[train_idx, 2].to_numpy(dtype=np.int64)
    pos_pairs = pairs[labels == 1]

    adj: List[List[int]] = [[] for _ in range(num_proteins)]
    for u, v in pos_pairs:
        ui, vi = int(u), int(v)
        if ui != vi:
            adj[ui].append(vi)
            adj[vi].append(ui)
    adj_arr = [np.unique(np.array(nbrs, dtype=np.int64)) if nbrs else None for nbrs in adj]

    rng = np.random.default_rng(seed + fold * 100)
    walks: List[List[str]] = []
    active_nodes = [i for i, nbrs in enumerate(adj_arr) if nbrs is not None and len(nbrs) > 0]
    for _ in range(num_walks):
        order = rng.permutation(active_nodes)
        for start in order:
            curr = int(start)
            walk = [str(curr)]
            for _ in range(walk_length - 1):
                nbrs = adj_arr[curr]
                if nbrs is None or len(nbrs) == 0:
                    break
                curr = int(nbrs[int(rng.integers(0, len(nbrs)))])
                walk.append(str(curr))
            walks.append(walk)

    w2v = Word2Vec(
        sentences=walks,
        vector_size=dim,
        window=5,
        min_count=1,
        sg=1,
        workers=4,
        seed=seed + fold,
        epochs=5,
    )
    emb = np.zeros((num_proteins, dim), dtype=np.float32)
    for node in active_nodes:
        key = str(node)
        if key in w2v.wv:
            emb[node] = w2v.wv[key]
    np.save(cache_file, emb)
    return emb


def load_aligned_esm2_3b_embeddings(
    esm2_3b_path: Path,
    protein_number_csv: Path,
) -> torch.Tensor:
    """Load precomputed ESM-2 3B embeddings and align to ProteinNumber.csv integer IDs."""
    if not esm2_3b_path.exists():
        raise FileNotFoundError(f"ESM-2 3B embedding file not found: {esm2_3b_path}")

    pn_df = pd.read_csv(protein_number_csv)
    pn_map = dict(zip(pn_df.iloc[:, 0].astype(str).tolist(), pn_df.iloc[:, 1].astype(int).tolist()))
    num_proteins = len(pn_df)

    payload = torch.load(esm2_3b_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "ProteinID" not in payload or "Embeddings" not in payload:
        raise ValueError(f"Unexpected payload format in {esm2_3b_path}")

    prot_ids = [str(pid) for pid in payload["ProteinID"]]
    emb = payload["Embeddings"].float()
    if len(prot_ids) != num_proteins or emb.size(0) != num_proteins:
        raise ValueError(
            f"Protein count mismatch: esm2_3b={len(prot_ids)}/{emb.size(0)} vs ProteinNumber={num_proteins}"
        )

    if all(pn_map[pid] == idx for idx, pid in enumerate(prot_ids)):
        return emb

    aligned = torch.zeros_like(emb)
    for src_idx, pid in enumerate(prot_ids):
        aligned[pn_map[pid]] = emb[src_idx]
    return aligned
