"""Generate the offline frozen ESM-2 residue tensor for MNN-FEL.

Reads aligned proteins from CodeAndDataSets/dataset/ProteinNumber.csv and
sequences from CodeAndDataSets/dataset/protein_sequences.csv, runs
facebook/esm2_t30_150M_UR50D in evaluation mode (FP16 on CUDA when available),
tokenizes at max_length=512 (including boundary special tokens), slices
[:, 1:-1, :] to 510 positions per protein, masks padded positions, and saves a
[4283, 510, 640] float16 tensor to:
    CodeAndDataSets/dataset/esm_token_embeddings512-640.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import EsmModel, EsmTokenizer


ESM_MODEL_ID = "facebook/esm2_t30_150M_UR50D"


def load_ordered_sequences(dataset_dir: Path) -> list[str]:
    num_df = pd.read_csv(dataset_dir / "ProteinNumber.csv")
    seq_df = pd.read_csv(dataset_dir / "protein_sequences.csv")
    seq_by_id = dict(zip(seq_df["ProteinID"], seq_df["Sequence"]))
    ordered = num_df.sort_values(num_df.columns[1])
    id_col = ordered.columns[0]
    return [str(seq_by_id[pid]) for pid in ordered[id_col].tolist()]


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    default_dataset = repo_root / "CodeAndDataSets" / "dataset"

    parser = argparse.ArgumentParser(description="Extract offline ESM-2 (150M) token embeddings.")
    parser.add_argument("--dataset-dir", type=Path, default=default_dataset)
    parser.add_argument("--out-path", type=Path, default=None)
    parser.add_argument("--model-id", type=str, default=ESM_MODEL_ID)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    out_path = args.out_path or (args.dataset_dir / "esm_token_embeddings512-640.pt")
    seqs = load_ordered_sequences(args.dataset_dir)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.float16 if use_cuda else torch.float32

    tokenizer = EsmTokenizer.from_pretrained(args.model_id, local_files_only=args.local_files_only)
    model = EsmModel.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        local_files_only=args.local_files_only,
    ).to(device)
    model.eval()

    chunks: list[torch.Tensor] = []
    for start in tqdm(range(0, len(seqs), args.batch_size), desc="Extracting ESM-2"):
        batch_seqs = seqs[start : start + args.batch_size]
        inputs = tokenizer(
            batch_seqs,
            padding="max_length",
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            token_emb = outputs.last_hidden_state[:, 1:-1, :]
            mask = inputs["attention_mask"][:, 1:-1].unsqueeze(-1)
            token_emb = (token_emb * mask).half().cpu()
        chunks.append(token_emb)

    tensor = torch.cat(chunks, dim=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor, out_path)
    print(f"Saved {tuple(tensor.shape)} ({tensor.dtype}) to {out_path}")


if __name__ == "__main__":
    main()
