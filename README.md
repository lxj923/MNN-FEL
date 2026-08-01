# MNN-FEL

MNN-FEL (Multiple Neural Networks Fused End-to-end Learning) is a multimodal framework for protein-protein interaction (PPI) prediction. It combines:

- a Protein Association Network (PAN) GAT;
- a fold-specific PPI GAT;
- frozen ESM-2 residue representations followed by an attention-based BiLSTM;
- Gene Ontology (GO) annotation encoders; and
- scalar attention weighting, feature concatenation, and an MLP classifier.

ESM-2 is used only as an offline frozen feature extractor. All trainable downstream components are optimized by the final PPI prediction loss.

## Repository layout

```text
MNN-FEL/
├── CodeAndDataSets/
│   ├── code/
│   │   ├── A_main.py          # Task 1 training entry point
│   │   ├── Tool.py            # arguments and preprocessing helpers
│   │   ├── GAT.py             # PAN/PPI graph encoder
│   │   ├── LSTM.py            # sequence encoder
│   │   ├── Encoder.py         # BP/MF/CC GO encoders
│   │   ├── Fusion.py          # scalar weighting, concatenation, and MLP
│   │   └── HEENN_train.py     # five-fold training and evaluation
│   └── dataset/
│       ├── KnowledgeGraph.csv
│       ├── ProteinNumber.csv
│       ├── Protein_Go.csv
│       ├── event_encode.csv
│       ├── protein_sequences.csv
│       └── esm_token_embeddings512-640.pt  # generated locally; not hosted
├── MNN-FEL/                   # main LaTeX manuscript
└── MNN-FEL 补充文件/          # supplementary LaTeX manuscript
```

## Software and hardware

The reported experiments were run on Windows 11 with an Intel Core i5-13490F CPU (2.5 GHz, 10 cores), 32 GB RAM, and an NVIDIA RTX 4070S GPU.

The exact patch versions used in the original run were not archived. A compatible environment requires:

- Python 3;
- CUDA-enabled PyTorch;
- pandas;
- NumPy;
- scikit-learn;
- Matplotlib; and
- `fair-esm` for offline ESM-2 generation only.

Example installation:

```bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install torch pandas numpy scikit-learn matplotlib fair-esm
```

Install a CUDA-enabled PyTorch build compatible with your NVIDIA driver. The released code calls `.to('cuda')` directly and therefore requires an NVIDIA GPU unless the device handling is adapted.

## Data files

| File | Shape / records | Fields | Description |
|---|---:|---|---|
| `ProteinNumber.csv` | 4,283 | `0`, `1` | STRING protein identifier to integer index (`0`–`4282`). |
| `KnowledgeGraph.csv` | 56,759 | `0`, `1`, `2` | Protein identifier, associated entity, and PAN relation type. |
| `Protein_Go.csv` | 425,400 | `STRING_ID`, `GO_ID`, `GO_Name`, `GO_Category` | GO annotations; category is `BP`, `MF`, or `CC`. |
| `protein_sequences.csv` | 4,283 | `ProteinID`, `Sequence` | Amino acid sequence for each protein. |
| `event_encode.csv` | 104,068 | `0`, `1`, `2` | Indexed protein pair and binary interaction label. |

`event_encode.csv` contains 52,034 positive and 52,034 negative directed records.

PAN relation types in `KnowledgeGraph.csv` are:

- `ProteinDisease`: 25,573 records;
- `ProteinDrug`: 19,057 records;
- `ProteinMi`: 7,303 records; and
- `ProteinLnc`: 4,826 records.

## Generate the ESM-2 tensor

`esm_token_embeddings512-640.pt` is derived from `protein_sequences.csv` and is not stored on GitHub because it is too large. Generate it locally before training.

The preprocessing used by the paper is:

1. Load `esm2_t30_150M_UR50D` and keep it frozen in evaluation mode.
2. Order proteins using the integer indices in `ProteinNumber.csv`.
3. Truncate each amino acid sequence to the first 512 residues.
4. Extract final-layer (layer 30) residue representations.
5. Exclude ESM beginning/end tokens and zero-pad short proteins to 512 residues.
6. Stack the outputs into a tensor of shape `[4283, 512, 640]`.
7. Save it as `CodeAndDataSets/dataset/esm_token_embeddings512-640.pt`.

Example generation code:

```python
from pathlib import Path

import esm
import pandas as pd
import torch

dataset_dir = Path("CodeAndDataSets/dataset")
mapping = pd.read_csv(dataset_dir / "ProteinNumber.csv")
sequences = pd.read_csv(dataset_dir / "protein_sequences.csv")

sequence_by_id = dict(zip(sequences["ProteinID"], sequences["Sequence"]))
ordered = mapping.sort_values("1")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
model = model.eval().to(device)
batch_converter = alphabet.get_batch_converter()

all_features = torch.zeros((len(ordered), 512, 640), dtype=torch.float32)

with torch.no_grad():
    for row, (protein_id, protein_index) in enumerate(
        ordered[["0", "1"]].itertuples(index=False, name=None)
    ):
        sequence = sequence_by_id[protein_id][:512]
        _, _, tokens = batch_converter([(protein_id, sequence)])
        result = model(tokens.to(device), repr_layers=[30], return_contacts=False)

        # Remove the beginning-of-sequence token. The saved rows contain
        # residue representations only; unused positions remain zero padded.
        residue_features = result["representations"][30][0, 1 : len(sequence) + 1]
        all_features[int(protein_index), : len(sequence)] = residue_features.cpu()

torch.save(
    all_features,
    dataset_dir / "esm_token_embeddings512-640.pt",
)
```

The generated tensor is loaded by `A_main.py` and remains fixed during downstream training.

## Negative sampling

The released `event_encode.csv` already contains the fixed negative set used by the training entry point. Negative samples are not regenerated when `A_main.py` is executed.

The one-time generation procedure in `Tool.NegativeGenerate` is:

1. uniformly sample an ordered pair of integer protein indices from `0` to `4282`;
2. reject self-pairs;
3. reject pairs present in the positive directed record list;
4. reject duplicate accepted negative directed pairs; and
5. continue until the negative count equals the positive count.

## Five-fold Task 1 protocol

`HEENN_train.train_KFold` performs:

1. `StratifiedKFold(n_splits=5, shuffle=True)` over labeled directed PPI records;
2. an 80% training / 20% test split in each fold;
3. reverse-order augmentation of training records only;
4. construction of the fold-specific PPI graph `KG2` from the augmented training records; and
5. PPI-GAT neighbor sampling and message passing using that fold-specific `KG2`.

PAN, GO, and frozen ESM-2 features are shared auxiliary modalities and do not directly contain held-out PPI labels.

The current training loop evaluates the test fold after every epoch and reports the metrics from the epoch with the highest test accuracy. This behavior reproduces the released implementation. For a stricter new evaluation, introduce a validation subset for model selection and reserve the test fold for a single final evaluation.

`StratifiedKFold` currently uses `shuffle=True` without a fixed `random_state`. Set Python, NumPy, and PyTorch seeds and provide a fixed `random_state` if exact fold identities are required for a new run.

## Hyperparameters

| Hyperparameter | Value |
|---|---:|
| Optimizer | Adam |
| Loss | Binary cross-entropy |
| Learning rate | `5e-4` |
| Weight decay | `1e-4` |
| Epochs | `40` |
| Batch size | `8192` |
| Cross-validation folds | `5` |
| Protein count | `4283` |
| GAT layers | `1` |
| Sampled neighbors | `90` |
| Fusion dropout | `0.3` |
| PAN dimension | `32` |
| PPI dimension | `512` |
| ESM-2 checkpoint | `esm2_t30_150M_UR50D` |
| ESM-2 layer | `30` |
| Maximum residues | `512` |
| ESM-2 residue dimension | `640` |
| BiLSTM layers | `1` |
| BiLSTM hidden size | `32` per direction |
| BiLSTM direction | Bidirectional |
| Sequence output dimension | `64` |
| GO BP / MF / CC dimensions | `32 / 16 / 16` |
| GO output dimension | `64` |
| Per-protein fused dimension | `672` |
| Protein-pair dimension | `1344` |
| Fusion MLP | `1344 → 672 → 336 → 1` |

The GO branch contains encoders only. It has no decoder or separate reconstruction loss; its parameters are optimized by the final PPI prediction loss.

## Run Task 1

After generating `esm_token_embeddings512-640.pt`, run the training entry point from the code directory so that the existing relative dataset paths resolve correctly:

```bash
cd CodeAndDataSets/code
python A_main.py
```

The script prints fold-wise metrics and writes the same information to `CodeAndDataSets/MEL.log`.

## Current release scope

The checked-in entry point runs the Task 1 five-fold experiment. Separate executable entry points for Task 2 (Known-New), Task 3 (New-New), complete ablation studies, and parameter-sensitivity sweeps are not included in this code snapshot.

## Citation

If you use this repository, please cite:

```text
MNN-FEL: Multiple Neural Networks Fused End-to-end Learning for
Protein-Protein Interaction Prediction.
```

Please refer to the manuscript and supplementary file in this repository for the full model description and evaluation protocol.
