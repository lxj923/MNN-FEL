# MNN-FEL

**MNN-FEL** (*Multiple Neural Networks Fused End-to-End Learning from Multimodal Knowledge Graphs for Accurate Protein–Protein Interaction Prediction*) is a multimodal framework for PPI prediction that integrates:

- a **Protein Association Network (PAN) GAT** over protein–drug, protein–disease, protein–miRNA, and protein–lncRNA triplets;
- a fold-specific **PPI GAT** built exclusively from training interactions;
- **frozen offline ESM-2 (150M)** residue representations (`esm2_t30_150M_UR50D`, shape `4283 × 510 × 640`) processed by a trainable attention-based **BiLSTM**;
- three category-specific **Gene Ontology (GO)** annotation encoder branches (`BP`, `MF`, `CC`, optimized solely through the final PPI loss); and
- a **PPI-anchored scalar attention fusion layer** and **MLP classifier** trained jointly end-to-end.

---

## Repository Layout

```text
MNN-FEL/
├── CodeAndDataSets/
│   ├── code/                        # Legacy directed pair-record Task 1 implementation (Table 1)
│   │   ├── A_main.py
│   │   ├── Tool.py
│   │   ├── GAT.py
│   │   ├── LSTM.py
│   │   ├── Encoder.py
│   │   ├── Fusion.py
│   │   └── HEENN_train.py
│   └── dataset/                     # Aligned 4,283-protein dataset CSVs
│       ├── ProteinNumber.csv
│       ├── KnowledgeGraph.csv
│       ├── Protein_Go.csv
│       ├── protein_sequences.csv
│       ├── event_encode.csv
│       └── esm_token_embeddings512-640.pt   # Generated locally (2.60 GB; not hosted on GitHub)
├── scripts/
│   └── generate_esm2_embeddings.py  # Offline frozen ESM-2 (150M) tensor generator
├── strict_task1/                    # Strict unordered-pair-grouped Task 1 main experiment (Table 2)
│   ├── generate_strict_splits.py    # Seed-42 unordered-pair 70/10/20 5-fold generator
│   ├── strict_eval_utils.py
│   ├── strict_model.py
│   ├── baseline_features.py
│   ├── baseline_models.py
│   ├── run_strict_comparison.py     # Strict comparison benchmark & one-sided Wilcoxon summary
│   ├── run_esm2_150m_and_update_tables.py  # Matched ESM-2 (150M) backbone comparison & paired tests
│   └── splits/                      # Pre-generated strict_5fold_seed42.npz & summary JSON
├── strict_coldstart/                # Protein-level cold-start Tasks 2 & 3 and substitution controls (Tables 4–5)
│   ├── protocol.py                  # Cold-start MNN-FEL wrapper, ESM-2 cosine retrieval, and derangements
│   ├── generate_coldstart_splits.py # Seed-20261215 5-fold protein split & 1:1 fixed negative verifier
│   ├── run_coldstart_mnnfel.py      # 5-fold MNN-FEL training, validation alpha sweep, and inference controls
│   ├── analyze_coldstart_results.py # Metric aggregation, exact Wilcoxon contrasts, and sensitivity plots
│   ├── frozen.json                  # Frozen protocol configuration and split SHA-256 contract
│   └── splits/                      # Pre-generated 0.npz–4.npz (fixed 1:1 negatives) & counts.csv
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Environment Setup

The reported experiments were executed on Windows 11 with an Intel Core i5-13490F CPU (2.5 GHz, 10 cores), 32 GB RAM, and an NVIDIA RTX 4070 SUPER GPU (12 GB VRAM). Install a CUDA-enabled PyTorch build matching your GPU driver together with the remaining dependencies:

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

---

## Aligned Dataset

| File | Records | Fields | Description |
|---|---:|---|---|
| `ProteinNumber.csv` | 4,283 | `0`, `1` | STRING protein ID to integer index (`0`–`4282`) |
| `KnowledgeGraph.csv` | 56,759 | `0`, `1`, `2` | PAN triplets (`ProteinDisease`, `ProteinDrug`, `ProteinMi`, `ProteinLnc`) |
| `Protein_Go.csv` | 425,400 | `STRING_ID`, `GO_ID`, `GO_Name`, `GO_Category` | UniProt GO annotations (`BP`, `MF`, `CC`) |
| `protein_sequences.csv` | 4,283 | `ProteinID`, `Sequence` | Amino acid sequence per protein |
| `event_encode.csv` | 104,068 | `0`, `1`, `2` | 52,034 positive + 52,034 negative directed Task 1 records |

---

## Step 1: Generate Offline ESM-2 Representations

`esm_token_embeddings512-640.pt` (~2.60 GB) exceeds GitHub's file-size limit and must be generated locally before running training:

```bash
python scripts/generate_esm2_embeddings.py
```

Implementation details:
- Backbone: frozen `facebook/esm2_t30_150M_UR50D` (`eval()`, FP16 on CUDA).
- Tokenization: `max_length=512` (including boundary special tokens), followed by `[:, 1:-1, :]` slicing to at most **510 cached positions** per protein (`4283 × 510 × 640`), keeping the `<eos>` token inside the nonzero mask before zero-padding for proteins shorter than 510 residues.
- Output path: `CodeAndDataSets/dataset/esm_token_embeddings512-640.pt`.

---

## Step 2: Run Experiments

### 1. Strict Unordered-Pair Task 1 Main Experiment (`strict_task1/`)

Unordered-pair-grouped 5-fold protocol (`seed=42`, 70% train / 10% validation / 20% sealed test per fold, zero cross-split reverse-pair overlap, train-only PPI graph construction, validation-ACC checkpoint selection, and exact **one-sided** Wilcoxon signed-rank tests alongside two-tailed paired *t*-tests):

```bash
# (Optional) Regenerate strict splits in strict_task1/splits/
python strict_task1/generate_strict_splits.py

# Run strict Task 1 comparison benchmark
python strict_task1/run_strict_comparison.py

# Evaluate matched ESM-2 (150M) sequence backbone and generate fair10 comparison summaries
python strict_task1/run_esm2_150m_and_update_tables.py
```

### 2. Cold-Start Tasks 2 & 3 and Embedding Substitution Controls (`strict_coldstart/`)

Protein-level 5-fold cold-start protocol (`seed=20261215`, ~20% outer test proteins and 15% of remaining proteins reserved for cold-start validation per fold, `Known` training proteins restricted to positive training edges, disjoint canonical unordered pairs with fixed 1:1 without-replacement negative sampling stored in `strict_coldstart/splits/0.npz`–`4.npz`, checkpoint selection by macro validation AUPR across Task 2 `Known–Val` and Task 3 `Val–Val` at $\alpha=1.0$, symmetric bidirectional score averaging, and paired inference controls `Matched`, `Unit`, `Zero`, `Mean`, `Permuted` $\times 20$, and `PermutedUnit` $\times 20$ for Tables 4–5, Supplementary Table 8, and Supplementary Figs. 5–6):

```bash
# (Optional) Verify or regenerate cold-start 5-fold splits and fixed 1:1 negative pairs
python strict_coldstart/generate_coldstart_splits.py

# Train 5-fold cold-start MNN-FEL, run validation alpha sweep, and evaluate test & substitution controls
python strict_coldstart/run_coldstart_mnnfel.py all

# Aggregate Tables 4–5 / Supplementary Table 8 metrics, exact Wilcoxon contrasts, and sensitivity plots
python strict_coldstart/analyze_coldstart_results.py
```

### 3. Legacy Directed-Record Task 1 Reference (`CodeAndDataSets/`)

Reproduces the historical 80%/20% directed pair-record entry point referenced in Table 1:

```bash
cd CodeAndDataSets/code
python A_main.py
```

---

## Citation

If you use this code or dataset, please cite:

```text
J. Yang, X. Lan, G. Wang, Q. Zhang, J. Chen, D. Wu, MNN-FEL: Multiple Neural Networks Fused
End-to-End Learning from Multimodal Knowledge Graphs for Accurate Protein-Protein Interaction Prediction.
```
