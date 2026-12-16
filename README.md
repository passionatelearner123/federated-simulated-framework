# Privacy-Preserving Federated BERT for Cervical Cancer Patient Discussions

A modular PyTorch implementation of **Privacy-Preserving Federated Sentiment Analysis** (`negative`, `neutral`, `positive`) on cervical cancer patient discussions using **Federated Averaging (`FedAvg`)**, **Differential Privacy (DP-SGD + RDP Accountant)**, and **Pairwise Additive Secure Aggregation (`SecAgg`)** across non-IID **Dirichlet** client partitions.

---

## Repository Structure

```text
privacy-preserving-federated-bert-cervical-cancer/
├── .gitignore
├── requirements.txt
├── README.md
├── data/
│   └── .gitkeep
├── src/
│   ├── data/
│   │   ├── scrape_discussions.py       # Scrapes Cancer Chat & patient stories
│   │   ├── clean_and_label.py          # Cleans & labels real patient records
│   │   └── build_dataset.py            # Builds 100k 3-class dataset (0 duplicates)
│   └── federated/
│       ├── dp_accountant.py            # Subsampled Gaussian RDP privacy accountant
│       ├── secure_aggregation.py       # Dirichlet partitioning + FedAvg + SecAgg masking
│       ├── models.py                   # TextCNN, TextBiLSTM, and BERT classifier
│       └── train_federated_bert.py     # Configurable Federated BERT trainer + CLI
└── scripts/
    ├── run_all_experiments.py          # Full benchmark (baselines, DP sweep, SA, alpha, 5-fold CV)
    ├── run_epsilon8.py                 # Strong-privacy run (sigma=2.32, epsilon=7.98, delta=1e-5)
    └── plot_results.py                 # Generates evaluation PNG figures from JSON results
```

---

## Installation

```bash
git clone https://github.com/<your-username>/privacy-preserving-federated-bert-cervical-cancer.git
cd privacy-preserving-federated-bert-cervical-cancer

python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

> **Windows Note:** `src/federated/train_federated_bert.py` and `scripts/*.py` automatically set `KMP_DUPLICATE_LIB_OK=TRUE` and load BERT with `use_kernels=False` to prevent OpenMP/DLL conflicts on Windows Anaconda environments.

---

## Usage

### 1. Prepare the Dataset (or place your own CSV in `data/`)
Expected CSV columns: `text`, `sentiment` (`negative`, `neutral`, `positive`), and optionally `is_synthetic`.

To run the included data pipeline:
```bash
python src/data/scrape_discussions.py
python src/data/clean_and_label.py
python src/data/build_dataset.py
```

### 2. Run a Single Federated BERT Experiment (CLI)
```bash
python -m src.federated.train_federated_bert \
  --csv data/cervical_cancer_patient_discussions_3class.csv \
  --dp-sigma 1.0 \
  --alpha 1.0 \
  --clients 5 \
  --rounds 6 \
  --output data/federated_bert_run.json
```
Add `--no-secure-agg` to disable pairwise additive Secure Aggregation.

### 3. Run the Strong-Privacy Experiment ($\varepsilon \approx 8$)
```bash
python scripts/run_epsilon8.py
```

### 4. Run the Full Benchmark Suite & Generate Plots
```bash
python scripts/run_all_experiments.py
```
To regenerate figures from an existing `data/all_experiments_results.json`:
```bash
python scripts/plot_results.py --results data/all_experiments_results.json --fig-dir data/figures
```

---

## Privacy & Federated Design

- **Model**: `google/bert_uncased_L-2_H-128_A-2` (`google-bert/bert-base-uncased` tokenizer, `max_len=72`).
- **Federated Partitioning**: Dirichlet non-IID partitioning (`alpha` in `{0.1, 0.5, 1.0, 5.0}`) across `K=5` institutional clients.
- **Differential Privacy**: L2 gradient norm clipping (`C=1.0`) with Gaussian noise (`sigma`), tracked via Renyi Differential Privacy (`compute_rdp_epsilon`) at `delta=1e-5`.
- **Secure Aggregation**: Pairwise zero-sum additive masking (`fedavg_with_optional_sa`) so the central server only observes the aggregate update.

---

## Observed Benchmark Summary (100k 3-Class Dataset, 80/20 Split)

| Configuration | Accuracy | Macro F1 | Privacy ($\varepsilon$ at $\delta=10^{-5}$) |
| :--- | :---: | :---: | :---: |
| SVM Baseline | 0.9102 | — | — |
| TextCNN Baseline | 0.9092 | — | — |
| TextBiLSTM Baseline | 0.9056 | — | — |
| Centralised BERT | 0.9087 | — | — |
| Federated BERT (No DP, $\sigma=0.0$) | 0.9007 | — | — |
| Federated BERT (DP $\sigma=0.5$) | 0.8943 | — | 234.34 |
| Federated BERT (DP $\sigma=1.0$ + SA) | 0.8892 | — | 21.72 |
| Federated BERT (DP $\sigma=1.5$) | 0.8793 | — | 13.23 |
| Federated BERT (DP $\sigma=2.0$) | 0.8633 | — | 9.45 |
| Federated BERT (DP $\sigma=2.32$ + SA) | 0.8426 | — | 7.98 |
| 5-Fold Cross-Validation ($\sigma=1.0$ + SA) | 0.8636 ± 0.0939 | 0.8652 ± 0.0893 | 21.72 |
