"""Run the strong-privacy Federated BERT configuration targeting epsilon ~ 8 (sigma=2.32, delta=1e-5)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from src.federated.train_federated_bert import (
    DEFAULT_TOKENIZER_NAME,
    LABEL2ID,
    run_federated_bert_experiment,
    set_seed,
)

DATA_DIR = REPO_ROOT / "data"
CSV_PATH = DATA_DIR / "cervical_cancer_patient_discussions_3class.csv"
OUT_JSON = DATA_DIR / "epsilon8_results.json"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

    torch.set_num_threads(8)
    seed = 42
    set_seed(seed)

    df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)
    strat_key = (
        df["sentiment"] + "_" + df["is_synthetic"]
        if "is_synthetic" in df.columns
        else df["sentiment"]
    )
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=seed, stratify=strat_key)
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    y_train = np.array([LABEL2ID[s] for s in train_df["sentiment"]], dtype=np.int64)
    y_test = np.array([LABEL2ID[s] for s in test_df["sentiment"]], dtype=np.int64)
    real_test_mask = (
        (test_df["is_synthetic"] == "False").values if "is_synthetic" in test_df.columns else None
    )

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_TOKENIZER_NAME)
    train_enc = tokenizer(
        train_df["text"].tolist(), padding="max_length", truncation=True, max_length=72, return_tensors="pt"
    )
    test_enc = tokenizer(
        test_df["text"].tolist(), padding="max_length", truncation=True, max_length=72, return_tensors="pt"
    )

    res = run_federated_bert_experiment(
        name="dp_sigma_2.32_eps8",
        train_ids=train_enc["input_ids"],
        train_mask=train_enc["attention_mask"],
        y_train=y_train,
        test_ids=test_enc["input_ids"],
        test_mask=test_enc["attention_mask"],
        y_test=y_test,
        real_test_mask=real_test_mask,
        dp_sigma=2.32,
        use_secure_agg=True,
        dirichlet_alpha=1.0,
        seed=seed,
    )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(
        f"\nEpsilon~8 run complete -> eps={res['dp_epsilon']} | "
        f"acc={res['final_metrics']['accuracy']} | f1={res['final_metrics']['macro_f1']}"
    )


if __name__ == "__main__":
    main()
