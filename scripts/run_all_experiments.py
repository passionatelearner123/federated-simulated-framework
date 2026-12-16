"""Run the full benchmark suite: baselines, DP sweep, SA ablation, Dirichlet alpha sweep, and 5-fold CV."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer

from scripts.plot_results import generate_figures
from src.federated.models import TextBiLSTM, TextCNN, build_bert_classifier
from src.federated.train_federated_bert import (
    DEFAULT_MODEL_NAME,
    DEFAULT_TOKENIZER_NAME,
    LABEL2ID,
    LABEL_LIST,
    compute_metrics,
    eval_bert,
    run_federated_bert_experiment,
    set_seed,
)

DATA_DIR = REPO_ROOT / "data"
FIG_DIR = DATA_DIR / "figures"
CSV_PATH = DATA_DIR / "cervical_cancer_patient_discussions_3class.csv"
RESULTS_JSON = DATA_DIR / "all_experiments_results.json"

SEED = 42
NUM_ROUNDS = 6
BATCH_SIZE = 64
EVAL_BATCH_SIZE = 256
LR = 1e-4
MAX_LEN = 72


def save_results(results: dict) -> None:
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

    t_all0 = time.time()
    torch.set_num_threads(8)
    set_seed(SEED)

    if RESULTS_JSON.exists():
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            results = json.load(f)
        print("Loaded existing checkpoint:", RESULTS_JSON)
    else:
        results = {"baselines": {}, "dp_sweep": [], "ablation": {}, "five_fold_cv": []}

    df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)
    print(f"Loaded {len(df):,} rows from {CSV_PATH}")

    strat_key = (
        df["sentiment"] + "_" + df["is_synthetic"]
        if "is_synthetic" in df.columns
        else df["sentiment"]
    )
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=SEED, stratify=strat_key)
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    y_train = np.array([LABEL2ID[s] for s in train_df["sentiment"]], dtype=np.int64)
    y_test = np.array([LABEL2ID[s] for s in test_df["sentiment"]], dtype=np.int64)
    real_test_mask = (
        (test_df["is_synthetic"] == "False").values if "is_synthetic" in test_df.columns else None
    )

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_TOKENIZER_NAME)
    t_tok = time.time()
    train_enc = tokenizer(
        train_df["text"].tolist(), padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt"
    )
    test_enc = tokenizer(
        test_df["text"].tolist(), padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt"
    )
    print(f"Tokenized 80/20 split in {time.time() - t_tok:.2f}s")

    # 1A. SVM Baseline
    if "svm" not in results["baselines"]:
        t_s = time.time()
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=35000, sublinear_tf=True)
        X_tr = vec.fit_transform(train_df["text"])
        X_te = vec.transform(test_df["text"])
        svm = LinearSVC(C=1.0, random_state=SEED)
        svm.fit(X_tr, y_train)
        preds = svm.predict(X_te)
        m = compute_metrics(y_test, preds, real_mask=real_test_mask)
        m["train_seconds"] = round(time.time() - t_s, 2)
        results["baselines"]["svm"] = m
        save_results(results)
        print(f"[Baseline SVM] acc={m['accuracy']} | f1={m['macro_f1']} ({m['train_seconds']}s)")

    # 1B. CNN Baseline
    if "cnn" not in results["baselines"]:
        t_s = time.time()
        set_seed(SEED)
        cnn = TextCNN()
        opt = torch.optim.AdamW(cnn.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()
        tr_l = DataLoader(TensorDataset(train_enc["input_ids"], torch.from_numpy(y_train)), batch_size=128, shuffle=True)
        te_l = DataLoader(TensorDataset(test_enc["input_ids"], torch.from_numpy(y_test)), batch_size=256)
        cnn.train()
        for _ in range(4):
            for ids_b, yb in tr_l:
                opt.zero_grad()
                loss = loss_fn(cnn(ids_b), yb)
                loss.backward()
                opt.step()
        cnn.eval()
        preds, tot_loss, tot_n = [], 0.0, 0
        with torch.no_grad():
            for ids_b, yb in te_l:
                logits = cnn(ids_b)
                tot_loss += float(loss_fn(logits, yb).item()) * yb.size(0)
                tot_n += yb.size(0)
                preds.append(logits.argmax(-1).numpy())
        m = compute_metrics(y_test, np.concatenate(preds), real_mask=real_test_mask, loss_val=tot_loss / tot_n)
        m["train_seconds"] = round(time.time() - t_s, 2)
        results["baselines"]["cnn"] = m
        save_results(results)
        print(f"[Baseline CNN] acc={m['accuracy']} | f1={m['macro_f1']} ({m['train_seconds']}s)")

    # 1C. LSTM Baseline
    if "lstm" not in results["baselines"]:
        t_s = time.time()
        set_seed(SEED)
        lstm = TextBiLSTM()
        opt = torch.optim.AdamW(lstm.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()
        tr_l = DataLoader(
            TensorDataset(train_enc["input_ids"], train_enc["attention_mask"], torch.from_numpy(y_train)),
            batch_size=128,
            shuffle=True,
        )
        te_l = DataLoader(
            TensorDataset(test_enc["input_ids"], test_enc["attention_mask"], torch.from_numpy(y_test)),
            batch_size=256,
        )
        lstm.train()
        for _ in range(4):
            for ids_b, mask_b, yb in tr_l:
                opt.zero_grad()
                loss = loss_fn(lstm(ids_b, mask_b), yb)
                loss.backward()
                opt.step()
        lstm.eval()
        preds, tot_loss, tot_n = [], 0.0, 0
        with torch.no_grad():
            for ids_b, mask_b, yb in te_l:
                logits = lstm(ids_b, mask_b)
                tot_loss += float(loss_fn(logits, yb).item()) * yb.size(0)
                tot_n += yb.size(0)
                preds.append(logits.argmax(-1).numpy())
        m = compute_metrics(y_test, np.concatenate(preds), real_mask=real_test_mask, loss_val=tot_loss / tot_n)
        m["train_seconds"] = round(time.time() - t_s, 2)
        results["baselines"]["lstm"] = m
        save_results(results)
        print(f"[Baseline LSTM] acc={m['accuracy']} | f1={m['macro_f1']} ({m['train_seconds']}s)")

    # 1D. Centralised BERT Baseline
    if "centralised_bert" not in results["baselines"]:
        t_s = time.time()
        set_seed(SEED)
        cb = build_bert_classifier(model_name=DEFAULT_MODEL_NAME, num_labels=len(LABEL_LIST))
        opt = torch.optim.AdamW(cb.parameters(), lr=LR, weight_decay=0.01)
        tr_l = DataLoader(
            TensorDataset(train_enc["input_ids"], train_enc["attention_mask"], torch.from_numpy(y_train)),
            batch_size=BATCH_SIZE,
            shuffle=True,
        )
        te_l = DataLoader(
            TensorDataset(test_enc["input_ids"], test_enc["attention_mask"], torch.from_numpy(y_test)),
            batch_size=EVAL_BATCH_SIZE,
        )
        ep_m = {}
        for ep in range(1, NUM_ROUNDS + 1):
            cb.train()
            for ids_b, mask_b, yb in tr_l:
                opt.zero_grad()
                out = cb(input_ids=ids_b, attention_mask=mask_b, labels=yb)
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(cb.parameters(), 1.0)
                opt.step()
            ep_m = eval_bert(cb, te_l, y_test, real_test_mask)
            print(f"  [Centralised BERT] Epoch {ep}/{NUM_ROUNDS} | acc={ep_m['accuracy']} | f1={ep_m['macro_f1']}")
        ep_m["train_seconds"] = round(time.time() - t_s, 2)
        results["baselines"]["centralised_bert"] = ep_m
        save_results(results)
        print(f"[Baseline Centralised BERT] acc={ep_m['accuracy']} | f1={ep_m['macro_f1']} ({ep_m['train_seconds']}s)")

    # 2. DP Noise Sweep
    done_sigmas = {round(d["dp_sigma"], 2): d for d in results["dp_sweep"]}
    for sigma in [0.0, 0.5, 1.0, 1.5, 2.0]:
        if round(sigma, 2) not in done_sigmas:
            res_dp = run_federated_bert_experiment(
                name=f"dp_sigma_{sigma}",
                train_ids=train_enc["input_ids"],
                train_mask=train_enc["attention_mask"],
                y_train=y_train,
                test_ids=test_enc["input_ids"],
                test_mask=test_enc["attention_mask"],
                y_test=y_test,
                real_test_mask=real_test_mask,
                dp_sigma=sigma,
                use_secure_agg=False,
                seed=SEED,
            )
            done_sigmas[round(sigma, 2)] = res_dp
            results["dp_sweep"] = [done_sigmas[s] for s in sorted(done_sigmas.keys())]
            save_results(results)

    # 3. Ablation (DP + Secure Aggregation)
    if "no_privacy" not in results["ablation"]:
        results["ablation"]["no_privacy"] = done_sigmas[0.0]
        save_results(results)
    if "dp_only" not in results["ablation"]:
        results["ablation"]["dp_only"] = done_sigmas[1.0]
        save_results(results)
    if "sa_only" not in results["ablation"]:
        results["ablation"]["sa_only"] = run_federated_bert_experiment(
            name="ablation_sa_only",
            train_ids=train_enc["input_ids"],
            train_mask=train_enc["attention_mask"],
            y_train=y_train,
            test_ids=test_enc["input_ids"],
            test_mask=test_enc["attention_mask"],
            y_test=y_test,
            real_test_mask=real_test_mask,
            dp_sigma=0.0,
            use_secure_agg=True,
            seed=SEED,
        )
        save_results(results)
    if "full_dp_sa" not in results["ablation"]:
        results["ablation"]["full_dp_sa"] = run_federated_bert_experiment(
            name="ablation_full_dp_sa",
            train_ids=train_enc["input_ids"],
            train_mask=train_enc["attention_mask"],
            y_train=y_train,
            test_ids=test_enc["input_ids"],
            test_mask=test_enc["attention_mask"],
            y_test=y_test,
            real_test_mask=real_test_mask,
            dp_sigma=1.0,
            use_secure_agg=True,
            seed=SEED,
        )
        save_results(results)

    # 4. Non-IID Dirichlet Alpha Sweep
    if "alpha_sweep" not in results:
        results["alpha_sweep"] = []
    done_alphas = {round(a["dirichlet_alpha"], 2): a for a in results["alpha_sweep"]}
    if 1.0 not in done_alphas and "full_dp_sa" in results["ablation"]:
        done_alphas[1.0] = results["ablation"]["full_dp_sa"]
        results["alpha_sweep"] = [done_alphas[k] for k in sorted(done_alphas.keys())]
        save_results(results)

    for alpha_val in [0.1, 0.5, 1.0, 5.0]:
        if round(alpha_val, 2) not in done_alphas:
            res_a = run_federated_bert_experiment(
                name=f"alpha_{alpha_val}",
                train_ids=train_enc["input_ids"],
                train_mask=train_enc["attention_mask"],
                y_train=y_train,
                test_ids=test_enc["input_ids"],
                test_mask=test_enc["attention_mask"],
                y_test=y_test,
                real_test_mask=real_test_mask,
                dp_sigma=1.0,
                use_secure_agg=True,
                dirichlet_alpha=alpha_val,
                seed=SEED,
            )
            done_alphas[round(alpha_val, 2)] = res_a
            results["alpha_sweep"] = [done_alphas[k] for k in sorted(done_alphas.keys())]
            save_results(results)

    # 5. 5-Fold Cross-Validation
    if len(results["five_fold_cv"]) < 5:
        print("\n>>> Tokenizing full dataset for 5-Fold Cross-Validation...")
        full_enc = tokenizer(
            df["text"].tolist(), padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt"
        )
        y_all = np.array([LABEL2ID[s] for s in df["sentiment"]], dtype=np.int64)
        real_all = (df["is_synthetic"] == "False").values if "is_synthetic" in df.columns else None
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        done_folds = {f["fold"] for f in results["five_fold_cv"]}

        for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(y_all)), strat_key), start=1):
            if fold_idx in done_folds:
                continue
            res_f = run_federated_bert_experiment(
                name=f"cv_fold_{fold_idx}",
                train_ids=full_enc["input_ids"][tr_idx],
                train_mask=full_enc["attention_mask"][tr_idx],
                y_train=y_all[tr_idx],
                test_ids=full_enc["input_ids"][te_idx],
                test_mask=full_enc["attention_mask"][te_idx],
                y_test=y_all[te_idx],
                real_test_mask=real_all[te_idx] if real_all is not None else None,
                dp_sigma=1.0,
                use_secure_agg=True,
                seed=SEED + fold_idx,
            )
            results["five_fold_cv"].append(
                {"fold": fold_idx, "metrics": res_f["final_metrics"], "total_seconds": res_f["total_seconds"]}
            )
            save_results(results)

    results["total_suite_seconds"] = round(time.time() - t_all0, 2)
    save_results(results)
    generate_figures(results, FIG_DIR)
    print("\nALL EXPERIMENTS COMPLETED SUCCESSFULLY in", results["total_suite_seconds"], "s")


if __name__ == "__main__":
    main()
