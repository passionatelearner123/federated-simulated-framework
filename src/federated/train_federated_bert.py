"""Federated BERT sentiment analysis with Differential Privacy and Secure Aggregation."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer

from .dp_accountant import compute_rdp_epsilon
from .models import build_bert_classifier
from .secure_aggregation import fedavg_with_optional_sa, partition_dirichlet

LABEL_LIST = ["negative", "neutral", "positive"]
LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}

DEFAULT_MODEL_NAME = "google/bert_uncased_L-2_H-128_A-2"
DEFAULT_TOKENIZER_NAME = "google-bert/bert-base-uncased"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    real_mask: np.ndarray | None = None,
    loss_val: float | None = None,
) -> dict:
    """Compute accuracy, macro/weighted F1, confusion matrix, and optional real-subset metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cls_rep = classification_report(
        y_true, y_pred, target_names=LABEL_LIST, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred).tolist()

    out: dict = {
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class_report": cls_rep,
        "confusion_matrix": cm,
    }
    if loss_val is not None:
        out["test_loss"] = round(float(loss_val), 4)
    if real_mask is not None and real_mask.any():
        yr_t = y_true[real_mask]
        yr_p = y_pred[real_mask]
        out["real_subset"] = {
            "num_rows": int(real_mask.sum()),
            "accuracy": round(float(accuracy_score(yr_t, yr_p)), 4),
            "macro_precision": round(
                float(precision_score(yr_t, yr_p, average="macro", zero_division=0)), 4
            ),
            "macro_recall": round(
                float(recall_score(yr_t, yr_p, average="macro", zero_division=0)), 4
            ),
            "macro_f1": round(
                float(f1_score(yr_t, yr_p, average="macro", zero_division=0)), 4
            ),
            "weighted_f1": round(
                float(f1_score(yr_t, yr_p, average="weighted", zero_division=0)), 4
            ),
        }
    return out


def eval_bert(
    model: nn.Module,
    loader: DataLoader,
    y_true: np.ndarray,
    real_mask: np.ndarray | None = None,
) -> dict:
    model.eval()
    total_loss = 0.0
    total_n = 0
    preds = []
    with torch.no_grad():
        for ids, mask, yb in loader:
            out = model(input_ids=ids, attention_mask=mask, labels=yb)
            bs = yb.size(0)
            total_loss += float(out.loss.item()) * bs
            total_n += bs
            preds.append(out.logits.argmax(dim=-1).numpy())
    return compute_metrics(
        y_true,
        np.concatenate(preds),
        real_mask=real_mask,
        loss_val=total_loss / max(total_n, 1),
    )


def run_federated_bert_experiment(
    name: str,
    train_ids: torch.Tensor,
    train_mask: torch.Tensor,
    y_train: np.ndarray,
    test_ids: torch.Tensor,
    test_mask: torch.Tensor,
    y_test: np.ndarray,
    real_test_mask: np.ndarray | None = None,
    dp_sigma: float = 1.0,
    use_secure_agg: bool = True,
    dirichlet_alpha: float = 1.0,
    num_clients: int = 5,
    num_rounds: int = 6,
    local_steps_per_round: int = 60,
    batch_size: int = 64,
    dp_accum_steps: int = 2,
    eval_batch_size: int = 256,
    lr: float = 1e-4,
    dp_clip_norm: float = 1.0,
    dp_virtual_batch: float = 2000.0,
    delta: float = 1e-5,
    model_name: str = DEFAULT_MODEL_NAME,
    seed: int = 42,
) -> dict:
    """Run FedAvg training of BERT with per-step DP noise and optional Secure Aggregation."""
    t0 = time.time()
    set_seed(seed)
    print(
        f"\n>>> Starting Federated BERT [{name}] "
        f"(dp_sigma={dp_sigma}, SA={use_secure_agg}, alpha={dirichlet_alpha}, seed={seed})"
    )

    test_loader = DataLoader(
        TensorDataset(test_ids, test_mask, torch.from_numpy(y_test)),
        batch_size=eval_batch_size,
        shuffle=False,
    )

    client_parts = partition_dirichlet(
        y_train, num_clients, alpha=dirichlet_alpha, num_classes=len(LABEL_LIST), seed=seed
    )
    client_loaders = []
    client_iters = []
    client_loss_fns = []
    for c_idx in client_parts:
        ds = TensorDataset(
            train_ids[c_idx], train_mask[c_idx], torch.from_numpy(y_train[c_idx])
        )
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
        client_loaders.append(dl)
        client_iters.append(iter(dl))
        cnts = np.bincount(y_train[c_idx], minlength=len(LABEL_LIST)).astype(np.float64)
        w = np.where(
            cnts > 0,
            (len(c_idx) / (float(len(LABEL_LIST)) * np.maximum(cnts, 1.0))) ** 0.75,
            0.0,
        )
        w = np.clip(w, 0.25, 5.0)
        client_loss_fns.append(nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32)))

    global_model = build_bert_classifier(model_name=model_name, num_labels=len(LABEL_LIST))
    local_model = copy.deepcopy(global_model)

    noise_std = (dp_sigma * dp_clip_norm) / dp_virtual_batch if dp_sigma > 0 else 0.0
    round_history = []
    sa_times = []
    final_eval = None

    for rnd in range(1, num_rounds + 1):
        r_t0 = time.time()
        global_state = copy.deepcopy(global_model.state_dict())
        client_states = []
        client_weights = []
        local_losses = []
        rnd_lr = lr * (1.0 - 0.4 * float(rnd - 1) / float(max(num_rounds - 1, 1)))

        for cid in range(num_clients):
            local_model.load_state_dict(global_state)
            local_model.train()
            opt = torch.optim.AdamW(local_model.parameters(), lr=rnd_lr, weight_decay=0.01)
            loss_fn = client_loss_fns[cid]

            c_loss = 0.0
            c_n = 0
            opt.zero_grad()
            for step_i in range(1, local_steps_per_round + 1):
                try:
                    ids_b, mask_b, yb = next(client_iters[cid])
                except StopIteration:
                    client_iters[cid] = iter(client_loaders[cid])
                    ids_b, mask_b, yb = next(client_iters[cid])

                logits = local_model(input_ids=ids_b, attention_mask=mask_b).logits
                loss_val = loss_fn(logits, yb)
                (loss_val / dp_accum_steps).backward()
                bs = yb.size(0)
                c_loss += float(loss_val.item()) * bs
                c_n += bs

                if step_i % dp_accum_steps == 0 or step_i == local_steps_per_round:
                    torch.nn.utils.clip_grad_norm_(local_model.parameters(), dp_clip_norm)
                    if dp_sigma > 0:
                        with torch.no_grad():
                            for p in local_model.parameters():
                                if p.grad is not None:
                                    p.grad.add_(torch.randn_like(p.grad) * noise_std)
                    opt.step()
                    opt.zero_grad()

            local_losses.append(c_loss / max(c_n, 1))
            client_states.append(
                {k: v.detach().cpu() for k, v in local_model.state_dict().items()}
            )
            client_weights.append(len(client_parts[cid]))

        new_state, sa_sec = fedavg_with_optional_sa(
            global_state,
            client_states,
            client_weights,
            use_secure_agg=use_secure_agg,
            round_seed=seed * 10 + rnd,
        )
        sa_times.append(sa_sec)
        global_model.load_state_dict(new_state)

        eval_res = eval_bert(global_model, test_loader, y_test, real_test_mask)
        final_eval = eval_res
        r_sec = round(time.time() - r_t0, 2)
        rec = {
            "round": rnd,
            "avg_client_train_loss": round(float(np.mean(local_losses)), 4),
            "test_loss": eval_res["test_loss"],
            "accuracy": eval_res["accuracy"],
            "macro_precision": eval_res["macro_precision"],
            "macro_recall": eval_res["macro_recall"],
            "macro_f1": eval_res["macro_f1"],
            "weighted_f1": eval_res["weighted_f1"],
            "sa_agg_seconds": sa_sec,
            "round_seconds": r_sec,
        }
        if "real_subset" in eval_res:
            rec["real_subset_accuracy"] = eval_res["real_subset"]["accuracy"]
        round_history.append(rec)
        print(
            f"  [{name}] Round {rnd}/{num_rounds} ({r_sec}s, agg={sa_sec}s) | "
            f"train_loss={rec['avg_client_train_loss']} | acc={rec['accuracy']} | f1={rec['macro_f1']}"
        )

    avg_n_k = len(y_train) / num_clients
    q = dp_virtual_batch / avg_n_k
    steps = num_rounds * (local_steps_per_round // dp_accum_steps)
    eps = compute_rdp_epsilon(q=q, sigma=dp_sigma, steps=steps, delta=delta)

    return {
        "name": name,
        "dp_sigma": dp_sigma,
        "dp_clip_norm": dp_clip_norm if dp_sigma > 0 else 1.0,
        "dp_epsilon": eps,
        "dp_delta": delta if dp_sigma > 0 else None,
        "use_secure_agg": use_secure_agg,
        "dirichlet_alpha": dirichlet_alpha,
        "avg_aggregation_seconds": round(float(np.mean(sa_times)), 3),
        "total_seconds": round(time.time() - t0, 2),
        "round_history": round_history,
        "final_metrics": final_eval,
    }


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Train Privacy-Preserving Federated BERT on cervical cancer discussions."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=repo_root / "data" / "cervical_cancer_patient_discussions_3class.csv",
        help="Path to 3-class sentiment CSV (requires 'text' and 'sentiment' columns).",
    )
    parser.add_argument("--dp-sigma", type=float, default=1.0, help="DP Gaussian noise multiplier.")
    parser.add_argument("--no-secure-agg", action="store_true", help="Disable pairwise Secure Aggregation.")
    parser.add_argument("--alpha", type=float, default=1.0, help="Dirichlet non-IID concentration parameter.")
    parser.add_argument("--clients", type=int, default=5, help="Number of federated clients.")
    parser.add_argument("--rounds", type=int, default=6, help="Number of FedAvg communication rounds.")
    parser.add_argument("--max-len", type=int, default=72, help="Max BERT token sequence length.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "data" / "federated_bert_run.json",
        help="Output JSON path for metrics.",
    )
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

    args = parse_args()
    torch.set_num_threads(8)
    set_seed(args.seed)

    df = pd.read_csv(args.csv, dtype=str, keep_default_na=False)
    print(f"Loaded {len(df):,} rows from {args.csv}")

    strat_col = (
        df["sentiment"] + "_" + df["is_synthetic"]
        if "is_synthetic" in df.columns
        else df["sentiment"]
    )
    train_df, test_df = train_test_split(
        df, test_size=0.20, random_state=args.seed, stratify=strat_col
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    y_train = np.array([LABEL2ID[s] for s in train_df["sentiment"]], dtype=np.int64)
    y_test = np.array([LABEL2ID[s] for s in test_df["sentiment"]], dtype=np.int64)
    real_test_mask = (
        (test_df["is_synthetic"] == "False").values
        if "is_synthetic" in test_df.columns
        else None
    )

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_TOKENIZER_NAME)
    train_enc = tokenizer(
        train_df["text"].tolist(),
        padding="max_length",
        truncation=True,
        max_length=args.max_len,
        return_tensors="pt",
    )
    test_enc = tokenizer(
        test_df["text"].tolist(),
        padding="max_length",
        truncation=True,
        max_length=args.max_len,
        return_tensors="pt",
    )

    res = run_federated_bert_experiment(
        name=f"fed_bert_sigma_{args.dp_sigma}_alpha_{args.alpha}",
        train_ids=train_enc["input_ids"],
        train_mask=train_enc["attention_mask"],
        y_train=y_train,
        test_ids=test_enc["input_ids"],
        test_mask=test_enc["attention_mask"],
        y_test=y_test,
        real_test_mask=real_test_mask,
        dp_sigma=args.dp_sigma,
        use_secure_agg=not args.no_secure_agg,
        dirichlet_alpha=args.alpha,
        num_clients=args.clients,
        num_rounds=args.rounds,
        seed=args.seed,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved Federated BERT metrics to {args.output}")
    print(
        f"Summary -> Accuracy: {res['final_metrics']['accuracy']} | "
        f"Macro F1: {res['final_metrics']['macro_f1']} | "
        f"Epsilon: {res['dp_epsilon']}"
    )


if __name__ == "__main__":
    main()
