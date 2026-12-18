# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
# ! Main training & hyperparameter experiment runner for
# ! CMPE 460 - Deep Learning Assignment 02 (Linguistic Acceptability)
# ! High-Accuracy Pretrained Multilingual Fine-Tuning (INT8 < 300 MiB)
# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

import argparse
import gc
import json
import os
import random
import re
import shutil
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from data_utils import Dataset, Preprocessor, Tokenizer
from model import Model
from trainer_utils import Trainer


FEATURES = ["language", "sentence"]
LABEL_COLUMN = "label"
TRAIN_PATH = "./data/train.csv"
VALID_PATH = "./data/validation.csv"
SAVED_TOKENIZER_DIR = "./saved_objects/tokenizer"
SAVED_MODEL_PATH = "./saved_objects/model.pt"
WANDB_PROJECT = "cmpe460-assignment02-linguistic-acceptability"
MILD_CLASS_WEIGHTS = [1.25, 0.85]
MAX_SUBMISSION_MB = 512.0


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        print("[Warning] CUDA requested but not available; falling back to CPU.")
        return "cpu"
    return requested


def dir_size_mb(path: str) -> float:
    total = 0
    if os.path.isfile(path):
        total = os.path.getsize(path)
    elif os.path.isdir(path):
        for root, _, files in os.walk(path):
            for f in files:
                total += os.path.getsize(os.path.join(root, f))
    return total / (1024 * 1024)


def get_v2_experiments() -> List[Dict]:
    """Phase 3 high-accuracy experiments targeting 0.78-0.84+ Macro F1 (< 300 MiB INT8)."""
    base = {
        "max_length": 80,
        "pooling_mode": "cls_mean",
        "use_lang_pair": False,
        "batch_size": 16,
        "val_batch_size": 32,  # Matches run_test.py exactly
        "weight_decay": 0.01,
        "label_smoothing": 0.05,
        "class_weights": None,
        "llrd": 0.90,
        "warmup_ratio": 0.1,
        "epochs": 6,
        "patience": 3,
        "calibrate_threshold": True,
        "seed": 42,
    }

    return [
        {
            **base,
            "name": "v2_mdeberta_v3_lr2e5_bs16_llrd",
            "model_name": "microsoft/mdeberta-v3-base",
            "lr": 2e-5,
            "head_lr": 1e-4,
            "use_amp": False,  # DeBERTa-v3 must train in FP32 to prevent T4 FP16 NaN overflow
        },
        {
            **base,
            "name": "v2_mdeberta_v3_lr15e5_mild_wt",
            "model_name": "microsoft/mdeberta-v3-base",
            "lr": 1.5e-5,
            "head_lr": 8e-5,
            "class_weights": MILD_CLASS_WEIGHTS,
            "use_amp": False,
        },
        {
            **base,
            "name": "v2_mdeberta_v3_lr3e5_bs16_llrd",
            "model_name": "microsoft/mdeberta-v3-base",
            "lr": 3e-5,
            "head_lr": 1.2e-4,
            "use_amp": False,
        },
        {
            **base,
            "name": "v2_xlmr_base_lr2e5_bs16_llrd",
            "model_name": "FacebookAI/xlm-roberta-base",
            "lr": 2e-5,
            "head_lr": 1e-4,
            "use_amp": True,
        },
        {
            **base,
            "name": "v2_xlmr_base_lr15e5_mild_wt",
            "model_name": "FacebookAI/xlm-roberta-base",
            "lr": 1.5e-5,
            "head_lr": 8e-5,
            "class_weights": MILD_CLASS_WEIGHTS,
            "use_amp": True,
        },
    ]


def build_llrd_optimizer(
    model: nn.Module,
    lr: float,
    head_lr: float,
    weight_decay: float,
    llrd: float = 0.90,
) -> torch.optim.Optimizer:
    """Layer-wise Learning Rate Decay (LLRD) AdamW for Transformer fine-tuning."""
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "head_norm.weight")

    # Detect number of transformer layers
    num_layers = 12
    for name, _ in model.named_parameters():
        m = re.search(r"layer\.(\d+)\.", name)
        if m:
            num_layers = max(num_layers, int(m.group(1)) + 1)

    grouped: Dict[tuple, List[torch.nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay

        if name.startswith("head_norm") or name.startswith("classifier"):
            param_lr = head_lr
        elif "embeddings" in name or "rel_embeddings" in name:
            param_lr = lr * (llrd ** num_layers)
        else:
            m = re.search(r"layer\.(\d+)\.", name)
            if m:
                layer_idx = int(m.group(1))
                depth_from_top = max(num_layers - 1 - layer_idx, 0)
                param_lr = lr * (llrd ** depth_from_top)
            else:
                param_lr = lr

        key = (round(param_lr, 12), wd)
        grouped.setdefault(key, []).append(param)

    # Place head group first? No: place top-encoder lr first so logged `lr` tracks backbone lr
    param_groups = [
        {"params": params, "lr": g_lr, "weight_decay": g_wd}
        for (g_lr, g_wd), params in sorted(grouped.items(), key=lambda item: item[0][0])
    ]
    return torch.optim.AdamW(param_groups, lr=lr)


def run_single_experiment(
    cfg: Dict,
    device: str,
    project_name: str,
    wandb_mode: str,
    tokenizer_dir: str,
    save_model_path: Optional[str] = None,
    max_train_batches: Optional[int] = None,
    max_eval_batches: Optional[int] = None,
) -> Dict:
    set_seed(cfg.get("seed", 42))
    print(f"\n{'=' * 78}")
    print(
        f"Running: {cfg['name']} | model={cfg['model_name']} | lr={cfg['lr']} | "
        f"bs={cfg['batch_size']} | llrd={cfg['llrd']} | amp={cfg['use_amp']} | "
        f"weights={cfg['class_weights']} | epochs={cfg['epochs']} | device={device}",
        flush=True,
    )
    print(f"{'=' * 78}", flush=True)

    # 1. Save pretrained fast tokenizer + local config.json
    tokenizer = Tokenizer(
        pretrained_path=tokenizer_dir,
        model_name=cfg["model_name"],
        max_length=cfg["max_length"],
        use_lang_pair=cfg["use_lang_pair"],
    )
    tokenizer.train(
        model_name=cfg["model_name"],
        max_length=cfg["max_length"],
        use_lang_pair=cfg["use_lang_pair"],
        pooling_mode=cfg["pooling_mode"],
        save_path=tokenizer_dir,
    )

    # 2. Build DataLoaders using untouched Dataset class
    preprocessor = Preprocessor(
        feature_columns=FEATURES,
        label_column=LABEL_COLUMN,
        tokenizer=tokenizer,
    )
    train_loader = Dataset(
        TRAIN_PATH, preprocessor, batch_size=cfg["batch_size"], shuffle=True
    ).prepare_data()
    val_loader = Dataset(
        VALID_PATH,
        preprocessor,
        batch_size=cfg.get("val_batch_size", 32),
        shuffle=False,
    ).prepare_data()

    # 3. Initialize Pretrained Model
    model = Model(
        input_dim=tokenizer.vocab_size,
        output_dim=2,
        device=device,
        pretrained_path=None,
        model_name=cfg["model_name"],
        tokenizer_path=tokenizer_dir,
        pooling_mode=cfg["pooling_mode"],
    )
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Vocab size: {tokenizer.vocab_size:,} | pad_token_id: {model.pad_token_id} | "
        f"Trainable params: {num_params:,}",
        flush=True,
    )

    # 4. Loss & LLRD Optimizer
    if cfg["class_weights"] is not None:
        w = torch.tensor(cfg["class_weights"], dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(
            weight=w, label_smoothing=cfg.get("label_smoothing", 0.05)
        )
    else:
        loss_fn = nn.CrossEntropyLoss(
            label_smoothing=cfg.get("label_smoothing", 0.05)
        )

    optimizer = build_llrd_optimizer(
        model,
        lr=cfg["lr"],
        head_lr=cfg.get("head_lr", cfg["lr"] * 5.0),
        weight_decay=cfg["weight_decay"],
        llrd=cfg.get("llrd", 0.90),
    )

    run_config = {
        **cfg,
        "training_type": "pretrained_v2_int8",
        "vocab_size": tokenizer.vocab_size,
        "pad_token_id": model.pad_token_id,
        "num_params": num_params,
        "device": device,
        "weight_compression": "per_row_int8",
    }

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        project_name=project_name,
        device=device,
        use_amp=cfg.get("use_amp", True),
        warmup_ratio=cfg.get("warmup_ratio", 0.1),
        grad_clip=1.0,
        patience=cfg.get("patience", 3),
        calibrate_threshold=cfg.get("calibrate_threshold", True),
        run_name=cfg["name"],
        config=run_config,
        wandb_mode=wandb_mode,
        max_train_batches=max_train_batches,
        max_eval_batches=max_eval_batches,
    )
    metrics = trainer.train(train_loader, val_loader, epochs=cfg["epochs"])

    model_mb = 0.0
    if save_model_path is not None:
        model.save(save_model_path)
        model_mb = dir_size_mb(save_model_path)
        print(
            f"Saved INT8-compressed weights -> {save_model_path} ({model_mb:.2f} MiB)",
            flush=True,
        )

    del trainer, optimizer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "name": cfg["name"],
        "config": run_config,
        "model_size_mib": round(model_mb, 2),
        **metrics,
    }


def promote_winner(best_tok_dir: str, best_model_file: str) -> None:
    if os.path.exists(SAVED_TOKENIZER_DIR):
        shutil.rmtree(SAVED_TOKENIZER_DIR)
    shutil.copytree(best_tok_dir, SAVED_TOKENIZER_DIR)
    os.makedirs(os.path.dirname(SAVED_MODEL_PATH), exist_ok=True)
    shutil.copy2(best_model_file, SAVED_MODEL_PATH)

    model_mb = dir_size_mb(SAVED_MODEL_PATH)
    tok_mb = dir_size_mb(SAVED_TOKENIZER_DIR)
    total_saved_mb = model_mb + tok_mb
    print(
        f"\nSaved winning artifacts to {SAVED_TOKENIZER_DIR} ({tok_mb:.2f} MiB) "
        f"and {SAVED_MODEL_PATH} ({model_mb:.2f} MiB)"
    )
    print(f"Total saved_objects size: {total_saved_mb:.2f} MiB (Limit: {MAX_SUBMISSION_MB:.0f} MB)")
    assert total_saved_mb < MAX_SUBMISSION_MB - 10, (
        f"Total saved_objects size ({total_saved_mb:.2f} MiB) exceeds safe 512 MB limit!"
    )


def main():
    parser = argparse.ArgumentParser(
        description="CMPE 460 Assignment 02 - High-Accuracy Pretrained Fine-Tuning (INT8 < 300 MiB)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="v2_experiments",
        choices=["smoke", "train", "v2_experiments"],
        help="smoke: 1-batch mDeBERTa INT8 offline check; train: single run; v2_experiments: full 5-run suite",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--project", type=str, default=WANDB_PROJECT)
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default="online",
        choices=["online", "offline", "disabled"],
    )
    parser.add_argument(
        "--exp-name",
        type=str,
        default="v2_mdeberta_v3_lr2e5_bs16_llrd",
        help="Experiment name to run when --mode train",
    )
    parser.add_argument(
        "--results-out",
        type=str,
        default=None,
        help="Optional path to save JSON experiment summary",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)

    if args.mode == "smoke":
        cfg = get_v2_experiments()[0]  # microsoft/mdeberta-v3-base
        cfg["name"] = "smoke_mdeberta_v3_int8"
        cfg["epochs"] = 1
        cfg["calibrate_threshold"] = False
        res = run_single_experiment(
            cfg=cfg,
            device=device,
            project_name=args.project,
            wandb_mode="disabled",
            tokenizer_dir=SAVED_TOKENIZER_DIR,
            save_model_path=SAVED_MODEL_PATH,
            max_train_batches=1,
            max_eval_batches=1,
        )
        print("\n[Smoke Test Summary]", json.dumps(res, indent=2))
        return

    if args.mode == "train":
        exps = {e["name"]: e for e in get_v2_experiments()}
        if args.exp_name not in exps:
            raise ValueError(f"Unknown --exp-name '{args.exp_name}'. Choices: {list(exps.keys())}")
        cfg = exps[args.exp_name]
        res = run_single_experiment(
            cfg=cfg,
            device=device,
            project_name=args.project,
            wandb_mode=args.wandb_mode,
            tokenizer_dir=SAVED_TOKENIZER_DIR,
            save_model_path=SAVED_MODEL_PATH,
        )
        print("\n[Single Train Summary]", json.dumps(res, indent=2))
        return

    experiments = get_v2_experiments()
    tmp_root = "./.exp_v2_artifacts"
    os.makedirs(tmp_root, exist_ok=True)

    results = []
    best_result = None
    best_key = (-1.0, -1.0)
    best_tok_dir = None
    best_model_file = None

    try:
        for cfg in experiments:
            exp_dir = os.path.join(tmp_root, cfg["name"])
            exp_tok_dir = os.path.join(exp_dir, "tokenizer")
            exp_model_file = os.path.join(exp_dir, "model.pt")
            os.makedirs(exp_tok_dir, exist_ok=True)

            res = run_single_experiment(
                cfg=cfg,
                device=device,
                project_name=args.project,
                wandb_mode=args.wandb_mode,
                tokenizer_dir=exp_tok_dir,
                save_model_path=exp_model_file,
            )
            results.append(res)

            if args.results_out:
                os.makedirs(os.path.dirname(os.path.abspath(args.results_out)), exist_ok=True)
                with open(args.results_out, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2)

            cur_key = (res["best_val_f1_batch_macro"], res["best_val_f1_macro"])
            if cur_key > best_key:
                best_key = cur_key
                best_result = res
                best_tok_dir = exp_tok_dir
                best_model_file = exp_model_file

        if best_tok_dir is not None and best_model_file is not None:
            print(
                f"\n>>> V2 WINNER: {best_result['name']} | "
                f"val_f1_batch_macro={best_result['best_val_f1_batch_macro']:.4f} | "
                f"val_f1_macro={best_result['best_val_f1_macro']:.4f} | "
                f"model.pt={best_result['model_size_mib']:.2f} MiB"
            )
            promote_winner(best_tok_dir, best_model_file)

        print("\n=== V2 HIGH-ACCURACY PRETRAINED EXPERIMENT SUMMARY ===")
        header = (
            f"{'Experiment':<34} {'Model':<26} {'SizeMiB':>7} "
            f"{'Ep':>3} {'ValF1':>8} {'BatchF1':>8} {'ValAcc':>8}"
        )
        print(header)
        print("-" * len(header))
        for r in results:
            c = r["config"]
            short_model = c["model_name"].split("/")[-1][:24]
            print(
                f"{r['name']:<34} {short_model:<26} {r['model_size_mib']:>7.1f} "
                f"{r['best_epoch']:>3} {r['best_val_f1_macro']:>8.4f} "
                f"{r['best_val_f1_batch_macro']:>8.4f} {r['best_val_accuracy']:>8.4f}"
            )
    finally:
        if os.path.exists(tmp_root):
            shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
