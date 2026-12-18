# Multilingual Linguistic Acceptability Classification with Pure-PyTorch INT8 Compression

End-to-end NLP & Deep Learning pipeline for multilingual grammatical acceptability classification across **10,386 sentences** (`9,232` train / `1,154` validation), progressing from custom from-scratch neural architectures to fine-tuned multilingual transformers (**`mDeBERTa-v3-base`** & **`XLM-RoBERTa-base`**) with **custom pure-PyTorch per-row symmetric INT8 weight serialization** for 100%-offline inference under strict model size budgets (`< 512 MB`).

- **Experiment Tracking (Weights & Biases):** [cmpe460-assignment02-linguistic-acceptability](https://wandb.ai/yagmur_agacbacak/cmpe460-assignment02-linguistic-acceptability)

---

## 1. Iterative Engineering Progression (3 Phases, 15+ W&B Runs)

1. **Phase 1 — From-Scratch Neural Architectures (9 runs):** Custom cased Byte-Level BPE tokenizer + BiLSTM/BiGRU with Residual Multi-Head Self-Attention and Pre-LN Transformer Encoder trained exclusively on `data/train.csv`. Best score: **`0.5944` Batch Macro F1** (`+4.27` pts over the `0.5518` baseline).
2. **Phase 2 — Compact Pretrained Multilingual Encoders (7 runs, FP16):** Evaluated `Multilingual-MiniLM-L12-H384` (`0.5760`), `mMiniLMv2-L6` (`0.6250`), `distilbert-base-multilingual-cased` (`0.6722`), and `bert-base-multilingual-cased` (**`0.6996`**). Key ablation insight: MLM-pretrained encoders strongly outperform semantic-similarity-distilled MiniLM models on syntactic acceptability.
3. **Phase 3 — Replaced Token Detection (`mDeBERTa-v3-base`) & `XLM-RoBERTa-base` with Pure-PyTorch INT8 Storage:** Upgraded to **`microsoft/mdeberta-v3-base`** (pretrained with ELECTRA-style Replaced Token Detection on 100 languages) and **`FacebookAI/xlm-roberta-base`** using Layer-wise Learning Rate Decay (`LLRD = 0.90`), `batch_size = 16`, FP32 stability, and pure-PyTorch per-row symmetric **INT8** serialization (`266.2 MiB` `model.pt`, `weights_only=True` compatible, zero extra quantization libraries). Achieved **`0.8103` Global Macro F1 / `0.8077` Batch Macro F1 / `85.79%` Validation Accuracy** (**`+25.85` pts** above baseline).

---

## 2. Architecture & Pure-PyTorch INT8 Offline Loading

- **Offline Model Construction (`model.py`):** Loads architecture directly from local `./saved_objects/tokenizer/config.json` (`AutoConfig.from_pretrained(..., local_files_only=True)` + `AutoModel.from_config(config)`) — zero internet access at evaluation time (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`).
- **Classification Head:** Concatenated `[CLS]` + Masked Mean Pooling (`2 × 768 = 1536`) → `LayerNorm(1536)` → **5-Head Multi-Sample Dropout** (`p = 0.1, 0.2, 0.3, 0.4, 0.5`) → `Linear(1536 → 2)`.
- **Pure-PyTorch Per-Row INT8 Serialization (`Model.save` / `_dequantize_state_dict`):** Stores 2D weight matrices (`numel >= 100,000`) as `int8` tensors + `fp16` per-row scales (smaller float tensors as `fp16`), compressing **278M parameters** from `~532 MiB` to **`266.2 MiB` (~50% reduction)** while preserving `0.8048` 100%-offline Macro F1.

---

## 3. Experiment Comparison (W&B Logged Runs)

| Phase | Run Name | Backbone / Architecture | Saved Size | Best Ep | Val Macro F1 | Batch Macro F1 (`run_test.py`) | Val Acc |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline | Course Baseline | — | — | — | — | `0.5518` | — |
| Phase 1 | `exp1_bilstm_attn_weighted` | From-Scratch BiLSTM+MHA (`vocab=6000`) | 6.8 MiB | 15 | 0.5754 | 0.5500 | 0.6352 |
| Phase 1 | `exp2_bilstm_attn_unweighted` | From-Scratch BiLSTM+MHA (Unweighted) | 6.8 MiB | 8 | 0.5660 | 0.5675 | 0.6768 |
| Phase 1 | `exp3_bigru_attn_weighted` | From-Scratch BiGRU+MHA (`vocab=6000`) | 6.2 MiB | 23 | 0.5759 | 0.5766 | 0.6499 |
| Phase 1 | `exp4_transformer_encoder` | From-Scratch Pre-LN Transformer | 4.1 MiB | 7 | 0.5675 | 0.5562 | 0.6005 |
| Phase 1 | `exp5_bilstm_vocab4000` | From-Scratch BiLSTM+MHA (`vocab=4000`) | 5.9 MiB | 17 | 0.5918 | 0.5898 | 0.6672 |
| Phase 1 | `exp8_bilstm_lr5e4_wd5e2` | From-Scratch BiLSTM+MHA (`lr=5e-4, wd=5e-2`) | 6.8 MiB | 23 | 0.5931 | 0.5944 | 0.6776 |
| Phase 2 | `pt2_mMiniLM_L12_lr2e5_mild_weighted` | `Multilingual-MiniLM-L12-H384` (FP16) | 224.5 MiB | 8 | 0.5819 | 0.5760 | 0.7348 |
| Phase 2 | `pt4_mMiniLMv2_L6_lr3e5` | `mMiniLMv2-L6-H384` (FP16) | 204.1 MiB | 6 | 0.6261 | 0.6250 | 0.7548 |
| Phase 2 | `pt7_distilmbert_cased_lr3e5` | `distilbert-base-multilingual-cased` (FP16) | 257.0 MiB | 4 | 0.6760 | 0.6722 | 0.7556 |
| Phase 2 | `pt5_mbert_cased_lr2e5_unweighted` | `bert-base-multilingual-cased` (FP16) | 339.3 MiB | 6 | 0.6971 | 0.6996 | 0.7851 |
| Phase 3 | `v2_xlmr_base_lr15e5_mild_wt` | `FacebookAI/xlm-roberta-base` (`lr=1.5e-5`, wt, INT8) | ~266 MiB | 4 | 0.7630 | 0.7585 | 0.8206 |
| Phase 3 | `v2_xlmr_base_lr2e5_bs16_llrd` | `FacebookAI/xlm-roberta-base` (`lr=2e-5`, INT8) | ~266 MiB | 5 | 0.7738 | 0.7687 | 0.8302 |
| Phase 3 | `v2_mdeberta_v3_lr3e5_bs16_llrd` | `microsoft/mdeberta-v3-base` (`lr=3e-5`, INT8) | ~266 MiB | 6 | 0.8089 | 0.8048 | 0.8562 |
| Phase 3 | `v2_mdeberta_v3_lr15e5_mild_wt` | `microsoft/mdeberta-v3-base` (`lr=1.5e-5`, wt, INT8) | ~266 MiB | 3 | 0.8079 | 0.8077 | 0.8458 |
| **Phase 3 (Final)** | **`v2_mdeberta_v3_lr2e5_bs16_llrd`** | **`microsoft/mdeberta-v3-base` (`lr=2e-5, bs=16, LLRD=0.9`, INT8)** | **266.2 MiB** | **4** | **0.8103** | **0.8077** | **0.8579** |

---

## 4. Repository Structure & Dataset Schema

```text
├── main.py            # Training & multi-phase experiment orchestrator (LLRD, W&B)
├── model.py           # Transformer + [CLS]/MeanPool + Multi-Sample Dropout + INT8 serialization
├── data_utils.py      # Dataset, Preprocessor & offline AutoTokenizer wrapper
├── trainer_utils.py   # Training/evaluation loops, macro F1 selection & W&B logging
├── run_test.py        # 100% offline evaluation entrypoint
├── requirements.txt   # Python dependencies
└── .gitignore         # Excludes model checkpoints (266 MB) & course CSV files
```

> **Note on Data & Weights:** Course datasets (`data/train.csv`, `data/validation.csv` with columns `language,sentence,label`) and the quantized `266.2 MiB` model checkpoint (`saved_objects/model.pt`) are excluded from version control.

---

## 5. Usage

```bash
pip install -r requirements.txt

# Train the winning mDeBERTa-v3-base configuration on GPU
python main.py --mode train --exp-name v2_mdeberta_v3_lr2e5_bs16_llrd --device cuda

# Verify 100% offline evaluation
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python run_test.py --valid
```
