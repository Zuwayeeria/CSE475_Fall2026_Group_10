# CSE475: Machine Learning — Final Project (Fall 2026)
## Transformer-Based Multi-Class Emotion Classification: mBERT vs. DeBERTa-v3 on `dair-ai/emotion`

- **Institution:** Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh
- **Instructor:** Dr. Mohammad Rifat Ahmmad Rashid (Associate Professor, Dept. of CSE)
- **Course & Section:** CSE475 — Section `3`
- **Group Number:** `Group_10`

### Group Details

| Student ID | Name | 
| :--- | :--- |
| `2023-2-60-279` | Zuwayeeria Binte Sharif |

---

### Assigned Dataset & Links

- **Assigned Dataset:** [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) (`split` configuration — 16,000 train / 2,000 validation / 2,000 test)
- **Task:** Multi-class Emotion / Sentiment Classification (6 classes: `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`)
- **Language:** English
- **Public Kaggle Notebook:** [CSE475_Fall2026_Group_10 on Kaggle](https://www.kaggle.com/code/sifatbin/cse475-fall2026-group10)

---

### Results Summary (Held-Out Test Set, $N = 2{,}000$)

Both models were fine-tuned for **15 epochs** (early stopping disabled to observe full overfitting dynamics) on **Kaggle Tesla T4 (x2)** GPUs (`SEED = 42`, `LR = 2e-5`, effective batch size `32`, `MAX_LENGTH = 128`), with `load_best_model_at_end=True` reloading each model's peak validation Macro F1 checkpoint (**Epoch 9** for mBERT, **Epoch 8** for DeBERTa-v3) prior to test evaluation.

| Model | Hugging Face ID | Parameters | Test Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Weighted F1 (%) | Train Time (s) | Hardware | >70% Req |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Model 1: mBERT** | `bert-base-multilingual-cased` | 177.9M | 92.60 | 87.18 | 90.09 | **88.45** | 92.71 | 2620.0 | Kaggle Tesla T4 (x2) | **PASS** |
| **Model 2: DeBERTa-v3** | `microsoft/deberta-v3-base` | 184.4M | **93.15** | **88.63** | 88.34 | 88.42 | **93.15** | 2936.6 | Kaggle Tesla T4 (x2) | **PASS** |

#### Per-Class Test F1 Comparison (%)

| Emotion | Test Support | mBERT F1 (%) | DeBERTa-v3 F1 (%) | Delta (DeBERTa − mBERT) |
| :--- | :---: | :---: | :---: | :---: |
| `sadness` | 581 | 96.89 | **97.24** | +0.35 |
| `joy` | 695 | 94.61 | **95.03** | +0.43 |
| `love` | 159 | 84.02 | **84.68** | +0.66 |
| `anger` | 275 | 92.00 | **93.48** | +1.48 |
| `fear` | 224 | 88.33 | **88.69** | +0.36 |
| `surprise` | 66 | **74.83** | 71.43 | −3.40 |

**Key Findings:**
- Both models comfortably exceed the **>70% Accuracy and >70% Macro F1** project requirement.
- **DeBERTa-v3** outperforms **mBERT** on overall Test Accuracy (+0.55%), Weighted F1 (+0.44%), Macro Precision (+1.45%), and **5 out of 6 emotion classes** (covering 96.7% of test tweets), while converging to a lower validation loss earlier (Epoch 2: `0.3538` vs. Epoch 4: `0.3689`).
- Prolonged 15-epoch training clearly exposed **probability miscalibration / overfitting**: validation cross-entropy loss rose from `~0.35–0.37` to `0.91–0.95` while Macro F1 plateaued near `~91%`, demonstrating why early stopping and `load_best_model_at_end=True` are essential.

---

### Repository Structure

```text
CSE475_Fall2026_Group_10/
├── README.md                                  # Project overview, group details, Kaggle link, results summary
├── requirements.txt                           # Python dependencies
├── notebooks/
│   └── CSE475_Fall2026_Group_10.ipynb         # Executed Kaggle notebook with all outputs & plots
├── report/
│   ├── CSE475_Fall2026_Group_10_Report.pdf    # Final IEEE conference report (PDF)
│   └── source/                                # LaTeX source (.tex, .bib, figures)
└── results/                                   # Exported confusion matrices, loss curves, and CSV metrics
```

---

### How to Reproduce

1. **On Kaggle (Recommended):**
   - Open the [public Kaggle notebook](https://www.kaggle.com/code/sifatbin/cse475-fall2026-group10).
   - Click **Copy & Edit**, enable **Accelerator = GPU T4 x2** and **Internet = On**, and run **Save Version → Save & Run All**.
2. **Locally:**
   ```bash
   git clone https://github.com/<YOUR_USERNAME>/CSE475_Fall2026_Group_10.git
   cd CSE475_Fall2026_Group_10
   pip install -r requirements.txt
   jupyter notebook notebooks/CSE475_Fall2026_Group_10.ipynb
   ```

---

### References

- E. Saravia et al., *"CARER: Contextualized Affect Representations for Emotion Recognition,"* EMNLP 2018 (`dair-ai/emotion`).
- J. Devlin et al., *"BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding,"* NAACL 2019 (`bert-base-multilingual-cased`).
- P. He et al., *"DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing,"* ICLR 2023 (`microsoft/deberta-v3-base`).