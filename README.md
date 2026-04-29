# SPR 2026 Mammography Report Classification — BI-RADS Prediction

**Final Rank: 14th out of 371 teams (Private LB) · 41st (Public LB)**

A multi-track ensemble pipeline for predicting BI-RADS categories (0–6) from Portuguese mammography radiology reports, developed for the [SPR 2026 AI Challenge](https://www.kaggle.com/competitions/spr-2026-mammography-report-classification) on Kaggle.

---

## Competition Overview

Organized by the **Radiology Society of São Paulo (SPR)** as part of Jornada Paulista de Radiologia (JPR) 2026, this challenge asked participants to create models that can predict the **BI-RADS Category** from the **findings section** of mammography reports — without access to the impression/conclusion section where the BI-RADS is explicitly stated.

| BI-RADS | Description | Typical Management |
|---------|-------------|-------------------|
| 0 | Incomplete — Need additional imaging | Recall for additional imaging |
| 1 | Negative | Routine screening |
| 2 | Benign finding(s) | Routine screening |
| 3 | Probably benign | Short-interval follow-up |
| 4 | Suspicious abnormality | Consider biopsy |
| 5 | Highly suggestive of malignancy | Appropriate action |
| 6 | Known biopsy-proven malignancy | Surgical/oncologic treatment |

**Evaluation Metric:** Macro F1-score across the 7 classes.

### Dataset

- **18,272** training reports (Portuguese, from multiple Brazilian institutions)
- Reports contain **indication** and **findings** sections only (impression/conclusion removed — it contains the target)
- De-identified patient data
- Test set (hidden) with similar structure

### Rules

- No manual labeling of the test set
- Final solution must be open-sourced (code + preprocessing + model weights or reproducible training)
- External data/models must be declared

---

## Key Challenges

### 1. Extreme Class Imbalance
The training data is heavily skewed toward BI-RADS 2 (benign, ~87% of samples). Rare classes like BI-RADS 5 (malignancy, 29 samples) and BI-RADS 6 (known cancer, 45 samples) require specialized handling.

### 2. Text in Portuguese — Limited Pretrained Models
Most medical NLP models are English-only. We evaluated and combined multiple Portuguese/multilingual transformers to find the best fit for Brazilian radiology language.

### 3. ~50% Duplicate Reports
Half the training data consists of duplicate report texts. Group-aware stratified CV and majority-vote label resolution were essential to prevent data leakage.

### 4. Negation and Clinical Nuance
Reports use complex negation patterns (e.g., "não se observam calcificações suspeitas" = no suspicious calcifications observed) that are critical for distinguishing BI-RADS 1 (negative) from BI-RADS 2 (benign findings).

### 5. Kaggle Environment Constraints
- 2× NVIDIA T4 GPUs (16GB each)
- No internet access during inference
- ~9 hour runtime limit
- All models and data must be pre-loaded as Kaggle datasets

---

## Winning Submissions

### Submission 1: Bi-RADs_v1 - v10_dual (Best Public LB)
```
Model:        EuroBERT-210m + mDeBERTa-v3-base ensemble
Folds:        3 of 5 (partial)
Epochs:       5 per model
Private LB:   0.81963
Public LB:    0.84209  ← best public score across all runs
```

### Submission 2: Bi-RADs_v1 - v14_eurobert-210m_f5xe5 (Best Private LB)
```
Model:        EuroBERT-210m only (full 5-fold CV)
Folds:        5
Epochs:       5
Private LB:   0.83135  ← highest private LB, secured 14th place
Public LB:    0.83233
```

**Final Standings:**
- **Public Leaderboard:** 41st / 371 teams
- **Private Leaderboard:** 14th / 371 teams (top 4%)

---

## Pipeline Architecture

The solution uses a **3-track ensemble** approach:

```
                   ┌──────────────────────────────────┐
                   │         Ensemble Blending         │
                   │   w_A=0.75 · w_B=0.20 · w_C=0.05 │
                   └──────────┬───────────────────────┘
                              │
          ┌───────────────────┼───────────────────┐
          │                   │                   │
    ┌─────▼─────┐      ┌─────▼─────┐      ┌─────▼─────┐
    │  Track A   │      │  Track B   │      │  Track C   │
    │Transformers│      │TF-IDF+LGBM │      │Clinical+LGBM│
    │  GPU · FP16│      │  CPU · Fast│      │  CPU · Fast│
    │  ~0.77 OOF │      │  ~0.72 OOF │      │  ~0.56 OOF │
    └────────────┘      └────────────┘      └────────────┘
```

### Track A — Transformer Fine-Tuning (Primary, GPU)

The main signal comes from fine-tuning Portuguese/multilingual transformer models:

| Model | Type | Size | OOF Macro F1 |
|-------|------|------|-------------|
| **EuroBERT-210m** | European BERT | ~840 MB | **0.7702** |
| Bertimbau-base | Portuguese BERT | ~440 MB | 0.7256 |
| mDeBERTa-v3-base | Multilingual DeBERTa | ~860 MB | 0.6289 |
| Bertimbau-large | Portuguese BERT | ~1.3 GB | 0.7049 |

**Training details:**
- Focal Loss (γ=2.0) with inverse-frequency class weights (capped at 50×)
- Mixed precision (fp16) with gradient scaling
- Linear warmup (10%) + linear decay scheduler
- Gradient checkpointing for large models
- DataParallel across 2× T4 GPUs
- Early stopping (patience=2) on validation Macro F1
- Max sequence length: 256 tokens

### Track B — TF-IDF + LightGBM (CPU Baseline)

A fast, robust baseline using:
- Word-level TF-IDF (1-3 grams, 30k features)
- Character-level TF-IDF (2-5 grams, 30k features)
- Concatenated with 36 clinical features from Track C
- LightGBM multiclass classifier with class weights
- 5-fold CV, early stopping

### Track C — Clinical Rule-Based Features + LightGBM

36 handcrafted Portuguese clinical features extracted via regex:
- Morphology descriptors (nódulo, massa, irregular, espiculado)
- Findings (calcificações, assimetria, distorção)
- Breast density patterns (ACR A-D)
- Negation patterns (critical for class 1 vs 2)
- Indication type (screening, follow-up, investigation)
- Laterality, prosthesis, BI-RADS label leakage detection

### Ensemble & Post-Processing

1. **Weighted blend** of 3 tracks: Track A (0.75) + Track B (0.20) + Track C (0.05)
2. **Per-class threshold tuning** — grid search over bias terms (-2.0 to +2.0) added to logits, optimizing OOF Macro F1
3. Thresholds learned from OOF are applied to test predictions

**OOF Performance:**
| Stage | Macro F1 |
|-------|----------|
| Track A (transformers) | 0.7702 |
| Track B (TF-IDF+LGB) | 0.7163 |
| Track C (Clinical+LGB) | 0.5605 |
| Ensemble (blended) | 0.7736 |
| Ensemble (threshold-tuned) | **0.7803** |

---

## How to Use

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended: 2× T4 or equivalent)
- Kaggle account (for competition data)

### Installation

```bash
git clone https://github.com/<your-username>/spr-2026-birads-classification.git
cd spr-2026-birads-classification
pip install -r requirements.txt
```

### Data Setup

1. Download competition data from [Kaggle SPR 2026](https://www.kaggle.com/competitions/spr-2026-mammography-report-classification/data)
2. Download pretrained models:

```python
# Download models to local 'to-Upload/' directory
python download_models.py
```

Supported models:
- `eurobert-210m` — [EuroBERT on HuggingFace](https://huggingface.co/utter-project/EuroBERT-210m)
- `bertimbau-base` — [neuralmind/bert-base-portuguese-cased](https://huggingface.co/neuralmind/bert-base-portuguese-cased)
- `bertimbau-large` — [neuralmind/bert-large-portuguese-cased](https://huggingface.co/neuralmind/bert-large-portuguese-cased)
- `mdeberta-v3-base` — [microsoft/mdeberta-v3-base](https://huggingface.co/microsoft/mdeberta-v3-base)

3. Place data in `DS/spr-2026-mammography-report-classification/`

### Quick Start (Local)

Open `bi-rads-v1_winning_solution.ipynb` and run all cells. The notebook auto-detects local vs. Kaggle environment via `CFG.IS_KAGGLE`.

**Configuration modes:**
```python
CFG.QUICK_TEST = True    # Fast: 1 model, 5 epochs, 5 folds (~3 hours)
CFG.SUBMISSION_MODE = False  # Set True to skip training, load saved predictions
CFG.SKIP_TRACK_A = False     # Set True for CPU-only (Track B + C)
```

### Full Kaggle Run

To reproduce the winning submission on Kaggle:

1. Upload pretrained model weights as a Kaggle Dataset
2. Upload the notebook as a Kaggle Notebook
3. Set `CFG.QUICK_TEST = False` and configure `CFG.FULL_MODELS`
4. Attach datasets: competition data + model weights dataset
5. Run — expected time: ~6–8 hours with 2× T4

---

## Repository Structure

```
├── README.md                              # This file
├── requirements.txt                       # Python dependencies
├── competition_and_rules.md               # Full competition description
├── bi-rads-v1_winning_solution.ipynb      # Primary notebook (full pipeline)
├── download_models.py                     # Script to download pretrained models
└── .gitignore
```

---

## Key Insights

1. **EuroBERT-210m is the best single model** for Portuguese mammography reports — outperforming Bertimbau, DeBERTa, and larger variants

2. **Multi-model ensembles provide significant gains** — combining EuroBERT-210m (0.77 OOF) with mDeBERTa-v3-base (0.63 OOF) added ~2 points to the LB despite mDeBERTa's weaker individual score

3. **Group-aware CV is essential** — without deduplication, ~50% duplicate reports cause severe data leakage and inflated CV scores

4. **Per-class threshold tuning** consistently adds +0.5 to +3.0 Macro F1 points over raw argmax predictions

5. **Focal Loss > Weighted Cross-Entropy** for this extreme imbalance setting

6. **Track B (TF-IDF + LightGBM) is a surprisingly strong baseline** at 0.72 OOF — fast, CPU-only, and provides diversity to the transformer ensemble

---

## References

- [ACR BI-RADS System](https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/BI-RADS)
- [SPR 2026 Competition Page](https://www.kaggle.com/competitions/spr-2026-mammography-report-classification)
- [EuroBERT](https://huggingface.co/utter-project/EuroBERT-210m)
- [BERTimbau](https://huggingface.co/neuralmind/bert-base-portuguese-cased)

## License

This solution is shared as open-source in compliance with the competition rules. See the competition page for data usage terms.

---

*Competition organized by Sociedade Paulista de Radiologia (SPR) for JPR 2026.*
