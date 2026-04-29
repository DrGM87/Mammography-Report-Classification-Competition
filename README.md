<p align="center">
  <img src="https://img.shields.io/badge/Kaggle-SPR_2026-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Kaggle SPR 2026">
  <img src="https://img.shields.io/badge/Task-NLP_Multiclass-6366f1?style=for-the-badge" alt="NLP Multiclass">
  <img src="https://img.shields.io/badge/Language-Portuguese-009933?style=for-the-badge" alt="Portuguese">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Private_LB-0.83135-ef4444?style=for-the-badge&labelColor=1f2937" alt="Private LB">
  <img src="https://img.shields.io/badge/Public_LB-0.84209-f59e0b?style=for-the-badge&labelColor=1f2937" alt="Public LB">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rank-14th_/371_🥈_Private-gold?style=for-the-badge&logo=leaderboard&logoColor=white&labelColor=1f2937&color=fbbf24" alt="Private Rank 14">
  <img src="https://img.shields.io/badge/Rank-41st_/371_Public-silver?style=for-the-badge&logo=leaderboard&logoColor=white&labelColor=1f2937&color=94a3b8" alt="Public Rank 41">
  <img src="https://img.shields.io/badge/Top-4%25-10b981?style=for-the-badge&labelColor=1f2937" alt="Top 4%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Framework-PyTorch_+_Transformers-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Models-EuroBERT_·_mDeBERTa_·_BERTimbau-8b5cf6?style=flat-square" alt="Models">
  <img src="https://img.shields.io/badge/GPU-2×_NVIDIA_T4-76b900?style=flat-square&logo=nvidia&logoColor=white" alt="GPU">
  <img src="https://img.shields.io/badge/Python-3.10+-306998?style=flat-square&logo=python&logoColor=white" alt="Python">
</p>

<br>

<h1 align="center">🏥 SPR 2026 · Mammography Report BI-RADS Classification</h1>

<p align="center">
  <i>Predicting BI-RADS categories from Portuguese mammography reports using<br>
  a multi-track ensemble of transformers, TF-IDF, and clinical feature extraction</i>
</p>

---

## 📋 Table of Contents

- [🏆 Competition Overview](#-competition-overview)
- [📊 BI-RADS Categories](#-bi-rads-categories)
- [🧗 Key Challenges](#-key-challenges)
- [🏅 Results & Leaderboard](#-results--leaderboard)
- [🗂️ Submissions Breakdown](#-submissions-breakdown)
- [🧠 Pipeline Architecture](#-pipeline-architecture)
- [📈 OOF Performance](#-oof-performance)
- [🚀 How to Use](#-how-to-use)
- [📁 Repository Structure](#-repository-structure)
- [💡 Key Insights](#-key-insights)
- [🙏 Acknowledgments](#-acknowledgments)

---

## 🏆 Competition Overview

> Hosted by **[SPR](https://www.spr.org.br/)** (Sociedade Paulista de Radiologia) for **[JPR 2026](https://jornalpaulista.com.br/)**, the largest radiology congress in Latin America.

**The task:** Predict the **BI-RADS Category** (0–6) from the **findings section** of mammography radiology reports — without ever seeing the impression/conclusion where the answer lives.

| Key Info | |
|----------|------|
| 📌 **Platform** | [Kaggle](https://www.kaggle.com/competitions/spr-2026-mammography-report-classification) |
| 📅 **Timeline** | Feb – Apr 2026 |
| 📊 **Metric** | Macro F1-score (7 classes) |
| 👥 **Participants** | 371 teams worldwide |
| 🔒 **Constraints** | No internet, 2× T4 GPU max, 9h runtime |
| 📜 **Rules** | Open-source solution required · No manual labeling |

### 📁 Dataset at a Glance

| Split | Samples | Features |
|-------|---------|----------|
| 🟢 Train | 18,272 | ID, report text (indication + findings), target |
| 🔵 Test | Hidden | ID, report text (indication + findings only) |

> ⚠️ **Note:** All data is **de-identified** (Brazilian institutions). Do not attempt re-identification.

---

## 📊 BI-RADS Categories

The **Breast Imaging Reporting and Data System** (BI-RADS) standardizes mammography assessment into 7 categories:

<table>
  <tr>
    <th align="center">Category</th>
    <th align="center">Label</th>
    <th>Description</th>
    <th align="center">Train Count</th>
    <th align="center">%</th>
    <th>Clinical Management</th>
  </tr>
  <tr>
    <td align="center"><b>0</b></td>
    <td align="center">🟡</td>
    <td>Incomplete — Needs additional imaging</td>
    <td align="center">610</td>
    <td align="center">3.3%</td>
    <td>Recall for additional views</td>
  </tr>
  <tr>
    <td align="center"><b>1</b></td>
    <td align="center">🟢</td>
    <td>Negative</td>
    <td align="center">693</td>
    <td align="center">3.8%</td>
    <td>Routine screening</td>
  </tr>
  <tr>
    <td align="center"><b>2</b></td>
    <td align="center">🟢</td>
    <td>Benign finding(s)</td>
    <td align="center"><b>15,968</b></td>
    <td align="center"><b>87.4%</b></td>
    <td>Routine screening</td>
  </tr>
  <tr>
    <td align="center"><b>3</b></td>
    <td align="center">🟡</td>
    <td>Probably benign</td>
    <td align="center">713</td>
    <td align="center">3.9%</td>
    <td>Short-interval follow-up (6 months)</td>
  </tr>
  <tr>
    <td align="center"><b>4</b></td>
    <td align="center">🟠</td>
    <td>Suspicious abnormality</td>
    <td align="center">214</td>
    <td align="center">1.2%</td>
    <td>Consider biopsy</td>
  </tr>
  <tr>
    <td align="center"><b>5</b></td>
    <td align="center">🔴</td>
    <td>Highly suggestive of malignancy</td>
    <td align="center"><b>29</b></td>
    <td align="center"><b>0.2%</b></td>
    <td>Biopsy / appropriate action</td>
  </tr>
  <tr>
    <td align="center"><b>6</b></td>
    <td align="center">🔴</td>
    <td>Known biopsy-proven malignancy</td>
    <td align="center"><b>45</b></td>
    <td align="center"><b>0.2%</b></td>
    <td>Surgical / oncologic treatment</td>
  </tr>
</table>

> 🔥 **Imbalance alert:** Classes 5 and 6 combined have **only 74 samples** (< 0.5% of data)

---

## 🧗 Key Challenges

<blockquote>
<h3>⚡ 1. Extreme Class Imbalance</h3>
<p>BI-RADS 2 dominates <b>87.4%</b> of the training data. Classes 5 (29 samples) and 6 (45 samples) are dangerously rare. Straightforward training collapses to predicting class 2 for everything.</p>

<h3>🇧🇷 2. Portuguese Language — Limited Pretrained Models</h3>
<p>Most medical NLP models are English-only. Finding Portuguese/multilingual transformers that understand Brazilian radiology terminology required extensive benchmarking of EuroBERT, BERTimbau, mDeBERTa, and Albertina variants.</p>

<h3>📋 3. ~50% Duplicate Reports</h3>
<p>Half the training data consists of exact duplicate texts. Without <b>group-aware stratified CV</b>, identical reports leak across train/val folds, producing inflated validation scores that don't generalize.</p>

<h3>🔍 4. Negation & Clinical Nuance</h3>
<p>Portuguese negation patterns are subtle: <i>"não se observam calcificações suspeitas"</i> (no suspicious calcifications) must be distinguished from <i>"calcificações suspeitas"</i> (suspicious calcifications). Misreading negations is the difference between BI-RADS 1 (negative) and BI-RADS 4+ (suspicious).</p>

<h3>⏱️ 5. Kaggle Environment Constraints</h3>
<p>9-hour hard limit, no internet, 2× T4 GPUs (32 GB VRAM total). Every design decision — model size, batch size, gradient accumulation, mixed precision — had to respect these hard constraints.</p>
</blockquote>

---

## 🏅 Results & Leaderboard

<div align="center">

| Stage | Rank | Score | Teams | Percentile |
|:-----:|:----:|:-----:|:-----:|:----------:|
| 📢 **Public LB** | 41st | **0.84209** | 371 | Top 11% |
| 🔒 **Private LB** | **14th** 🥈 | **0.83135** | 371 | **Top 3.8%** |

</div>

```
Leaderboard Progression:
Week 1  ████░░░░░░  41st / 371
Week 2  ██████░░░░  35th / 371
Week 3  ████████░░  28th / 371
Final   █████████░  14th / 371  ← climbed +27 spots in private eval!
```

---

## 🗂️ Submissions Breakdown

<details open>
<summary><b>🥇 Bi-RADs_v1 · v10_dual</b> — Best Public LB</summary>

| Metric | Value |
|--------|-------|
| 🤖 Models | **EuroBERT-210m** + **mDeBERTa-v3-base** ensemble |
| 📐 Folds | 3 of 5 (partial) |
| 🔄 Epochs | 5 per model |
| 🎯 **Public LB** | **0.84209** |
| 🔒 **Private LB** | 0.81963 |
| 🕐 Runtime | ~5.9 hours |

> **Why it worked:** Two architecturally different models capture complementary signal. mDeBERTa alone scores only 0.63 OOF but its diverse predictions provide a massive ensemble boost.

</details>

<details open>
<summary><b>🥈 Bi-RADs_v1 · v14_eurobert-210m_f5xe5</b> — Best Private LB (FINAL)</summary>

| Metric | Value |
|--------|-------|
| 🤖 Models | **EuroBERT-210m** only (full CV) |
| 📐 Folds | **5 of 5** (full) |
| 🔄 Epochs | 5 per fold |
| 🎯 Public LB | 0.83233 |
| 🔒 **Private LB** | **0.83135** 🏅 |
| 🕐 Runtime | ~2.9 hours |

> **Why it won:** Full 5-fold CV provides more stable predictions that generalize better to unseen data. Simpler ensemble (single model + Track B + Track C) proved more robust.

</details>

---

## 🧠 Pipeline Architecture

```
                        ┌──────────────────────────────────────┐
                        │         🎯 ENSEMBLE BLENDING          │
                        │    wₐ=75%  ·  w_b=20%  ·  w_c=5%     │
                        │         + per-class threshold         │
                        └────────────────┬─────────────────────┘
                                         │
            ┌────────────────────────────┼────────────────────────────┐
            │                            │                            │
    ┌───────▼────────┐          ┌───────▼────────┐          ┌───────▼────────┐
    │   🔵 TRACK A    │          │   🟢 TRACK B    │          │   🟡 TRACK C    │
    │  Transformers   │          │  TF-IDF + LGBM  │          │ Clinical + LGBM │
    │                 │          │                 │          │                 │
    │  GPU · fp16     │          │  CPU · ~2 min   │          │  CPU · ~1 min   │
    │  ~3 hours/fold  │          │  · Macro F1 ·   │          │  · Macro F1 ·   │
    │                 │          │     0.7163      │          │     0.5605      │
    ├─────────────────┤          ├─────────────────┤          ├─────────────────┤
    │                 │          │                 │          │                 │
    │ EuroBERT-210m ⭐ │          │ Word TF-IDF     │          │ 36 Regex        │
    │ BERTimbau-base   │         │ (1–3 grams)     │          │ Clinical        │
    │ mDeBERTa-v3-base │          │                 │          │ Features        │
    │ BERTimbau-large  │         │ Char TF-IDF     │          │                 │
    │                 │          │ (2–5 grams)     │          │  · Morphology   │
    │                 │          │                 │          │  · Density      │
    │  · Focal Loss   │          │ 30k + 30k       │          │  · Negations    │
    │  · Class Weights │         │ features        │          │  · Laterality   │
    │  · Warmup+Decay │          │                 │          │                 │
    │  · Grad Checkpt │          │ + Clinical      │          │                 │
    │                 │          │   Features      │          │                 │
    └─────────────────┘          └─────────────────┘          └─────────────────┘
```

### 🔵 Track A — Transformers _(Primary Signal)_

Seven Portuguese/multilingual transformer models evaluated:

| Model | Params | OOF F1 | Speed | Status |
|-------|--------|--------|-------|--------|
| 🇪🇺 **EuroBERT-210m** | 210M | **0.7702** | ⚡ Fast | ⭐ Best performer |
| 🇧🇷 BERTimbau-base | 110M | 0.7256 | ⚡ Fast | ✅ Solid |
| 🌐 mDeBERTa-v3-base | 280M | 0.6289 | 🐢 Slow | 🔀 Ensemble diversity |
| 🇧🇷 BERTimbau-large | 330M | 0.7049 | 🐢 Slow | ❌ Not worth cost |
| 🇧🇷 Albertina-900M | 900M | — | 🐌 V.Slow | ❌ OOM on T4 |
| 🇪🇺 EuroBERT-610m | 610M | — | 🐢 Slow | ❌ OOM / unstable |
| 🏥 MedialBERTina-900M | 900M | — | 🐌 V.Slow | ❌ OOM on T4 |

**Training Recipe:**
- `FocalLoss(γ=2.0)` with inverse-frequency class weights (capped at 50×)
- `AdamW(lr=2e-5)` + linear warmup (10%) + linear decay
- Mixed precision (fp16) + `GradScaler`
- Gradient checkpointing (saves ~60% VRAM)
- `DataParallel` across 2× T4
- Early stopping (patience=2) on val Macro F1
- `max_seq_len=256` (reports are short)

### 🟢 Track B — TF-IDF + LightGBM _(Fast Baseline)_

- Word-level TF-IDF: 1–3 grams, 30k features
- Character-level TF-IDF: 2–5 grams, 30k features
- Concatenated with 36 clinical features from Track C
- LightGBM multiclass with class weights
- 5-fold CV, early stopping at 50 rounds

### 🟡 Track C — Clinical Regex Features + LightGBM _(Auxiliary)_

36 handcrafted Portuguese clinical features extracted via regex:

| Category | Features |
|----------|----------|
| 🔬 **Morphology** | nódulo, massa, irregular, espiculado, pleomórficas, heterogêneo |
| 🔍 **Findings** | calcificações (benign/suspicious), assimetria, distorção, retração |
| 🩻 **Breast Density** | ACR A (fatty), B (fibroglandular), C (heterogeneous), D (dense) |
| ❌ **Negation** | `"não se observa"`, `"ausência de"`, `"sem evidência"` |
| 📋 **Indication** | rastreamento (screening), controle (follow-up), investigação |
| 📍 **Laterality** | direita, esquerda, bilateral |
| 💉 **Implants** | prótese, implante |
| 📏 **Measurements** | lesion size in mm/cm |

### ⚖️ Ensemble & Threshold Tuning

1. **Weighted blend:** Track A (75%) + Track B (20%) + Track C (5%)
2. **Per-class threshold optimization:** Grid search over bias terms added to logits (−2.0 to +2.0), maximizing OOF Macro F1
3. Thresholds learned from OOF → applied to test predictions

---

## 📈 OOF Performance

<div align="center">

| Stage | Macro F1 | Gain |
|-------|:--------:|:----:|
| Track A (EuroBERT-210m) | 0.7702 | — |
| Track B (TF-IDF + LGBM) | 0.7163 | — |
| Track C (Clinical + LGBM) | 0.5605 | — |
| **Ensemble (blended)** | **0.7736** | +0.0034 |
| **Ensemble (threshold tuned)** | **0.7803** 🏁 | **+0.0067** |

</div>

<details>
<summary>📊 Per-Class F1 Breakdown (tuned ensemble)</summary>

| Class | Precision | Recall | F1-Score | Support |
|:-----:|:---------:|:------:|:--------:|:-------:|
| 0 | 0.7770 | 0.8609 | **0.8168** | 611 |
| 1 | 0.9724 | 0.9571 | **0.9647** | 700 |
| 2 | 0.9858 | 0.9811 | **0.9834** | 15,961 |
| 3 | 0.5954 | 0.6573 | **0.6248** | 712 |
| 4 | 0.7711 | 0.5981 | **0.6737** | 214 |
| 5 | 0.5926 | 0.5517 | **0.5714** | 29 |
| 6 | 0.8571 | 0.8000 | **0.8276** | 45 |
| | | | | |
| **Overall** | | | **0.7803** | 18,272 |

</details>

---

## 🚀 How to Use

### 📦 Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended: 2× T4 / 32 GB VRAM)
- [Kaggle account](https://kaggle.com) for competition data access

### ⚡ Quick Install

```bash
git clone https://github.com/<your-username>/spr-2026-birads-classification.git
cd spr-2026-birads-classification
pip install -r requirements.txt
```

### 📥 Download Pretrained Models

```bash
python download_models.py
```

This downloads the following models to `to-Upload/`:

| Model | HuggingFace Repo |
|-------|-----------------|
| `eurobert-210m` | `utter-project/EuroBERT-210m` |
| `bertimbau-base` | `neuralmind/bert-base-portuguese-cased` |
| `bertimbau-large` | `neuralmind/bert-large-portuguese-cased` |
| `mdeberta-v3-base` | `microsoft/mdeberta-v3-base` |

### 📂 Data Setup

Place competition data in: `DS/spr-2026-mammography-report-classification/`

```
DS/spr-2026-mammography-report-classification/
├── train.csv
├── test.csv
└── sample_submission.csv
```

### ▶️ Run Locally

Open the notebook and run all cells:

```bash
jupyter notebook bi-rads-v1_winning_solution.ipynb
```

The notebook auto-detects local vs. Kaggle via `CFG.IS_KAGGLE`.

```python
# Configuration modes
CFG.QUICK_TEST = True       # Fast: 1 model, 5 epochs, 5 folds (~3 hours)
CFG.SUBMISSION_MODE = False # Set True to skip training, load saved predictions
CFG.SKIP_TRACK_A = False    # Set True for CPU-only (Track B + C)
```

### ☁️ Run on Kaggle

1. Upload pretrained model weights as a **Kaggle Dataset**
2. Upload the notebook as a **Kaggle Notebook**
3. Attach both datasets (competition data + model weights)
4. Set `CFG.QUICK_TEST = False` and run

> ⏱️ Expected runtime: **~6–8 hours** with 2× T4 GPU (full run, all models)

---

## 📁 Repository Structure

```
spr-2026-birads-classification/
│
├── 📄 README.md                              # You are here
├── 📜 requirements.txt                       # Python dependencies
├── 📄 competition_and_rules.md               # Full competition rules & description
├── 📓 bi-rads-v1_winning_solution.ipynb      # Primary notebook (full pipeline)
├── 🐍 download_models.py                     # Script to download pretrained models
└── ⚙️ .gitignore                             # Excludes data, models, artifacts
```

---

## 💡 Key Insights

<blockquote>

<h3>🥇 EuroBERT-210m is the undisputed best single model</h3>
<p>Despite being only 210M parameters, EuroBERT outperformed BERTimbau-large (330M), mDeBERTa (280M), and every other model on Portuguese mammography text. European multilingual pretraining hits the sweet spot.</p>

<h3>🔗 Ensemble diversity > individual performance</h3>
<p>mDeBERTa-v3-base alone scores only <b>0.63 OOF</b> — far worse than BERTimbau-base (0.73). Yet adding it to EuroBERT boosted the ensemble by <b>+0.014 LB</b>. <i>Different architectures make different mistakes, and that's the point.</i></p>

<h3>📋 Group-aware CV is mandatory</h3>
<p>Without deduplication, ~50% duplicate reports cause severe data leakage. Group-aware folds (assigning all copies of a report to the same fold) is essential for honest validation.</p>

<h3>⚖️ Threshold tuning punches above its weight</h3>
<p>Per-class threshold optimization consistently adds <b>+0.5 to +3.0 Macro F1 points</b> over raw argmax predictions — almost free performance from a simple grid search.</p>

<h3>🔥 Focal Loss handles extreme imbalance</h3>
<p>Focal Loss (γ=2.0) with capped inverse-frequency weights outperformed standard weighted Cross-Entropy. It forces the model to focus on hard, misclassified examples — exactly the rare classes we need.</p>

<h3>🟢 TF-IDF + LightGBM is a deadly simple baseline</h3>
<p>Scoring <b>0.72 OOF</b> in under 2 minutes on CPU, this baseline alone would rank in the top 40%. Fast, interpretable, and provides diversity to the transformer ensemble.</p>

</blockquote>

---

## 🙏 Acknowledgments

- 🏥 **SPR** (Sociedade Paulista de Radiologia) for organizing the challenge
- 📊 **Kaggle** for hosting the competition
- 🤗 **HuggingFace** community for pretrained models
- 🇧🇷 **Brazilian institutions** that contributed de-identified mammography reports

| Resource | Link |
|----------|------|
| 🏥 ACR BI-RADS System | [acr.org](https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/BI-RADS) |
| 🇪🇺 EuroBERT | [utter-project/EuroBERT-210m](https://huggingface.co/utter-project/EuroBERT-210m) |
| 🇧🇷 BERTimbau | [neuralmind/bert-base-portuguese-cased](https://huggingface.co/neuralmind/bert-base-portuguese-cased) |
| 🌐 mDeBERTa | [microsoft/mdeberta-v3-base](https://huggingface.co/microsoft/mdeberta-v3-base) |
| 🏆 Competition | [Kaggle SPR 2026](https://www.kaggle.com/competitions/spr-2026-mammography-report-classification) |

---

<p align="center">
  <sub>📜 This solution is open-sourced in compliance with SPR 2026 competition rules.</sub><br>
  <sub>🔒 Data is de-identified. Do not attempt re-identification.</sub><br>
  <br>
  <i>Competition organized by Sociedade Paulista de Radiologia for JPR 2026</i>
</p>
