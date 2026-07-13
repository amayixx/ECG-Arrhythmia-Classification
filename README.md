# ECG Arrhythmia Classification

**Authors:** Amaia Santesteban Nedderhoff · Pablo Cano Plasencia

---

### Declaration on the use of AI tools:

We hereby declare that, within the scope of this project, we have used the following AI-based tool:

- Claude (Anthropic), accessed via Claude Code

to a limited extent. The tool was used as a support for the following purposes:

1. **Code explanation and clarification of technical concepts** (libraries, methods, and ML terminology)
2. **Code readability, structure, and organisation suggestions**
3. **Project structure guidance and notebook ordering**
4. **Text drafting and language support in formal academic English**
5. **README and notebook formatting**

All AI-generated content was reviewed and validated before use. 

The model architecture decisions, data preprocessing pipeline, hyperparameter choices, result interpretation, and conclusions presented are the authors' own work.

---

## Project description

This project implements a complete automatic arrhythmia classification pipeline from ECG signals, using the **MIT-BIH Arrhythmia Database** (48 half-hour recordings, 360 Hz, two leads). The goal is to detect and characterise abnormal heartbeats following the clinical standard **AAMI EC57**, evaluated with the strictest inter-patient protocol in the literature.

Two signal representations are compared:

| Approach | Notebook | Model | Description |
|---|---|---|---|
| Scalogram (CWT) | `03` | ResNet18 + RR branch | Time-frequency image of each beat → pre-trained convolutional network |
| Raw 1D signal | `04` | ECGNet1D + RR branch | Direct 250-sample window → 1D-CNN trained from scratch |

Both models share exactly the same evaluation protocol, so their results are **directly comparable**.

---

## Notebook flow

The notebooks are designed to be read in order. Each one builds on the previous:

```
01_exploratory_data_analysis.ipynb
    │  Exploration of the MIT-BIH database: class distribution,
    │  signal morphology, per-record statistics.
    ▼
02_preprocessing_visualization.ipynb
    │  Visualisation of the preprocessing pipeline (filters, QRS detection).
    │  Includes a prototype MLP classifier with an INTRA-patient split
    │  (98.3% result — NOT comparable with notebooks 03/04, see warning).
    ▼
03_scalogram_modeling.ipynb
    │  Full pipeline: CWT scalogram → ResNet18 + RR features →
    │  two-stage pipeline (binary + 3-class) with INTER-patient split.
    ▼
04_1d_cnn_modeling.ipynb
       Same pipeline but with a 1D-CNN on the raw signal.
       Final comparison with the scalogram approach.
```

> **Important note:** The inter-patient split (DS1/DS2, de Chazal et al. 2004) used in notebooks 03 and 04 is **much more rigorous** than the random split used in notebook 02. The results from notebooks 03 and 04 are the main results of the project.

---

## AAMI EC57 classes

| Class | Name | Description | Frequency in MIT-BIH |
|---|---|---|---|
| **N** | Normal | Normal sinus beat | ~88% |
| **S** | Supraventricular | Supraventricular ectopic beat (near-normal QRS, premature rhythm) | ~2% |
| **V** | Ventricular | Ventricular ectopic beat (wide, aberrant QRS) | ~7% |
| **F** | Fusion | Fusion beat (N + V simultaneous) | ~1% |
| **Q** | Unknown | Paced / unclassifiable | <0.1% |

---

## Results

### Binary detection (Normal vs Arrhythmia) — DS2, inter-patient

| Model | Accuracy | Arrhythmia Se | Arrhythmia F1 |
|---|---|---|---|
| Scalogram + ResNet18 | 82.7% | 56.3% | 0.416 |
| **1D-CNN (threshold=0.95)** | **78.6%** | **75.3%** | **0.436** |

> Se = Sensitivity: % of real arrhythmias detected by the model. The 1D-CNN detects 20 percentage points more with a better F1.

### Arrhythmia type (N / V / S) — DS2, inter-patient

| Class | Scalogram Se | 1D-CNN Se | Scalogram F1 | 1D-CNN F1 |
|---|---|---|---|---|
| N (Normal) | 84.8% | **87.5%** | 0.896 | **0.930** |
| V (Ventricular) | 89.7% | **95.3%** | 0.552 | **0.597** |
| S (Supraventricular) | 7.2% | **19.8%** | 0.060 | **0.143** |

> The 1D-CNN wins on all classes. Class S remains the biggest challenge in both approaches (see Discussion in notebooks 03 and 04).

---

## Why the paper's 99.2% is not a valid target

Daydulo et al. (2023) — the source of the scalogram/CWT method — report 99.2% on a **different and easier task**: 3 recording-level classes (not beat-by-beat), with a random 80/20 intra-patient split on an artificially balanced test set. This project uses the standard inter-patient DS1/DS2 protocol (de Chazal et al., 2004), which is the reference benchmark for comparable beat classification systems in the literature. See the Discussion section in notebook 03 for more detail.

---

## Repository structure

```
ECG-Arrhythmia-Classification/
├── data/
│   ├── raw/               # MIT-BIH recordings (.atr/.dat/.hea) — excluded from git
│   └── processed/         # Scalogram PNG cache (~3 GB) + results*.json — excluded from git
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_preprocessing_visualization.ipynb
│   ├── 03_scalogram_modeling.ipynb
│   └── 04_1d_cnn_modeling.ipynb
├── src/
│   ├── download_data.py   # Automatic download from PhysioNet (~104 MB)
│   ├── preprocessing.py   # ECG filters + beat window extraction
│   ├── labels.py          # AAMI EC57 mapping, DS1/DS2 split, build_beat_dataset()
│   ├── scalogram.py       # CWT → RGB image + compute_rr_features()
│   ├── dataset.py         # PyTorch dataset for scalograms (ImageFolder + RR)
│   ├── dataset_1d.py      # PyTorch dataset for 1D signal (in-memory, no cache)
│   ├── models.py          # ResNetWithRR (ResNet18 + MLP branch for RR features)
│   ├── models_1d.py       # ECGNet1D (5 Conv1d blocks + MLP branch for RR features)
│   └── train.py           # Training loop, evaluate(), per_class_metrics()
└── requirements.txt
```

---

## Methodology

### 1. Data acquisition
See "Setup Instructions and usage" below.

`src/download_data.py` downloads all 48 MIT-BIH records directly from PhysioNet (~104 MB).

### 2. Signal preprocessing (`src/preprocessing.py`)
Filter chain following Isin & Ozdalili (2017):
- DC component removal (mean subtraction)
- Low-pass filter (moving average, 10-sample window)
- Butterworth high-pass filter (order 2, cutoff 0.5 Hz) — removes baseline wander
- Notch filter (60 Hz, Q=30) — removes power-line interference

### 3. Beat labelling (`src/labels.py`)
R-peak positions are taken directly from the MIT-BIH expert annotations (not re-detected). Each beat is labelled according to the AAMI EC57 standard (N/S/V/F/Q).

### 4. Inter-patient split (`src/labels.py`)
The split from de Chazal et al. (2004) is followed strictly:
- **DS1** (training + validation): 22 records
- **DS2** (test): 22 disjoint records — no patient appears in both sets

### 5. Beat window
Each beat is extracted as a window of **250 samples** centred on the R-peak (90 samples before + 160 after at 360 Hz ≈ 694 ms).

### 6. RR-interval features (`src/scalogram.py`)
Four normalised scalars per beat that capture the cardiac rhythm:
- `pre_rr_local` / `pre_rr_global`: previous RR interval normalised by local mean (±5-beat window) and global mean (per record)
- `post_rr_local` / `post_rr_global`: following RR interval, same normalisation

These features are the primary discriminator for class S (Wang et al., 2021).

### 7. Classification models

**Scalogram + ResNetWithRR** (`src/models.py`, notebook 03):
- The window is converted to a 224×224 RGB image via CWT (Morlet wavelet cmor1.5-1.0, 64 scales) and jet colormap
- Pre-trained ResNet18 (ImageNet) extracts a 512-dimensional embedding
- MLP branch processes the 4 RR features → 32 dimensions
- Concatenation → linear classifier

**ECGNet1D + RR** (`src/models_1d.py`, notebook 04):
- The raw window (250 samples) is normalised by per-window mean and standard deviation
- 5 Conv1d blocks → BN → ReLU → MaxPool (channels: 1→32→64→128→256→256) + GlobalAvgPool → 256 dimensions
- MLP branch processes the 4 RR features → 32 dimensions
- Concatenation → linear classifier

### 8. Training (`src/train.py`)
- Adam optimiser with `ReduceLROnPlateau` (factor=0.5, patience=3 epochs)
- `WeightedRandomSampler`: each batch is class-balanced via oversampling
- Class weights: square root of sklearn inverse-frequency weights, capped at ×10 maximum (prevents class Q with only 8 examples from dominating the loss)
- Best model selected by maximum validation accuracy

### 9. Evaluation (`src/train.py`)
- Evaluation on the full DS2 (without modifying the class distribution)
- Per-class metrics: Sensitivity (Se), Specificity (Sp), Precision (Pr), F1
- Post-training threshold optimisation for the Arrhythmia class (Stage 1) and the S class (Stage 2)
- Accelerator selected automatically: CUDA → Intel XPU → CPU

---

## Setup Instructions and usage

### 1. Prerequisites
- Python 3.10+
- GPU recommended (CUDA or Intel Xe) for training notebooks 03 and 04

### 2. Environment Configuration
Clone the repository and set up the virtual environment to ensure all dependencies are correctly isolated:


**Linux / macOS:**
```bash
python -m venv ECGvenv
source ECGvenv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv ECGvenv
.\ECGvenv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Automated Data Acquisition
To ensure reproducibility and handle the dataset size efficiently, we have developed a dedicated script to fetch the records directly from PhysioNet. Run the following command:

```bash
python src/download_data.py
```
Note: This script will download approximately 104 MB of data into the `data/raw/` directory. These files are managed locally and are ignored by Git via .gitignore.

### 4. Running the notebooks
Run in order: `01` → `02` → `03` → `04`.

> **Compute time warning:**
> - Notebook 03 generates a cache of ~100,000 scalogram PNG images (~3 GB in `data/processed/`) the first time it runs with `REBUILD_CACHE = True`. This takes **2–3 hours** on CPU or ~45 minutes on GPU. Subsequent runs with `REBUILD_CACHE = False` (default) reuse the existing cache.
> - Model training takes approximately **15–30 minutes** per notebook on GPU.

---

## References

1. **de Chazal, P. et al. (2004).** Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Transactions on Biomedical Engineering*, 51(7), 1196–1206.

2. **Daydulo, Y.D. et al. (2023).** Cardiac arrhythmia detection using deep learning approach and time frequency representation of ECG signals. *BioMedical Engineering OnLine*, 22(1). PMC10588016.

3. **Wang, T. et al. (2021).** ECG arrhythmia classification using a combination of residual and attentional mechanisms with a two-dimensional convolutional neural network. *Information Fusion*, 65, 174–183.

4. **Zhai, X. & Tin, C. (2018).** Automated ECG classification using dual heartbeat coupling based on convolutional neural network. *IEEE Access*, 6, 27465–27472.

5. **Hannun, A.Y. et al. (2019).** Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. *Nature Medicine*, 25, 65–69.

6. **Isin, A. & Ozdalili, S. (2017).** Cardiac arrhythmia detection using deep learning. *Procedia Computer Science*, 120, 268–275.
