# 🧠 NeuroDecode

## Interpretable EEG-Based Brain-State Decoding

NeuroDecode is a machine-learning project investigating whether spectral features extracted from EEG signals can distinguish **eyes-open and eyes-closed resting brain states across previously unseen subjects**.

The project combines EEG signal preprocessing, frequency-domain feature extraction, classical machine learning, subject-wise evaluation, and model interpretability in a reproducible pipeline.

> **Research demonstration only. This project is not intended for clinical diagnosis or medical decision-making.**

---

## 🔬 Research Question

> **Can spectral features extracted from EEG distinguish eyes-open and eyes-closed resting brain states across previously unseen subjects, and which EEG frequency bands and channels contribute most strongly to this classification?**

---

## 📊 Dataset

The project uses the **EEG Motor Movement/Imagery Dataset (EEGMMIDB)** from PhysioNet.

For this study, only the two baseline resting-state recordings were used:

- **R01:** Eyes Open
- **R02:** Eyes Closed

### Dataset Characteristics

- **109 subjects**
- **64 EEG channels**
- **160 Hz sampling rate**
- **EDF+ recordings**
- Approximately **61 seconds per recording**

Raw EEG recordings are **not included in this repository**. The provided download script retrieves the required R01/R02 recordings from PhysioNet.

---

## ⚙️ Methodology

<pre>
EEG Recording
     │
     ▼
1–40 Hz Bandpass Filtering
     │
     ▼
4-second Non-overlapping Epochs
     │
     ▼
Welch Power Spectral Density
     │
     ▼
Delta / Theta / Alpha / Beta Features
     │
     ▼
Absolute + Relative Band Power
     │
     ▼
496 Features per Epoch
     │
     ▼
Subject-wise Cross-Validation
     │
     ├── Logistic Regression
     ├── SVM (RBF)
     └── Random Forest
     │
     ▼
Performance Evaluation
     │
     ▼
Feature & Channel Importance Analysis
</pre>

### Preprocessing

- Bandpass filtering: **1–40 Hz**
- Epoch duration: **4 seconds**
- Non-overlapping epochs
- 64-channel EEG recordings
- **Fp1 and Fp2 were excluded from primary feature extraction** because exploratory signal-quality checks showed unusually large peak-to-peak amplitudes in these channels.

### Feature Extraction

For each EEG channel and epoch, spectral features were calculated using **Welch's method**.

The following frequency bands were analyzed:

| Band | Frequency Range |
|---|---:|
| Delta | 1–4 Hz |
| Theta | 4–8 Hz |
| Alpha | 8–13 Hz |
| Beta | 13–30 Hz |

Both **absolute band power** and **relative band power** were extracted.

This produced **496 spectral features per epoch** from 62 channels.

---

## 🧪 Experimental Setup

The final feature dataset contains:

- **3,270 EEG epochs**
- **109 subjects**
- **1,635 eyes-open epochs**
- **1,635 eyes-closed epochs**
- **496 features per epoch**

### Subject-wise Evaluation

To evaluate generalization to previously unseen subjects, the project uses **5-fold Stratified Group K-Fold cross-validation**, with subject ID used as the grouping variable.

This ensures that epochs from the same subject never appear in both the training and validation sets.

This is particularly important for EEG classification because randomly splitting individual epochs could allow subject-specific patterns to appear in both training and validation data.

### Models

Three classical machine-learning models were evaluated:

1. Logistic Regression
2. Support Vector Machine with RBF kernel
3. Random Forest

Feature scaling was performed within the model pipeline for models that require it.

---

## 📈 Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 77.45% ± 1.88% | 79.24% | 74.83% | 76.79% |
| SVM (RBF) | 79.36% ± 3.70% | 80.41% | 77.82% | 78.96% |
| **Random Forest** | **79.82% ± 2.83%** | **81.69%** | 77.06% | **78.99%** |

Random Forest achieved the highest mean accuracy and precision, while its F1 score was essentially tied with the SVM.

The reported accuracy values are based on **subject-wise cross-validation**, rather than a random epoch-level train/test split.

---

## 🧩 Confusion Matrix

The Random Forest out-of-fold predictions produced:

| | Predicted Eyes Open | Predicted Eyes Closed |
|---|---:|---:|
| **Actual Eyes Open** | 1,351 | 284 |
| **Actual Eyes Closed** | 377 | 1,258 |

Overall out-of-fold accuracy:

**79.79%**

---

## 🧠 Interpretability

Random Forest feature importance was calculated independently within each cross-validation fold and then averaged.

### Frequency-Band Importance

The summed feature importance by frequency band was:

| Frequency Band | Relative Model Importance |
|---|---:|
| **Alpha** | **52.12%** |
| Beta | 17.47% |
| Delta | 17.23% |
| Theta | 13.18% |

Alpha-band spectral features were particularly informative for the classifier in this dataset.

### Important EEG Channels

Posterior channels including **Po8, O1, O2, and Oz** were among the most informative channels according to the aggregated Random Forest feature importance.

These results describe **model feature importance**, not causal biological effects.

---

## 🖥️ Streamlit Demo

NeuroDecode includes an interactive Streamlit application that allows users to upload an EEG EDF recording and run the trained model.

The application:

1. Loads the uploaded EEG recording
2. Displays recording information
3. Applies preprocessing
4. Creates 4-second epochs
5. Extracts spectral features
6. Predicts the brain state for each epoch
7. Produces an overall prediction
8. Displays model probabilities
9. Visualizes posterior EEG spectral characteristics

### Example: Eyes Open

<p align="center">
  <img src="assets/demo_eyes_open.png" width="90%">
</p>

### Example: Eyes Closed

<p align="center">
  <img src="assets/demo_eyes_closed.png" width="90%">
</p>

These screenshots show example application outputs for baseline eyes-open and eyes-closed recordings.

---

## 📁 Repository Structure

<pre>
NeuroDecode/
│
├── app/
│   └── streamlit_app.py
│
├── assets/
│   ├── demo_eyes_open.png
│   └── demo_eyes_closed.png
│
├── data/
│   └── README.md
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing_features.ipynb
│   └── 03_modeling_analysis.ipynb
│
├── results/
│   ├── eeg_features.csv
│   ├── feature_columns.json
│   └── neurodecode_rf.joblib
│
├── src/
│   ├── features.py
│   └── preprocessing.py
│
├── download_eeg.py
├── requirements.txt
├── LICENSE
└── README.md
</pre>

---

## 🚀 Running the Project

### 1. Clone the repository

    git clone https://github.com/nakshatraganga12/NeuroDecode.git
    cd NeuroDecode

### 2. Create and activate a virtual environment

    python -m venv .venv
    source .venv/bin/activate

### 3. Install dependencies

    pip install -r requirements.txt

### 4. Download the EEG recordings

    python download_eeg.py

The script downloads the R01 and R02 baseline recordings for all 109 subjects into:

    data/raw/

### 5. Run the Streamlit application

    python -m streamlit run app/streamlit_app.py

---

## ⚠️ Limitations

- The study focuses only on eyes-open vs. eyes-closed resting-state classification.
- Only classical machine-learning models were evaluated.
- No clinical interpretation is intended.
- EEG feature importance should not be interpreted as biological causation.
- Fp1 and Fp2 were excluded from the primary feature extraction based on project-specific signal-quality checks.
- The model was evaluated using recordings from the same dataset used for development; external-dataset validation was not performed.

---

## 📚 Dataset & Attribution

EEG data are provided by the **PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB)**.

Dataset DOI:

`10.13026/C28G6P`

The dataset is distributed under the **Open Data Commons Attribution License v1.0**.

Please refer to the original dataset documentation and license when using the EEG recordings.

---

## 🛠️ Technologies

- Python
- MNE-Python
- NumPy
- Pandas
- SciPy
- scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Jupyter

---

## 👩‍💻 Project

**NeuroDecode — Interpretable EEG-Based Brain-State Decoding**

A compact ML project exploring EEG signal processing, spectral feature extraction, subject-independent evaluation, and interpretable brain-state classification.
