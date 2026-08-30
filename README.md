# NeuroDecode

## Interpretable EEG-Based Brain-State Decoding

A compact research-oriented project investigating whether spectral features extracted from EEG can distinguish eyes-open and eyes-closed resting brain states across previously unseen subjects using machine learning.

### Research Question

Can interpretable spectral features extracted from EEG distinguish eyes-open and eyes-closed resting brain states across previously unseen subjects, and which EEG frequency bands and channels contribute most strongly to this classification?

### Dataset

EEG Motor Movement/Imagery Dataset (EEGMMIDB) from PhysioNet.

For this project, we use the baseline eyes-open and eyes-closed recordings.

### Methods

- EEG preprocessing
- Epoching
- Power Spectral Density (PSD)
- Welch's method
- Delta, theta, alpha and beta band-power features
- Relative band power
- Subject-wise cross-validation
- Logistic Regression
- Support Vector Machine
- Random Forest
- Feature/permutation importance

### Status

Project setup — dataset analysis to begin.

### Repository Structure

```text
data/          Dataset documentation
notebooks/     Exploratory and experimental notebooks
src/           Reusable Python modules
results/       Figures and evaluation metrics
report/        Research report
