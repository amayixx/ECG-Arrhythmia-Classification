# ECG Arrhythmia Classification Project

## Team Members
* Amaia Santesteban Nedderhoff
* Pablo Cano Plasencia

## Project Overview
This project focuses on the automated analysis and classification of ECG signals using the **MIT-BIH Arrhythmia Database**. Our objective is to develop a robust machine learning pipeline in Python to detect and classify various cardiac arrhythmias. 

Beyond its primary focus, this project aims to establish a foundational framework for biosignal analysis. The methodologies implemented here—such as noise reduction, feature extraction, and pattern recognition—provide a baseline that could be extrapolated to other physiological signals, such as Electroencephalograms (EEG) or Electromyograms (EMG), in future medical AI applications.

## Technical Stack
* **Language:** Python
* **Environment:** VS Code + Virtual Environment (venv)
* **Key Libraries:** `wfdb`, `neurokit2`, `scikit-learn`, `pandas`, `scipy`, `matplotlib`

## Project Structure
* `data/raw/`: Original MIT-BIH recordings (excluded from version control).
* `src/`: Python scripts for automated data acquisition and preprocessing.
* `notebooks/`: Jupyter notebooks for Exploratory Data Analysis (EDA) and model training.
* `requirements.txt`: Project dependencies and library versions.

## Setup Instructions
### 1. Environment Configuration
Clone the repository and set up the virtual environment to ensure all dependencies are correctly isolated:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```
### 2. Automated Data Acquisition
To ensure reproducibility and handle the dataset size efficiently, we have developed a dedicated script to fetch the records directly from PhysioNet. Run the following command:
```bash
python src/download_data.py
```
Note: This script will download approximately 104 MB of data into the data/raw/ directory . These files are managed locally and are ignored by Git via .gitignore.

### Methodology

The project follows a standard advanced data analysis pipeline adapted for biomedical signals:
 1. **Data Acquisition**: Automated retrieval of PhysioNet records using requests and wfdb.
 2. **Preprocessing**: Signal denoising (bandpass filtering) and baseline wander removal.
 3. **Feature Extraction**: Detection of R-peaks and calculation of morphological/timing features (QRS complex analysis).
 4. **Classification**: Training Machine Learning models (e.g., Random Forest or SVM) to identify arrhythmia types.
 5. **Evaluation**: Performance assessment using Confusion Matrices, Accuracy, and F1-Scores.