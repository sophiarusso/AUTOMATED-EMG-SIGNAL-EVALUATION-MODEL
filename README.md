# Automatic EMG Signal Classification Using 1D CNN

This project implements an automatic classification system for Electromyography (EMG) signals to distinguish between three classes: healthy, myopathy, and neuropathy. The system is based on a one-dimensional Convolutional Neural Network (1D CNN) and is designed with patient-independent evaluation using Group K-Fold Cross Validation.

The project is developed as part of a Programming Languages course project and follows a full machine learning pipeline, including signal preprocessing, window-based modeling, deep learning training, and patient-level aggregation.

---

## 1. Project Objectives

- Build an automatic EMG signal classification system using deep learning.
- Apply proper preprocessing techniques to noisy EMG signals.
- Avoid data leakage by using patient-wise cross validation.
- Compare performance at window-level and patient-level.
- Provide a reproducible and well-structured research-oriented codebase.

---

## 2. Dataset Structure

The raw EMG data should be organized as follows:

data/
└── raw/
├── patient_001/
│ ├── EMG_001.asc
│ ├── EMG_002.asc
├── patient_002/
│ ├── EMG_003.asc
│ └── ...


Each EMG file corresponds to a single recording and is associated with:
- a patient ID
- a class label (healthy / myopathy / neuropathy)

Metadata (paths, labels, patient IDs) are indexed automatically before training.

---

## 3. Project Structure

Auto_classification_project/
├── data/
│ └── raw/ # Raw EMG data
├── src/
│ ├── dataset.py # Window-based PyTorch dataset
│ ├── preprocess.py # Signal preprocessing and windowing
│ ├── model.py # 1D CNN architecture
│ ├── train.py # GroupKFold training and evaluation
│ └── dataset_index.py # Build dataset index from raw data
├── outputs/
│ ├── models/ # Saved models for each fold
│ └── reports/ # Evaluation reports and figures
├── run_train.py # Main training entry point
├── requirements.txt # Python dependencies
├── README.md # Project documentation
└── .gitignore

---

## 4. Environment Setup

### 4.1. Create and activate virtual environment (Windows)

powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

### 4.2. Install dependencies

pip install -r requirements.txt

---

## 5. How to Run Training

From the project root directory:
powershell
python run_train.py

The training script will:
- Build the dataset index
- Perform Group K-Fold Cross Validation
- Train a 1D CNN model for each fold
- Save the best model and evaluation results

---

## 6. Outputs

After training, the following outputs are generated:

outputs/
 ├── models/
 │   └── fold_1/
 │       ├── best.pt
 │       ├── history.json
 │       └── report.json
 └── reports/
     ├── cv_summary.json
     ├── mean_confusion_matrix.npy
     └── mean_confusion_matrix.png


Evaluation metrics include:
- Accuracy
- Macro-F1 score
- Confusion matrix (window-level and patient-level)

---

## 7. Evaluation Strategy

- Window-level classification using fixed-length overlapping windows
- Patient-level aggregation by averaging predicted probabilities across windows
- Group K-Fold Cross Validation to ensure patient-independent evaluation

---

## 8. Technologies Used

- Python 3.12
- PyTorch
- NumPy, Pandas
- Scikit-learn
- Matplotlib
- TQDM

---

## 9. Notes

- The project is designed for CPU execution by default
- GPU acceleration is automatically used if CUDA is available
- All experiments are reproducible using a fixed random seed
- This project is developed for academic and educational purposes only

---








