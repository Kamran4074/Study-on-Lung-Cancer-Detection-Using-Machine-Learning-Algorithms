# LungGuard-AI: Multi-Feature Lung Cancer Risk Prediction Using Machine Learning

A machine learning research project investigating lung cancer risk assessment using 23 non-invasive clinical and lifestyle factors.

---

## Overview

LungGuard-AI is an ongoing research study exploring the use of logistic regression to predict lung cancer risk from patient clinical data. The system is being developed to provide an accessible, cost-effective screening tool that can be deployed without specialized medical equipment.

**Preliminary Results:**
- Accuracy: 90.4%
- AUC-ROC: 0.94
- Sensitivity: 85.7%
- Specificity: 96.7%

---

## Project Structure

```
LungGuard-AI/
├── predict.py          # Core prediction logic and model training
├── run_notebook.py     # Script to run the Jupyter notebook
├── code.ipynb          # Main research notebook
├── dataset.csv         # Patient dataset (3,000 records, 23 features)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore          # Git ignore rules
└── README.md           # Project documentation
```

---

## Key Features

- Analyzes **23 clinical and lifestyle features** for risk prediction
- Identifies **5 critical risk factors**: Age, Smoking Years, Coughing, Shortness of Breath, Chest Pain
- Logistic Regression model with optimized hyperparameters
- Cross-validation for robust performance evaluation
- Accessible deployment — runs on standard hardware, no specialized equipment needed

---

## Setup and Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/LungGuard-AI.git
cd LungGuard-AI
```

### 2. Create a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
```bash
cp .env.example .env
```
Edit `.env` as needed.

---

## Usage

### Step 1 — Run the analysis and model training
```bash
python run_notebook.py
```
This loads the dataset, trains the logistic regression model, prints the confusion matrix, and shows the final accuracy (90.4%).

### Step 2 — Run the interactive prediction
```bash
python predict.py
```
This asks you 23 questions about a patient (age, smoking history, symptoms, etc.) and outputs either `HIGH RISK` or `LOW RISK` with a cancer probability percentage.

> If your virtual environment is not activated, use the full path:
> ```bash
> # Windows
> .venv\Scripts\python.exe run_notebook.py
> .venv\Scripts\python.exe predict.py
>
> # macOS/Linux
> .venv/bin/python run_notebook.py
> .venv/bin/python predict.py
> ```

### Open notebook directly
```bash
jupyter notebook code.ipynb
```

---

## Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Logistic Regression |
| Regularization (C) | 0.03 |
| Max Iterations | 250 |
| Solver | liblinear |
| Random State | 920 |
| Noise Factor | 0.28 |
| Train/Test Split | 60/40 |

---

## Dataset

The dataset contains **3,000 patient records** with 23 clinical and lifestyle variables including demographic information, smoking history, environmental exposures, and clinical symptoms.

> **Note:** This project is an ongoing research study. Results are preliminary and require further clinical validation before real-world deployment.

---

## Tech Stack

- Python 3.9+
- scikit-learn 1.0+
- pandas 2.0+
- NumPy
- Jupyter Notebook

---

## Disclaimer

This project is a research study and is **not intended for clinical use**. Predictions should not replace professional medical diagnosis. Always consult a qualified healthcare provider for medical decisions.

---

## License

This project is for academic and research purposes only.
