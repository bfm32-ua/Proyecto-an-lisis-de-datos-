## Diabetes Risk Prediction — Comparative ML Study

Binary classification project predicting diabetes diagnosis from clinical and lifestyle features.  
Five models compared end-to-end: Logistic Regression, Decision Tree, Random Forest, Neural Network, and XGBoost.

---

## Results

| Model | Precision | Recall | AUC-ROC |
|---|---|---|---|
| Logistic Regression | 0.871 | 0.896 | 0.935 |
| Decision Tree (depth=4) | 1.000 | 0.872 | 0.949 |
| Random Forest (n=100) | 1.000 | 0.872 | 0.949 |
| Neural Network (Keras) | 0.997 | 0.870 | 0.949 |
| **XGBoost** | **0.985** | **0.876** | **0.949** |

*Evaluated on held-out validation set (20% split, random_state=42). XGBoost test-set AUC-ROC: 0.944.*

---

## Dataset

**Source:** [`diabetes_dataset.csv`](https://www.kaggle.com/) — clinical and lifestyle diabetes risk data  
**Target variable:** `diagnosed_diabetes` (binary: 0 = No, 1 = Yes)  
**Features (25):** age, BMI, glucose (fasting & postprandial), HbA1c, cholesterol (total/HDL/LDL), triglycerides, insulin level, blood pressure (systolic/diastolic), waist-to-hip ratio, heart rate, diabetes risk score, physical activity, diet score, sleep hours, screen time, alcohol consumption, smoking status, gender, family history, hypertension history, cardiovascular history

---

## Methods

### Exploratory Data Analysis
- Class distribution of `diagnosed_diabetes`
- Age group × gender breakdown (countplot, percentage)
- Correlation heatmap across all 25+ numerical features

### Preprocessing
- Missing value imputation (`SimpleImputer`, mean strategy)
- Feature encoding: ordinal encoding for `gender` and `smoking_status`
- Feature scaling: `StandardScaler`
- Train / validation / test split: 60% / 20% / 20% (stratified, `random_state=42`)

### Models

**Logistic Regression**  
Baseline linear classifier. Coefficients converted to odds ratios to identify the most influential risk factors.

**Decision Tree (max_depth=4)**  
Interpretable tree structure visualised with `plot_tree`. Feature importances extracted.

**Random Forest (n_estimators=100, max_depth=10)**  
Ensemble of decision trees with `class_weight='balanced'` to handle class imbalance.

**Neural Network (Keras)**  
Architecture: Dense(128) → Dropout(0.3) → Dense(64) → Dropout(0.3) → Dense(32) → Dropout(0.2) → Dense(1, sigmoid).  
Trained with Adam optimiser and early stopping (patience=10) to prevent overfitting.

**XGBoost (n_estimators=1000, early stopping)**  
Gradient-boosted trees tuned with early stopping on validation AUC. Best overall performer.

### Evaluation
- ROC curves with AUC for all models
- Precision and recall at threshold 0.5
- Ranking plots: predicted probability vs. true label
- SHAP summary plot for XGBoost feature importance

---

## Tech Stack

| Category | Libraries |
|---|---|
| Data | pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| ML | scikit-learn (LR, DT, RF), XGBoost |
| Deep Learning | TensorFlow / Keras |
| Explainability | SHAP |
| Environment | Jupyter Notebook, Google Colab |

---

## Project Structure

```
diabetes-risk-prediction/
├── README.md
├── requirements.txt
└── diabetes_prediction.ipynb   # full pipeline: EDA → models → evaluation
```

> The dataset file `diabetes_dataset.csv` is not included in this repo.  
> Download it from Kaggle and place it in the project root, then update the `pd.read_csv()` path in cell 1.

---

## How to Run

```bash
# Clone the repo
git clone https://github.com/bfm32-ua/diabetes-risk-prediction.git
cd diabetes-risk-prediction

# Install dependencies
pip install -r requirements.txt

# Launch the notebook
jupyter notebook diabetes_prediction.ipynb
```

Or open directly in **Google Colab** (recommended — the notebook was originally developed there).

---

## Authors

Bruno Fernández Minodier · Iván Martínez Riveiro  
MSc in Scientific Computing & Modelling — Universidad de Alicante, 2025–2026
