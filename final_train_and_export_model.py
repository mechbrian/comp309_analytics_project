# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Model Comparison, Evaluation & Serialization
@author: Group 5
@author: Po-Kai Chao
@author: Chia Chun Chen
@author: Ruifeng Jin
@author: Huiyu (Diana) Ren
@author: Xinya Tang
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics


# =========================================================
# 1. Load Dataset & Apply Group 5 Cleaning Rules
# =========================================================
if '__file__' in globals():
    path = os.path.dirname(os.path.abspath(__file__))
else:
    path = os.getcwd()

filename = "Bicycle_Thefts_Open_Data_-8919999175893776292.csv"
fullpath = os.path.join(path, filename)

df = pd.read_csv(fullpath)
print("Raw dataset shape:", df.shape)

# Print basic missing value summary (useful for report Section 3)
missing_counts = df.isnull().sum()
missing_table = pd.DataFrame({
    'Missing_Count': missing_counts,
    'Missing_%': (missing_counts / len(df) * 100).round(2)
})
print("\n--- Missing Values Summary (Columns with Missing Data) ---")
print(missing_table[missing_table['Missing_Count'] > 0])

# Step A: Keep only STOLEN and RECOVERED (exclude UNKNOWN)
df_bin = df[df['STATUS'].isin(['STOLEN', 'RECOVERED'])].copy()
df_bin['IS_RECOVERED'] = np.where(df_bin['STATUS'] == 'RECOVERED', 1, 0)

# Step B: Remove post-recovery data leakage rows (5 offences)
leak_offences = [
    'PROPERTY - FOUND',
    'PROPERTY - RECOVERED',
    'POSSESSION PROPERTY OBC UNDER',
    'POSSESSION PROPERTY OBC OVER',
    'TRAFFICKING PROPERTY OBC UNDER'
]
df_clean = df_bin[~df_bin['PRIMARY_OFFENCE'].isin(leak_offences)].copy()

# Step C: Feature engineering - Reporting delay in hours
occ_dt = pd.to_datetime(df_clean['OCC_DATE'], errors='coerce').dt.normalize()
rep_dt = pd.to_datetime(df_clean['REPORT_DATE'], errors='coerce').dt.normalize()
df_clean['REPORT_DELAY_HOURS'] = (
    (rep_dt - occ_dt).dt.days * 24 + (df_clean['REPORT_HOUR'] - df_clean['OCC_HOUR'])
)
# Replace invalid negative delays with NaN (handled by SimpleImputer later)
df_clean['REPORT_DELAY_HOURS'] = df_clean['REPORT_DELAY_HOURS'].where(
    df_clean['REPORT_DELAY_HOURS'] >= 0
)

print("\nClean dataset shape:", df_clean.shape)
print("Target distribution:\n", df_clean['IS_RECOVERED'].value_counts())


# =========================================================
# 1D. Recovery Rate Analysis by Premises Type
# =========================================================
# UNKNOWN records are excluded from both comparisons because their outcome
# is not confirmed. "Before" means after excluding UNKNOWN but before
# removing the five potential data-leakage offence categories.
# "After" means after applying both cleaning rules.
premises_to_plot = ['Outside', 'House', 'Apartment']

def recovery_rate_by_premises(data, premises_types):
    rates = {}
    for premises in premises_types:
        subset = data[data['PREMISES_TYPE'] == premises]
        total = len(subset)
        recovered = (subset['STATUS'] == 'RECOVERED').sum()
        rates[premises] = (recovered / total * 100) if total else 0.0
    return pd.Series(rates, dtype=float)

before_rates = recovery_rate_by_premises(df_bin, premises_to_plot)
after_rates = recovery_rate_by_premises(df_clean, premises_to_plot)

recovery_comparison = pd.DataFrame({
    'Before removing leakage': before_rates,
    'After removing leakage': after_rates
})
print("\n--- Recovery Rate by Premises Type (%) ---")
print(recovery_comparison.round(2).to_string())

ax = recovery_comparison.plot(
    kind='bar',
    figsize=(10, 6),
    color=['#1f77b4', '#ff7f0e'],
    width=0.72
)
ax.set_title('Bicycle Recovery Rate by Premises Type')
ax.set_xlabel('Premises Type')
ax.set_ylabel('Recovery Rate (%)')
ax.set_ylim(0, max(recovery_comparison.max()) * 1.35)
ax.grid(axis='y', alpha=0.25)
ax.set_axisbelow(True)
ax.legend(loc='upper right')

# Add percentage labels above each bar.
for container in ax.containers:
    ax.bar_label(container, fmt='%.2f%%', padding=3, fontsize=9)

plt.tight_layout()
chart_path = os.path.join(path, 'recovery_rate_by_premises_type.png')
plt.savefig(chart_path, dpi=300, bbox_inches='tight')
print(f"Recovery-rate chart saved to: {chart_path}")
plt.show()


# =========================================================
# 2. Feature Selection & Stratified Train/Test Split (80/20)
# =========================================================
numeric_features = ['BIKE_COST', 'BIKE_SPEED', 'OCC_HOUR', 'OCC_YEAR', 'REPORT_DELAY_HOURS']
categorical_features = ['PREMISES_TYPE', 'BIKE_TYPE']
feature_cols = numeric_features + categorical_features

X = df_clean[feature_cols].copy()
y = df_clean['IS_RECOVERED'].copy()

trainX, testX, trainY, testY = train_test_split(
    X, y, test_size=0.2, random_state=99, stratify=y
)
print(f"\nTrain shape: {trainX.shape} | Test shape: {testX.shape}")


# =========================================================
# 3. Preprocessing Pipeline (Reusable for Single-Row Flask Input)
# =========================================================
def build_preprocessor():
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    return ColumnTransformer([
        ('num', num_pipe, numeric_features),
        ('cat', cat_pipe, categorical_features)
    ])


# =========================================================
# 4. Tune Decision Tree Max Depth via 10-Fold Stratified CV
# =========================================================
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=99)

best_dt_depth = 2
best_dt_cv_f1 = -1.0

for depth in range(1, 11):
    dt_candidate = Pipeline([
        ('preprocess', build_preprocessor()),
        ('classifier', DecisionTreeClassifier(
            criterion='entropy',
            max_depth=depth,
            min_samples_split=20,
            class_weight='balanced',
            random_state=99
        ))
    ])
    mean_f1 = np.mean(cross_val_score(dt_candidate, trainX, trainY, scoring='f1', cv=cv))
    if mean_f1 > best_dt_cv_f1:
        best_dt_cv_f1 = mean_f1
        best_dt_depth = depth

print(f"\nBest Decision Tree max_depth from 10-Fold CV (by F1): {best_dt_depth}")


# =========================================================
# 5. Train & Compare Models (Logistic Regression and Decision Tree)
# =========================================================
models = {
    'Logistic Regression': Pipeline([
        ('preprocess', build_preprocessor()),
        ('classifier', LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=99
        ))
    ]),
    f'Decision Tree (depth={best_dt_depth})': Pipeline([
        ('preprocess', build_preprocessor()),
        ('classifier', DecisionTreeClassifier(
            criterion='entropy',
            max_depth=best_dt_depth,
            min_samples_split=20,
            class_weight='balanced',
            random_state=99
        ))
    ])
}

results = []
fitted_models = {}
roc_data = {}

for name, pipe in models.items():
    # 10-Fold CV ROC AUC on training set
    cv_auc = np.mean(cross_val_score(pipe, trainX, trainY, scoring='roc_auc', cv=cv))

    # Fit on full training set and evaluate on unseen test set
    pipe.fit(trainX, trainY)
    test_pred = pipe.predict(testX)
    test_prob = pipe.predict_proba(testX)[:, 1]

    acc = metrics.accuracy_score(testY, test_pred)
    prec = metrics.precision_score(testY, test_pred, zero_division=0)
    rec = metrics.recall_score(testY, test_pred, zero_division=0)
    f1 = metrics.f1_score(testY, test_pred, zero_division=0)
    auc_score = metrics.roc_auc_score(testY, test_prob)
    cm = metrics.confusion_matrix(testY, test_pred)

    results.append({
        'Model': name,
        'CV_ROC_AUC': round(cv_auc, 4),
        'Test_ROC_AUC': round(auc_score, 4),
        'Test_Accuracy': round(acc, 4),
        'Test_Recall': round(rec, 4),
        'Test_Precision': round(prec, 4),
        'Test_F1': round(f1, 4)
    })

    fitted_models[name] = (pipe, cm)
    fpr, tpr, _ = metrics.roc_curve(testY, test_prob)
    roc_data[name] = (fpr, tpr, auc_score)

comparison_df = pd.DataFrame(results).sort_values(by='Test_ROC_AUC', ascending=False)
print("\n================ MODEL COMPARISON TABLE ================")
print(comparison_df.to_string(index=False))


# =========================================================
# 6. Visualizations: Combined ROC Curve & Confusion Matrices
# =========================================================
# Plot 1: All Models ROC Curve
plt.figure(figsize=(8, 6))
for name, (fpr, tpr, auc_score) in roc_data.items():
    plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {auc_score:.4f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison (Unseen Test Set)')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Plot 2: Side-by-side Confusion Matrices
fig, axes = plt.subplots(1, len(fitted_models), figsize=(15, 4))
for ax, (name, (_, cm)) in zip(axes, fitted_models.items()):
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', ax=ax,
        xticklabels=['STOLEN (0)', 'RECOVERED (1)'],
        yticklabels=['STOLEN (0)', 'RECOVERED (1)']
    )
    ax.set_title(name)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
plt.suptitle('Confusion Matrices on Unseen Test Set')
plt.tight_layout()
plt.show()


# =========================================================
# 7. Select Best Model & Serialize with pickle
# =========================================================
best_model_name = comparison_df.iloc[0]['Model']
best_pipeline, _ = fitted_models[best_model_name]

print(f"\n>>> Selected Best Model for Deployment (Highest Test ROC AUC): {best_model_name}")

artifact = {
    'model': best_pipeline,
    'model_name': best_model_name,
    'features': feature_cols
}

model_path = os.path.join(path, 'bike_best_model.pkl')
with open(model_path, 'wb') as f:
    pickle.dump(artifact, f)

print(f"Model saved successfully to: {model_path}")


# =========================================================
# 8. Export Unseen Test Samples for Postman Live Demo
# =========================================================
# Pick 2 actual RECOVERED and 2 actual STOLEN records from unseen testX
test_combined = testX.copy()
test_combined['ACTUAL_IS_RECOVERED'] = testY.values

sample_rec = test_combined[test_combined['ACTUAL_IS_RECOVERED'] == 1].dropna().head(2)
sample_sto = test_combined[test_combined['ACTUAL_IS_RECOVERED'] == 0].dropna().head(2)
sample_for_postman = pd.concat([sample_rec, sample_sto])[feature_cols]

sample_json_path = os.path.join(path, 'sample_test_cases.json')
sample_records = sample_for_postman.to_dict(orient='records')
with open(sample_json_path, 'w', encoding='utf-8') as f:
    json.dump(sample_records, f, indent=2)

print(f"Unseen test samples for Postman saved to: {sample_json_path}")