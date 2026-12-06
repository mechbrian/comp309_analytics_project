

# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2
Additional Decision Tree Analysis
@author: Xinya Tang (Group 5)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    make_scorer,
    f1_score,
    recall_score,
    precision_score
)


#%% 1. Load Dataset and Apply Final Cleaning Rules

path = Path(__file__).resolve().parent

filename = "Bicycle_Thefts_Open_Data_-8919999175893776292.csv"

df = pd.read_csv(path / filename)

print("Raw dataset shape:", df.shape)

# Remove UNKNOWN records
df = df[df['STATUS'].isin([
    'STOLEN', 'RECOVERED'
])].copy()

# Remove data leakage records
leak_offences = [
    'PROPERTY - FOUND',
    'PROPERTY - RECOVERED',
    'POSSESSION PROPERTY OBC UNDER',
    'POSSESSION PROPERTY OBC OVER',
    'TRAFFICKING PROPERTY OBC UNDER'
]

df = df[
    ~df['PRIMARY_OFFENCE'].isin(leak_offences)
].copy()

# Calculate reporting delay in hours
occ = pd.to_datetime(
    df['OCC_DATE'], errors='coerce'
).dt.normalize()

rep = pd.to_datetime(
    df['REPORT_DATE'], errors='coerce'
).dt.normalize()

delay = (
    (rep - occ).dt.days * 24
    + df['REPORT_HOUR']
    - df['OCC_HOUR']
)

df['REPORT_DELAY_HOURS'] = delay.where(delay >= 0)

# Binary target
df['IS_RECOVERED'] = np.where(
    df['STATUS'] == 'RECOVERED', 1, 0
)

print("Clean dataset records:", len(df))

print("\nTarget distribution:")
print(df['IS_RECOVERED'].value_counts())


#%% 2. Feature Selection and Train/Test Split

numeric_features = [
    'BIKE_COST',
    'BIKE_SPEED',
    'OCC_HOUR',
    'OCC_YEAR',
    'REPORT_DELAY_HOURS'
]

categorical_features = [
    'PREMISES_TYPE',
    'BIKE_TYPE'
]

feature_cols = (
    numeric_features + categorical_features
)

X = df[feature_cols].copy()
y = df['IS_RECOVERED'].copy()

trainX, testX, trainY, testY = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=99,
    stratify=y
)

print("\nTraining shape:", trainX.shape)
print("Testing shape:", testX.shape)

# Same cross-validation settings as Final model
cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=99
)

scoring = {
    'Accuracy': 'accuracy',

    'Recall': make_scorer(
        recall_score,
        zero_division=0
    ),

    'Precision': make_scorer(
        precision_score,
        zero_division=0
    ),

    'F1': make_scorer(
        f1_score,
        zero_division=0
    ),

    'ROC AUC': 'roc_auc'
}


#%% 3. Build Decision Tree Pipeline

def build_decision_tree(depth, with_delay=True):

    if with_delay:
        numeric = numeric_features.copy()
    else:
        numeric = [
            col for col in numeric_features
            if col != 'REPORT_DELAY_HOURS'
        ]

    num_pipe = Pipeline([
        (
            'imputer',
            SimpleImputer(strategy='median')
        ),

        (
            'scaler',
            StandardScaler()
        )
    ])

    cat_pipe = Pipeline([
        (
            'imputer',
            SimpleImputer(
                strategy='constant',
                fill_value='Unknown'
            )
        ),

        (
            'onehot',
            OneHotEncoder(
                handle_unknown='ignore'
            )
        )
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipe, numeric),
        ('cat', cat_pipe, categorical_features)
    ])

    model = Pipeline([
        ('preprocess', preprocessor),

        ('classifier', DecisionTreeClassifier(
            criterion='entropy',
            max_depth=depth,
            min_samples_split=20,
            class_weight='balanced',
            random_state=99
        ))
    ])

    return model


#%% 4. Decision Tree Training and Cross Validation

depth_results = []

for depth in range(1, 11):

    dt_model = build_decision_tree(depth)

    cv_scores = cross_validate(
        dt_model,
        trainX,
        trainY,
        cv=cv,
        scoring=scoring,
        n_jobs=1
    )

    dt_model.fit(trainX, trainY)

    train_predict = dt_model.predict(trainX)

    train_f1 = f1_score(
        trainY,
        train_predict,
        zero_division=0
    )

    depth_results.append({
        'Depth': depth,
        'Training F1': train_f1,

        'Accuracy': np.mean(
            cv_scores['test_Accuracy']
        ),

        'Recall': np.mean(
            cv_scores['test_Recall']
        ),

        'Precision': np.mean(
            cv_scores['test_Precision']
        ),

        'F1': np.mean(
            cv_scores['test_F1']
        ),

        'ROC AUC': np.mean(
            cv_scores['test_ROC AUC']
        )
    })

depth_table = pd.DataFrame(depth_results)

best_depth = int(
    depth_table.loc[
        depth_table['F1'].idxmax(),
        'Depth'
    ]
)

print("\n--- Decision Tree Depth Evaluation ---")

print(
    depth_table.round(6).to_string(index=False)
)

print("\nSelected Decision Tree Depth:", best_depth)


#%% 5. Figure 1 - Decision Tree Feature Importance

dt_final = build_decision_tree(best_depth)

dt_final.fit(trainX, trainY)

encoded_names = (
    dt_final.named_steps['preprocess']
    .get_feature_names_out()
)

encoded_importance = (
    dt_final.named_steps['classifier']
    .feature_importances_
)

importance = pd.Series(
    encoded_importance,
    index=encoded_names
)

# Aggregate encoded features to original input features
feature_importance = {}

for feature in feature_cols:

    total_importance = sum(
        value
        for name, value in importance.items()

        if name == 'num__' + feature
        or name.startswith('cat__' + feature + '_')
    )

    feature_importance[feature] = total_importance

ranking = pd.Series(
    feature_importance
).sort_values(ascending=False)

print("\n--- Decision Tree Feature Importance ---")
print(ranking.round(6).to_string())

fig, ax = plt.subplots(figsize=(9, 5))

ranking.sort_values().plot(
    kind='barh',
    ax=ax,
    color='steelblue'
)

ax.set_title(
    f'Decision Tree Feature Importance (Depth={best_depth})'
)

ax.set_xlabel('Feature Importance')
ax.set_ylabel('Feature')
ax.set_xlim(0, 1.1)

ax.bar_label(
    ax.containers[0],
    fmt='%.3f'
)

plt.tight_layout()
plt.show()


#%% 6. Figure 2 - Report Delay Feature Comparison

# Remove reporting delay for the baseline experiment
trainX_without_delay = trainX.drop(
    columns='REPORT_DELAY_HOURS'
).copy()

dt_without_delay = build_decision_tree(
    best_depth,
    with_delay=False
)

# Cross validation without reporting delay
cv_without_delay = cross_validate(
    dt_without_delay,
    trainX_without_delay,
    trainY,
    cv=cv,
    scoring=scoring,
    n_jobs=1
)

# Obtain CV scores with reporting delay
selected = depth_table.loc[
    depth_table['Depth'] == best_depth
].iloc[0]

comparison = pd.DataFrame({

    'Without Report Delay': {
        metric: np.mean(
            cv_without_delay['test_' + metric]
        )
        for metric in scoring
    },

    'With Report Delay': {
        metric: selected[metric]
        for metric in scoring
    }
})

print("\n--- Report Delay Feature Comparison ---")

print("Features without delay:",
      trainX_without_delay.shape[1])

print("Features with delay:",
      trainX.shape[1])

print(comparison.round(6).to_string())

fig, ax = plt.subplots(figsize=(10, 6))

comparison.plot(
    kind='bar',
    ax=ax,
    color=['steelblue', 'teal'],
    rot=0
)

ax.set_title(
    'Decision Tree: Before vs After Adding REPORT_DELAY_HOURS'
)

ax.set_ylabel('Mean 10-Fold CV Score')
ax.set_xlabel('Evaluation Metrics')
ax.set_ylim(0, 1.08)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt='%.3f',
        fontsize=8,
        padding=2
    )

ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()


#%% 7. Figure 3 - Training vs Cross Validation F1 Score

plt.figure(figsize=(10, 6))

plt.plot(
    depth_table['Depth'],
    depth_table['Training F1'],
    marker='o',
    label='Training F1 Score'
)

plt.plot(
    depth_table['Depth'],
    depth_table['F1'],
    marker='s',
    label='Cross Validation F1 Score'
)

plt.axvline(
    x=best_depth,
    color='gray',
    linestyle='--',
    label=f'Selected Depth = {best_depth}'
)

plt.title(
    'Decision Tree: Training vs Cross Validation'
)

plt.xlabel('Max Depth')
plt.ylabel('F1 Score')
plt.xticks(range(1, 11))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


#%% 8. Final Experimental Results

print("\n==============================================")
print("         FINAL EXPERIMENTAL RESULTS")
print("==============================================")

print("\nScikit-learn Version:", sklearn.__version__)
print("Clean Records:", len(df))
print("Training Records:", len(trainX))
print("Testing Records:", len(testX))
print("Selected Decision Tree Depth:", best_depth)


print("\n--- Result 1: Decision Tree Feature Importance ---")

print(ranking.round(6).to_string())


print("\n--- Result 2: Report Delay Feature Comparison ---")

print(comparison.round(6).to_string())


print("\n--- Result 3: Decision Tree Depth Evaluation ---")

print(depth_table.round(6).to_string(index=False))


print("\n--- Best Decision Tree Cross Validation Results ---")

print("Selected Depth:", best_depth)

print("CV Accuracy:",
      round(selected['Accuracy'], 6))

print("CV Recall:",
      round(selected['Recall'], 6))

print("CV Precision:",
      round(selected['Precision'], 6))

print("CV F1 Score:",
      round(selected['F1'], 6))

print("CV ROC AUC:",
      round(selected['ROC AUC'], 6))


print("\n==============================================")
print("Additional Decision Tree Analysis Completed")
print("==============================================")