"""
Algerian Forest Fires - Fire Weather Index (FWI) Prediction
============================================================
This script trains and evaluates multiple regression models to predict
the Fire Weather Index (FWI) using the Algerian Forest Fires dataset.

Models compared:
    - Linear Regression
    - Ridge Regression (with cross-validated alpha)
    - Lasso Regression (with cross-validated alpha)
    - ElasticNet Regression (with cross-validated alpha and l1_ratio)
"""

import os
from pathlib import Path
import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import pickle


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / 'src'
SRC_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# 1. LOAD & PREPARE DATA
# ─────────────────────────────────────────────

data = pd.read_csv('../data/Algerian_forest_fires_dataset_cleaned.csv')

# Drop date-related columns — not useful as predictive features
data = data.drop(columns=['day', 'month', 'year'])

# Separate features (X) and target variable (y)
X = data.drop(columns=['FWI'])
y = data['FWI']


# ─────────────────────────────────────────────
# 2. TRAIN/TEST SPLIT
# ─────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)


# ─────────────────────────────────────────────
# 3. CORRELATION ANALYSIS & FEATURE SELECTION
# ─────────────────────────────────────────────

# Visualise pairwise correlations in the training set
corr = X_train.corr()

plt.figure(figsize=(14, 8))
sns.heatmap(corr, annot=True)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()


def get_highly_correlated_features(dataset: pd.DataFrame, threshold: float) -> set:
    """
    Identify features that are highly correlated with at least one other feature.

    For each pair of features whose absolute correlation exceeds `threshold`,
    the feature with the higher column index is flagged for removal. This keeps
    one representative from each correlated pair.

    Args:
        dataset   : DataFrame of input features.
        threshold : Absolute correlation value above which a pair is considered
                    highly correlated (e.g. 0.85).

    Returns:
        A set of column names to drop.
    """
    col_corr = set()
    corr_matrix = dataset.corr()

    for i in range(len(corr_matrix.columns)):
        for j in range(i):
            if abs(corr_matrix.iloc[i, j]) > threshold:
                colname = corr_matrix.columns[i]
                col_corr.add(colname)

    return col_corr


# Find and remove highly correlated features (threshold = 0.85)
corr_features = get_highly_correlated_features(X_train, 0.85)
print(f"Dropping highly correlated features: {corr_features}")

X_train = X_train.drop(columns=corr_features)
X_test = X_test.drop(columns=corr_features)


# ─────────────────────────────────────────────
# 4. FEATURE SCALING
# ─────────────────────────────────────────────

# Fit scaler on training data only, then apply to both train and test
# (prevents data leakage from the test set)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Visualise the effect of scaling with side-by-side box plots
plt.subplots(figsize=(20, 10))

plt.subplot(1, 2, 1)
sns.boxplot(data=X_train)
plt.title('X_train Before Scaling')

plt.subplot(1, 2, 2)
sns.boxplot(data=X_train_scaled)
plt.title('X_train After Scaling')

plt.tight_layout()
plt.show()


# ─────────────────────────────────────────────
# 5. DEFINE MODELS
# ─────────────────────────────────────────────

# RidgeCV / LassoCV / ElasticNetCV automatically select the best
# regularisation hyperparameter via cross-validation on the training set
models = {
    'LinReg': LinearRegression(),
    'RidgeReg': RidgeCV(alphas=[0.1, 1.0, 10.0], cv=5),
    'LassoReg': LassoCV(alphas=[0.1, 1.0, 10.0], cv=5, random_state=42),
    'ElasticNetReg': ElasticNetCV(
        alphas=[0.1, 1.0, 10.0],
        l1_ratio=[0.2, 0.5, 0.8],
        cv=5,
        random_state=42
    )
}


# ─────────────────────────────────────────────
# 6. TRAIN & EVALUATE INDIVIDUAL MODELS
# ─────────────────────────────────────────────

# --- Linear Regression ---
models['LinReg'].fit(X_train_scaled, y_train)
y_pred_linreg = models['LinReg'].predict(X_test_scaled)

mse_linreg  = mean_squared_error(y_test, y_pred_linreg)
rmse_linreg = np.sqrt(mse_linreg)
r2_linreg   = r2_score(y_test, y_pred_linreg)

print("─── Linear Regression ───────────────────")
print(f"  MSE : {mse_linreg:.2f}")
print(f"  RMSE: {rmse_linreg:.2f}")
print(f"  R²  : {r2_linreg:.2f}")

# Scatter plot: predicted vs actual values
plt.scatter(y_test, y_pred_linreg, alpha=0.7)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', label='Perfect fit')
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Linear Regression: Predicted vs Actual")
plt.legend()
plt.tight_layout()
plt.show()


# --- Lasso Regression ---
models['LassoReg'].fit(X_train_scaled, y_train)
y_pred_lasso = models['LassoReg'].predict(X_test_scaled)

mse_lasso  = mean_squared_error(y_test, y_pred_lasso)
rmse_lasso = np.sqrt(mse_lasso)
r2_lasso   = r2_score(y_test, y_pred_lasso)

print("─── Lasso Regression ────────────────────")
print(f"  MSE : {mse_lasso:.2f}")
print(f"  RMSE: {rmse_lasso:.2f}")
print(f"  R²  : {r2_lasso:.2f}")


# --- Ridge Regression ---
models['RidgeReg'].fit(X_train_scaled, y_train)
y_pred_ridge = models['RidgeReg'].predict(X_test_scaled)

mse_ridge  = mean_squared_error(y_test, y_pred_ridge)
rmse_ridge = np.sqrt(mse_ridge)
r2_ridge   = r2_score(y_test, y_pred_ridge)

print("─── Ridge Regression ────────────────────")
print(f"  MSE : {mse_ridge:.2f}")
print(f"  RMSE: {rmse_ridge:.2f}")
print(f"  R²  : {r2_ridge:.2f}")


# --- ElasticNet Regression ---
models['ElasticNetReg'].fit(X_train_scaled, y_train)
y_pred_elastic = models['ElasticNetReg'].predict(X_test_scaled)

mse_elastic  = mean_squared_error(y_test, y_pred_elastic)
rmse_elastic = np.sqrt(mse_elastic)
r2_elastic   = r2_score(y_test, y_pred_elastic)

print("─── ElasticNet Regression ───────────────")
print(f"  MSE : {mse_elastic:.2f}")
print(f"  RMSE: {rmse_elastic:.2f}")
print(f"  R²  : {r2_elastic:.2f}")


# ─────────────────────────────────────────────
# 7. BEST HYPERPARAMETERS (CV-SELECTED)
# ─────────────────────────────────────────────

print("\n─── Best Hyperparameters (CV) ───────────")
print(f"  Ridge    alpha    : {models['RidgeReg'].alpha_}")
print(f"  Lasso    alpha    : {models['LassoReg'].alpha_}")
print(f"  ElasticNet alpha  : {models['ElasticNetReg'].alpha_}")
print(f"  ElasticNet l1_ratio: {models['ElasticNetReg'].l1_ratio_}")


# ─────────────────────────────────────────────
# 8. CONSOLIDATED MODEL COMPARISON
# ─────────────────────────────────────────────

# Re-fit all models and collect metrics into a single DataFrame
results = []

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    results.append({
        "Model": name,
        "MSE":   mean_squared_error(y_test, y_pred),
        "RMSE":  np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2":    r2_score(y_test, y_pred)
    })

results_df = pd.DataFrame(results)

print("\n─── Model Comparison (sorted by R²) ─────")
print(results_df.sort_values("R2", ascending=False).to_string(index=False))


# ─────────────────────────────────────────────
# 9. SAVE SCALED TRANSFORMER + TRAINED MODELS
# ─────────────────────────────────────────────
pickle_targets = {
    'scaler.pkl': scaler,
    'linreg.pkl': models['LinReg'],
    'lasso_reg.pkl': models['LassoReg'],
    'ridge_reg.pkl': models['RidgeReg'],
    'elasticnet_reg.pkl': models['ElasticNetReg']
}

for filename, obj in pickle_targets.items():
    path = SRC_DIR / filename
    with open(path, 'wb') as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved pickle file: {path}")


# Bar chart — RMSE comparison
ax = sns.barplot(data=results_df, x='Model', y='RMSE')
for container in ax.containers:
    ax.bar_label(container, fmt='%.2f')
plt.title("Model Comparison (RMSE — lower is better)")
plt.tight_layout()
plt.show()


# Grouped bar chart — all metrics side by side
ax = results_df.plot(x='Model', kind='bar', figsize=(10, 5))
for container in ax.containers:
    ax.bar_label(container, fmt='%.2f')
plt.title("Model Performance Comparison (All Metrics)")
plt.ylabel("Metric Value")
plt.tight_layout()
plt.show()