import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
import joblib
import shap
import seaborn as sns

# ============================================================
# 1. MODEL EVALUATION METRICS
# ============================================================

def evaluate_model(name, y_true, y_pred):
    """
    Evaluate a regression model using MAE, RMSE, and R².
    This function is used for:
        - validation performance comparison
        - test performance evaluation
        - final model selection
    
    Parameters:
        name (str): Model name to print
        y_true (array): Ground truth values
        y_pred (array): Predicted values
        
    Returns:
        dict: A dictionary containing the evaluation metrics
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"--- {name} ---")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R²   : {r2:.4f}")
    print("------------------------\n")

    # return {"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2}


# ============================================================
# 2. PLOT — ACTUAL vs PREDICTED SCATTER
# ============================================================

def plot_actual_vs_pred(y_true, y_pred, title="Actual vs Predicted"):
    """
    Plot actual house prices against predicted prices.
    Used to visually inspect how well the model fits.

    Interpretation:
        - Perfect model → points lie on the diagonal red line
        - Large deviation → model struggles for those cases
    """
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.5)
    max_val = max(max(y_true), max(y_pred))
    plt.plot([0, max_val], [0, max_val], color="red", linestyle="--")
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title(title)
    plt.grid(True)
    plt.show()


# ============================================================
# 3. PLOT — RESIDUAL DISTRIBUTION
# ============================================================

def plot_residuals(y_true, y_pred, title="Residual Plot"):
    """
    Plot residuals (true - predicted).
    Used to diagnose:
        - bias in the model
        - heteroscedasticity (variance issues)
        - outliers

    A good model:
        - Residuals centered around zero
        - No strong patterns
    """
    residuals = y_true - y_pred
    plt.figure(figsize=(6, 4))
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted Price")
    plt.ylabel("Residuals")
    plt.title(title)
    plt.grid(True)
    plt.show()


# ============================================================
# 4. TRAIN / VALIDATION / TEST SPLITTING
# ============================================================

def split_train_val_test(X, y, test_size=0.15, val_size=0.15, random_state=42):
    """
    Split dataset into (train, validation, test).

    Why?
        - Training → fit model
        - Validation → hyperparameter tuning / early stopping
        - Test → final unbiased evaluation

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    # First split: Train+Val vs Test
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Second split: Train vs Validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=val_size, random_state=random_state
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


# ============================================================
# 5. FEATURE IMPORTANCE (GAIN IMPORTANCE)
# ============================================================

def get_gain_importance(model, feature_names):
    """
    Compute XGBoost/LightGBM gain-based feature importance.
    
    Gain importance indicates:
        - How much each feature improved model splits
        - Good for preliminary selection
    
    WARNING:
        Can be biased toward:
            - high-cardinality features
            - target-encoded features
    """
    booster = model.get_booster()
    imp = booster.get_score(importance_type="gain")
    df = pd.DataFrame({
        "feature": list(imp.keys()),
        "gain": list(imp.values())
    })
    return df.sort_values(by="gain", ascending=False)


# ============================================================
# 6. PERMUTATION IMPORTANCE (BEST METHOD)
# ============================================================

def get_permutation_importance(model, X_val, y_val):
    """
    Compute permutation importance — the BEST importance method.
    
    Why it's best:
        - Measures how much validation error increases 
          when a feature is randomly shuffled
        - Direct indicator of dependence on that feature
        - Model-agnostic
    
    Returns:
        DataFrame sorted by importance
    """
    result = permutation_importance(
        model, X_val, y_val,
        n_repeats=10,
        random_state=42,
        scoring="neg_root_mean_squared_error"
    )

    df = pd.DataFrame({
        "feature": X_val.columns,
        "importance": result.importances_mean
    })
    return df.sort_values(by="importance", ascending=False)


# ============================================================
# 7. SHAP EXPLAINABILITY FUNCTIONS
# ============================================================

def shap_summary_plot(model, X_sample):
    """
    SHAP Summary Plot (beeswarm).
    Shows:
        - global feature impact on predictions
        - both magnitude and direction

    Used for:
        - model explanation
        - scientific reporting
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    shap.summary_plot(shap_values, X_sample)


def shap_bar_plot(model, X_sample):
    """
    SHAP Bar Plot — simpler global importance plot.
    Use when presenting results to non-technical audiences.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    shap.summary_plot(shap_values, X_sample, plot_type="bar")


def shap_dependence(model, X_sample, feature_name):
    """
    SHAP dependence plot — effect of one feature on prediction.
    Shows interactions + nonlinear behavior.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    shap.dependence_plot(feature_name, shap_values, X_sample)


# ============================================================
# 8. BUILD MODEL COMPARISON TABLE
# ============================================================

def build_comparison_table(results_list):
    """
    Combine output from evaluate_model() across multiple models
    into a single comparison DataFrame.

    Example input:
        results = [
            evaluate_model(...),
            evaluate_model(...),
        ]

    Output:
        Pandas DataFrame with all model metrics
    """
    return pd.DataFrame(results_list)


# ============================================================
# 9. MODEL SAVE & LOAD HELPERS
# ============================================================

def save_model(model, filename):
    """
    Save a trained model to disk using joblib.
    """
    joblib.dump(model, filename)


def load_model(filename):
    """
    Load a saved model from disk.
    """
    return joblib.load(filename)


# ============================================================
# 10. CORRELATION HEATMAP
# ============================================================

def plot_correlation(df, figsize=(10, 8)):
    """
    Draw a correlation heatmap to visualize relationships
    between numeric features.

    Useful for:
        - detecting multicollinearity
        - understanding dataset structure
        - pre-EDA analysis
    """
    plt.figure(figsize=figsize)
    sns.heatmap(df.corr(), annot=False, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.show()
