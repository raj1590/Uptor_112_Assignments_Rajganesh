import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier

sns.set(style="whitegrid")

# Load and clean dataset by removing rows with zero values (excluding Outcome)
def load_clean_data(path="diabetes_dataset.csv"):
    df = pd.read_csv(path)
    target = df["Outcome"]
    features = df.drop(columns=["Outcome"])

    # Columns where zero is invalid (domain knowledge)
    zero_invalid = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

    # Remove rows where any of these columns have zero
    mask = ~(features[zero_invalid] == 0).any(axis=1)
    df_cleaned = df[mask].reset_index(drop=True)

    print(f"Removed {len(df) - len(df_cleaned)} rows with zero values in critical columns.")
    X = df_cleaned.drop(columns=["Outcome"])
    y = df_cleaned["Outcome"]
    return X, y

# Evaluate model with selected features
def evaluate(X, y, selected_features, name):
    X_sel = X[selected_features]
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, solver="liblinear"))
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    acc = cross_val_score(pipe, X_sel, y, cv=cv, scoring="accuracy").mean()
    auc = cross_val_score(pipe, X_sel, y, cv=cv, scoring="roc_auc").mean()
    print(f"\n{name} selected features: {selected_features}")
    print(f"{name} Accuracy: {acc:.4f}, ROC AUC: {auc:.4f}")

# Feature selection methods
def select_anova(X, y, k=5):
    selector = SelectKBest(score_func=f_classif, k=k)
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    selector.fit(X_imp, y)
    return list(X.columns[selector.get_support()])

def select_mutual_info(X, y, k=5):
    selector = SelectKBest(score_func=mutual_info_classif, k=k)
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    selector.fit(X_imp, y)
    return list(X.columns[selector.get_support()])

def select_rfe(X, y, k=5):
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    model = LogisticRegression(max_iter=1000, solver="liblinear")
    rfe = RFE(model, n_features_to_select=k)
    rfe.fit(X_imp, y)
    return list(X.columns[rfe.get_support()])

def select_l1(X, y):
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    model = LogisticRegressionCV(Cs=10, penalty="l1", solver="liblinear", cv=5, max_iter=1000)
    model.fit(X_imp, y)
    coef = np.abs(model.coef_).ravel()
    selected = [col for col, c in zip(X.columns, coef) if c > 1e-4]
    return selected if selected else list(X.columns[np.argsort(coef)[-5:]])

def select_tree(X, y, k=5):
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_imp, y)
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:k]
    selected = list(X.columns[idx])
    # Plot
    plt.figure(figsize=(8,4))
    sns.barplot(x=importances[idx], y=X.columns[idx])
    plt.title("Random Forest Feature Importances")
    plt.tight_layout()
    plt.savefig("rf_feature_importances.png")
    plt.close()
    return selected

# Main
def main():
    X, y = load_clean_data()

    print(f"\nRemaining features after row cleaning: {list(X.columns)}")

    # Baseline
    evaluate(X, y, X.columns.tolist(), "Baseline (All Features)")

    # ANOVA
    anova_feats = select_anova(X, y)
    evaluate(X, y, anova_feats, "ANOVA F-test")

    # Mutual Information
    mi_feats = select_mutual_info(X, y)
    evaluate(X, y, mi_feats, "Mutual Information")

    # RFE
    rfe_feats = select_rfe(X, y)
    evaluate(X, y, rfe_feats, "RFE")

    # L1
    l1_feats = select_l1(X, y)
    evaluate(X, y, l1_feats, "L1 Logistic Regression")

    # Random Forest
    tree_feats = select_tree(X, y)
    evaluate(X, y, tree_feats, "Random Forest")

if __name__ == "__main__":
    main()