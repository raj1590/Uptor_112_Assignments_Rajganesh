import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("heart_disease.csv")

# -----------------------------
# Preprocessing
# -----------------------------
df = df.drop_duplicates()
df = df.dropna()

# Encode categorical columns
categorical_cols = df.select_dtypes(include=["object"]).columns
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# Identify target column (commonly 'target')
target_col = "target" if "target" in df.columns else df.columns[-1]

X = df.drop(columns=[target_col])
y = df[target_col]

# Scale features
scaler = StandardScaler()
X = scaler.fit_transform(X)
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# Random Forest with class_weight balanced
# -----------------------------
rf = RandomForestClassifier(random_state=42, class_weight="balanced")
cv_scores_rf = cross_val_score(rf, X_train, y_train, cv=5)
print("Random Forest CV scores:", cv_scores_rf)
print("Random Forest Mean CV score:", np.mean(cv_scores_rf))

# GridSearchCV
param_grid_rf = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}
grid_search_rf = GridSearchCV(rf, param_grid_rf, cv=5, n_jobs=-1, verbose=1)
grid_search_rf.fit(X_train, y_train)
print("Best RF Params (GridSearch):", grid_search_rf.best_params_)
print("Best RF Score (GridSearch):", grid_search_rf.best_score_)
# RandomizedSearchCV
param_dist_rf = {
    'n_estimators': np.arange(50, 300, 50),
    'max_depth': [None] + list(np.arange(2, 20, 2)),
    'min_samples_split': np.arange(2, 10),
    'min_samples_leaf': np.arange(1, 5)
}
random_search_rf = RandomizedSearchCV(rf, param_distributions=param_dist_rf,
                                      n_iter=20, cv=5, random_state=42, n_jobs=-1, verbose=1)
random_search_rf.fit(X_train, y_train)
print("Best RF Params (RandomizedSearch):", random_search_rf.best_params_)
print("Best RF Score (RandomizedSearch):", random_search_rf.best_score_)

# -----------------------------
# Decision Tree with class_weight balanced
# -----------------------------
dt = DecisionTreeClassifier(random_state=42, class_weight="balanced")
cv_scores_dt = cross_val_score(dt, X_train, y_train, cv=5)
print("Decision Tree CV scores:", cv_scores_dt)
print("Decision Tree Mean CV score:", np.mean(cv_scores_dt))

# GridSearchCV
param_grid_dt = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [None, 3, 5, 10],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}
grid_search_dt = GridSearchCV(dt, param_grid_dt, cv=5, n_jobs=-1, verbose=1)
grid_search_dt.fit(X_train, y_train)
print("Best DT Params (GridSearch):", grid_search_dt.best_params_)
print("Best DT Score (GridSearch):", grid_search_dt.best_score_)

# RandomizedSearchCV
param_dist_dt = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [None] + list(np.arange(2, 20, 2)),
    'min_samples_split': np.arange(2, 10),
    'min_samples_leaf': np.arange(1, 5)
}
random_search_dt = RandomizedSearchCV(dt, param_distributions=param_dist_dt,
                                      n_iter=20, cv=5, random_state=42, n_jobs=-1, verbose=1)
random_search_dt.fit(X_train, y_train)
print("Best DT Params (RandomizedSearch):", random_search_dt.best_params_)
print("Best DT Score (RandomizedSearch):", random_search_dt.best_score_)
# -----------------------------
# Final Evaluation
# -----------------------------
best_rf = random_search_rf.best_estimator_
best_dt = random_search_dt.best_estimator_

print("\n--- Random Forest Evaluation ---")
y_pred_rf = best_rf.predict(X_test)
print(classification_report(y_test, y_pred_rf))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))

print("\n--- Decision Tree Evaluation ---")
y_pred_dt = best_dt.predict(X_test)
print(classification_report(y_test, y_pred_dt))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_dt))
