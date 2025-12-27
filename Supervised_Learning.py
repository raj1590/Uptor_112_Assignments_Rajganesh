import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("heart_disease.csv")
# -----------------------------
# Preprocessing
# -----------------------------

# Drop duplicates
df = df.drop_duplicates()

# Remove rows with missing values
df = df.dropna()

# Encode categorical columns
categorical_cols = df.select_dtypes(include=["object"]).columns
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# Remove invalid numeric entries (e.g., negative values)
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
for col in numeric_cols:
    df = df[df[col] >= 0]

print("Cleaned dataset shape:", df.shape)

# -----------------------------
# Data Visualization
# -----------------------------

# 1. Histogram for numeric columns
for col in numeric_cols:
    plt.figure(figsize=(8,5))
    sns.histplot(df[col], bins=30, kde=True, color="blue")
    plt.title(f"Distribution of {col}")
    plt.tight_layout()
    plt.show()

# 2. Correlation heatmap
plt.figure(figsize=(12,8))
corr = df.corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# 3. Boxplot for first numeric vs target (if target exists)
target_col = "target" if "target" in df.columns else numeric_cols[-1]
plt.figure(figsize=(10,6))
sns.boxplot(x=df[target_col], y=df[numeric_cols[0]])
plt.title(f"Distribution of {numeric_cols[0]} across {target_col}")
plt.tight_layout()
plt.show()
# 4. Scatter plot between two numeric columns
if len(numeric_cols) >= 2:
    plt.figure(figsize=(10,6))
    sns.scatterplot(x=df[numeric_cols[0]], y=df[numeric_cols[1]], hue=df[target_col], alpha=0.7)
    plt.title(f"{numeric_cols[0]} vs {numeric_cols[1]}")
    plt.tight_layout()
    plt.show()

# -----------------------------
# Supervised Learning
# -----------------------------

# Features and target
X = df.drop(columns=[target_col])
y = df[target_col]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
