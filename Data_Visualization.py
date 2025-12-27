import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("meets.csv")

# -----------------------------
# Preprocessing
# -----------------------------

# Drop duplicates
df = df.drop_duplicates()

# Remove rows with missing values
df = df.dropna()

# Remove invalid numeric entries (e.g., negative values)
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
for col in numeric_cols:
    df = df[df[col] >= 0]

# Convert date columns to datetime if present
for col in df.columns:
    if "date" in col.lower():
        df[col] = pd.to_datetime(df[col], errors="coerce")
        df = df.dropna(subset=[col])  # drop rows where date conversion failed

# -----------------------------
# Column detection
# -----------------------------
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

print("Numeric columns:", numeric_cols)
print("Categorical columns:", categorical_cols)

sns.set(style="whitegrid")

# -----------------------------
# Visualizations
# -----------------------------

# 1. Line chart: First numeric column vs index
if numeric_cols:
    plt.figure(figsize=(12,6))
    sns.lineplot(x=df.index, y=df[numeric_cols[0]])
    plt.title(f"Trend of {numeric_cols[0]} over rows")
    plt.xlabel("Index")
    plt.ylabel(numeric_cols[0])
    plt.tight_layout()
    plt.show()

# 2. Bar chart: Average of first numeric column grouped by first categorical column
if numeric_cols and categorical_cols:
    plt.figure(figsize=(12,6))
    avg_vals = df.groupby(categorical_cols[0])[numeric_cols[0]].mean().sort_values(ascending=False).head(10)
    sns.barplot(x=avg_vals.index, y=avg_vals.values, palette="viridis")
    plt.title(f"Top 10 {categorical_cols[0]} by average {numeric_cols[0]}")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# 3. Histogram: Distribution of first numeric column
if numeric_cols:
    plt.figure(figsize=(10,6))
    sns.histplot(df[numeric_cols[0]], bins=30, kde=True, color="blue")
    plt.title(f"Distribution of {numeric_cols[0]}")
    plt.tight_layout()
    plt.show()
