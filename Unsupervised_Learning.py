import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix, silhouette_score
from sklearn.ensemble import RandomForestClassifier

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
X_scaled = scaler.fit_transform(X)

# -----------------------------
# Unsupervised Learning: KMeans
# -----------------------------
kmeans = KMeans(n_clusters=2, random_state=42, n_init="auto")
clusters = kmeans.fit_predict(X_scaled)

# Silhouette Score
sil_score = silhouette_score(X_scaled, clusters)
print("Silhouette Score (KMeans):", sil_score)
# Cluster-to-label matching report
cluster_report = pd.crosstab(y, clusters, rownames=["Actual"], colnames=["Cluster"])
print("\nCluster-to-Label Matching Report:\n", cluster_report)

# -----------------------------
# t-SNE visualization
# -----------------------------
tsne = TSNE(n_components=2, perplexity=30, learning_rate=200, random_state=42)
X_tsne = tsne.fit_transform(X_scaled)

# Plot t-SNE colored by clusters
plt.figure(figsize=(10,6))
sns.scatterplot(x=X_tsne[:,0], y=X_tsne[:,1], hue=clusters, palette="viridis", s=40, alpha=0.8)
plt.title("t-SNE visualization (colored by KMeans clusters)")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.legend(title="Cluster")
plt.tight_layout()
plt.show()

# Plot t-SNE colored by actual target
plt.figure(figsize=(10,6))
sns.scatterplot(x=X_tsne[:,0], y=X_tsne[:,1], hue=y, palette="Set1", s=40, alpha=0.8)
plt.title("t-SNE visualization (colored by actual target)")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.legend(title="Target")
plt.tight_layout()
plt.show()

# -----------------------------
# Supervised Learning: Random Forest
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)

print("\n--- Random Forest Evaluation ---")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# -----------------------------
# Feature Importance Visualization
# -----------------------------
importances = rf.feature_importances_
fi = pd.Series(importances, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x=fi.values[:15], y=fi.index[:15], palette="magma")
plt.title("Top 15 feature importances (Random Forest)")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()
