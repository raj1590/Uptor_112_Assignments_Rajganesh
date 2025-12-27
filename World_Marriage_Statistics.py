import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

def load_data(filepath):
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns.")
    return df

def basic_stats(df):
    print("\n--- BASIC STATS ---")
    print(f"Total records: {len(df)}")
    print(f"Countries: {df['Country'].nunique()}")
    print(f"Age groups: {df['AgeGroup'].unique()}")
    print(f"Sex categories: {df['Sex'].unique()}")
    print(f"Marital statuses: {df['MaritalStatus'].unique()}")
    print(f"Data collection years: {df['Data Collection (Start Year)'].min()} to {df['Data Collection (End Year)'].max()}")

def marital_distribution_by_country(df):
    print("\n--- Marital Status Distribution by Country ---")
    dist = df.groupby(['Country', 'MaritalStatus']).size().unstack(fill_value=0)
    print(dist.head(10))
    return dist

def marital_distribution_by_age(df):
    print("\n--- Marital Status by Age Group ---")
    dist = df.groupby(['AgeGroup', 'MaritalStatus']).size().unstack(fill_value=0)
    print(dist)
    return dist

def marital_distribution_by_sex(df):
    print("\n--- Marital Status by Sex ---")
    dist = df.groupby(['Sex', 'MaritalStatus']).size().unstack(fill_value=0)
    print(dist)
    return dist

def plot_marital_status_by_country(df):
    top_countries = df['Country'].value_counts().head(10).index
    subset = df[df['Country'].isin(top_countries)]
    plt.figure(figsize=(12, 6))
    sns.countplot(data=subset, x='Country', hue='MaritalStatus')
    plt.title("Marital Status Distribution in Top 10 Countries")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("marital_status_by_country.png")
    plt.close()
    print("Saved plot: marital_status_by_country.png")

def plot_marital_status_by_age(df):
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x='AgeGroup', hue='MaritalStatus', order=sorted(df['AgeGroup'].unique()))
    plt.title("Marital Status by Age Group")
    plt.tight_layout()
    plt.savefig("marital_status_by_age.png")
    plt.close()
    print("Saved plot: marital_status_by_age.png")

def plot_marital_status_by_sex(df):
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x='Sex', hue='MaritalStatus')
    plt.title("Marital Status by Sex")
    plt.tight_layout()
    plt.savefig("marital_status_by_sex.png")
    plt.close()
    print("Saved plot: marital_status_by_sex.png")

def main():
    filepath = "World Marriage Dataset.csv"
    df = load_data(filepath)
    basic_stats(df)

    marital_distribution_by_country(df)
    marital_distribution_by_age(df)
    marital_distribution_by_sex(df)

    plot_marital_status_by_country(df)
    plot_marital_status_by_age(df)
    plot_marital_status_by_sex(df)

if __name__ == "__main__":
    main()
