#import library files
import pandas as pd

#reading CSV file
df = pd.read_csv("CardioGoodFitness-1.csv")
print("----------------------------------------------")
print(df)
print("----------------------------------------------")

#identfiy numeric and categorical column
column_names = df.columns
numeric_columns = []
categorical_columns = []
for col in column_names:
    if df[col].dtype =="O":
        categorical_columns.append(col)
    else:
        numeric_columns.append(col)
print("Numerical Columns are", numeric_columns)
print("Categorical Columns are", categorical_columns)

#Using Drop remove 'MaritalStatus'
print("Before using Drop")
print(df)
df.drop(['MaritalStatus'], axis=1, inplace=True)
print("after using drop")
print(df)

#find unique values
df_unique = df['Product'].unique()
print("Different types of product is", df_unique)

#find unique count
df_nunique = df['Gender'].nunique()
print("Unique Gender Count is", df_nunique)

#find total count
df_total_Count = df['Age'].value_counts().sort_values(ascending=False)
print("Age Total count is", df_total_Count)

#finding null values
find_null=df.isna().sum()
print(find_null)

# intentionally removed some values in Income and Age to fill with mean values
df["Income"] = df['Income'].fillna(df['Income'].mean())
df["Age"] = df['Age'].fillna(df['Age'].mean())
print(df)

#check Duplicate values
finding_duplicates = df[df.duplicated()]
print("Here are the duplicate entries:\n", finding_duplicates)

#removing duplicates
df.drop_duplicates(keep=False, inplace=True)
print(df)
print("after removal of duplicates")
finding_duplicates = df[df.duplicated()]
print(finding_duplicates)

#Remove or replace the text "TM" in the Product column
df['Product'] = df['Product'].replace({"TM":""},regex=True).astype(int)
print(df['Product'])