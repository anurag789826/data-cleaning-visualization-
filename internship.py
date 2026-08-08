import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 60)
print("DATA CLEANING & VISUALIZATION PROJECT")
print("=" * 60)

# 1. LOAD DATASET
df = pd.read_csv(
    "raw_sales_data.csv",
    engine="python",
    on_bad_lines="warn"
)

print("\nDataset loaded successfully!")
print("\nFirst 5 rows:")
print(df.head())

# 2. BASIC INFORMATION
print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# 3. CHECK MISSING VALUES
print("\nMissing Values:")
print(df.isnull().sum())

# 4. HANDLE MISSING VALUES

# Numerical columns
numeric_columns = df.select_dtypes(include=np.number).columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

# Categorical columns
categorical_columns = df.select_dtypes(include="object").columns

for column in categorical_columns:
    if df[column].isnull().sum() > 0:
        df[column] = df[column].fillna(df[column].mode()[0])

print("\nMissing values handled successfully!")

# 5. DUPLICATES
print("\nDuplicate rows:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("Duplicates removed successfully!")

# 6. OUTLIER DETECTION
print("\nOutlier Detection:")

for column in numeric_columns:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower_limit)
        | (df[column] > upper_limit)
    ]

    print(column, ":", len(outliers), "outliers")

# 7. BOXPLOTS

for column in numeric_columns:

    plt.figure(figsize=(8, 4))

    sns.boxplot(x=df[column])

    plt.title("Boxplot - " + column)

    plt.show()

# 8. HISTOGRAMS

if len(numeric_columns) > 0:

    df[numeric_columns].hist(
        figsize=(12, 8),
        bins=20
    )

    plt.suptitle("Distribution of Numerical Data")

    plt.tight_layout()

    plt.show()

# 9. CORRELATION HEATMAP

if len(numeric_columns) >= 2:

    plt.figure(figsize=(10, 6))

    correlation = df[numeric_columns].corr()

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Correlation Heatmap")

    plt.show()

# 10. SCATTER PLOT

if len(numeric_columns) >= 2:

    x = numeric_columns[0]
    y = numeric_columns[1]

    plt.figure(figsize=(8, 5))

    sns.scatterplot(
        data=df,
        x=x,
        y=y
    )

    plt.title(x + " vs " + y)

    plt.show()

# 11. CATEGORICAL DATA VISUALIZATION

for column in categorical_columns[:2]:

    plt.figure(figsize=(10, 5))

    df[column].value_counts().head(10).plot(
        kind="bar"
    )

    plt.title("Top Categories - " + column)

    plt.xlabel(column)

    plt.ylabel("Count")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.show()

# 12. KEY FINDINGS

print("\n" + "=" * 60)
print("KEY FINDINGS")
print("=" * 60)

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nRemaining Duplicate Rows:")
print(df.duplicated().sum())

for column in numeric_columns:

    print("\nColumn:", column)

    print("Average:", round(df[column].mean(), 2))

    print("Median:", round(df[column].median(), 2))

    print("Minimum:", round(df[column].min(), 2))

    print("Maximum:", round(df[column].max(), 2))

# 13. SAVE CLEANED DATASET

df.to_csv(
    "cleaned_sales_data.csv",
    index=False
)

print("\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nCleaned dataset saved as:")
print("cleaned_sales_data.csv")

print("\nDone!")