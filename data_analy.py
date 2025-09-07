# ====================================================
# Assignment: Data Analysis with Pandas & Matplotlib
# ====================================================

# Task 1: Load and Explore the Dataset
# ------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure plots display nicely in Jupyter
%matplotlib inline

# 1. Load dataset (using Iris dataset from sklearn as an example)
from sklearn.datasets import load_iris
iris = load_iris(as_frame=True)
df = iris.frame

# Add target (species names) for grouping
df['species'] = df['target'].map(dict(zip(range(3), iris.target_names)))

# 2. Display first few rows
print("First 5 rows of the dataset:")
display(df.head())

# 3. Check structure (data types, missing values)
print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# (No missing values in Iris dataset, but here’s how to handle if there were)
df = df.dropna()   # Option: Drop missing rows
# df.fillna(method='ffill', inplace=True)  # Option: Fill missing values


# Task 2: Basic Data Analysis
# ---------------------------

# 1. Basic statistics
print("\nBasic Statistics:")
display(df.describe())

# 2. Grouping example: Average petal length by species
grouped = df.groupby("species")["petal length (cm)"].mean()
print("\nAverage Petal Length per Species:")
print(grouped)

# 3. Example finding (You’ll write your own observation)
#    -> "Setosa species have significantly smaller petal lengths compared to Versicolor and Virginica."


# Task 3: Data Visualization
# ---------------------------

# 1. Line chart (simulating trend by index, since Iris has no time column)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.title("Sepal Length Trend")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart: Average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None)
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram: Distribution of sepal width
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot: Sepal length vs Petal length
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()


# Findings / Observations
# ------------------------
# Example observations (you should expand with your own notes):
# 1. Setosa species have shorter petals and sepals compared to others.
# 2. Virginica species show the largest petal length.
# 3. Sepal width distribution is roughly normal with some skew.
# 4. Scatter plot shows clear separation of Setosa from other species.
