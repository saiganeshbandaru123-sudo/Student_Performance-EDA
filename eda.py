
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1. Load the cleaned dataset
df = pd.read_csv("student_performance_cleaned.csv")

print("===== EXPLORATORY DATA ANALYSIS =====")

# 2. Display first five rows
print("\nFirst Five Records:")
print(df.head())

# 3. Dataset information
print("\nDataset Information:")
df.info()

# 4. Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# 5. Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 6. Duplicate values
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 7. Average values
print("\nAverage Values:")
print(df.mean(numeric_only=True))

# 8. Create charts folder
os.makedirs("charts", exist_ok=True)

# 9. Grade distribution
if "G3" in df.columns:
    plt.figure(figsize=(8, 5))
    sns.histplot(df["G3"], bins=10, kde=True)
    plt.title("Grade Distribution")
    plt.xlabel("Final Grade")
    plt.ylabel("Number of Students")
    plt.savefig("charts/grade_distribution.png")
    plt.close()

# 10. Study time vs final grade
if {"studytime", "G3"}.issubset(df.columns):
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df, x="studytime", y="G3")
    plt.title("Study Time vs Final Grade")
    plt.savefig("charts/studytime_vs_grade.png")
    plt.close()

# 11. Absences vs final grade
if {"absences", "G3"}.issubset(df.columns):
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="absences", y="G3")
    plt.title("Absences vs Final Grade")
    plt.savefig("charts/absences_vs_grade.png")
    plt.close()

# 12. Correlation heatmap
numeric_df = df.select_dtypes(include="number")

if not numeric_df.empty:
    plt.figure(figsize=(10, 7))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.savefig("charts/correlation_heatmap.png")
    plt.close()

# 13. Grade comparison
grade_cols = [c for c in ["G1", "G2", "G3"] if c in df.columns]

if grade_cols:
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df[grade_cols])
    plt.title("Grade Comparison")
    plt.savefig("charts/grade_comparison.png")
    plt.close()

# 14. Save statistical report
df.describe().to_csv("eda_statistics.csv")

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Charts saved in charts folder.")
print("Statistics saved in eda_statistics.csv")
