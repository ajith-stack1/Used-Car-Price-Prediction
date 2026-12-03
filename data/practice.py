import pandas as pd

df = pd.read_csv("data/CAR DETAILS FROM CAR DEKHO.csv")

# Exercise 1: Check missing values
print("Missing values:")
print(df.isnull().sum())

# Exercise 2: Check duplicate rows
print("Duplicate rows:")
print(df.duplicated().sum())
print("\nDATASET COLUMNS:")
print(df.columns)

print("\nDATASET PREVIEW:")
print(df.head())