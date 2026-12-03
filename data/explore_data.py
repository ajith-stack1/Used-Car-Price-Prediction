import pandas as pd

# Step 1: Load the dataset
df = pd.read_csv("data/CAR DETAILS FROM CAR DEKHO.csv")

# Step 2: Display first 5 rows
print("\nFIRST FIVE ROWS")
print(df.head())

# Step 3: Display dataset information
print("\nDATASET INFORMATION")
print(df.info())

# Step 4: Check dataset size
print("\nDATASET SHAPE")
print(df.shape)

# Step 5: Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Step 6: Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# Step 7: Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())
# Remove duplicate records
df = df.drop_duplicates()

# Check duplicates again
print("Duplicates after cleaning:")
print(df.duplicated().sum())

# Check new dataset size
print("Dataset shape after cleaning:")
print(df.shape)

# Save cleaned dataset
df.to_csv("data/cleaned_car_data.csv", index=False)

print("Cleaned dataset saved successfully!")