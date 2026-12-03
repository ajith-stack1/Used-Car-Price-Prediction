import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/cleaned_car_data.csv")

# Separate input features (X) and target (y)
X = df.drop("selling_price", axis=1)
y = df["selling_price"]

# Display the results
print("INPUT FEATURES:")
print(X.head())

print("\nTARGET PRICE:")
print(y.head())

print("\nINPUT SHAPE:", X.shape)
print("TARGET SHAPE:", y.shape)
# Convert categorical text columns into numbers
X_encoded = pd.get_dummies(
    X,
    columns=["name", "fuel", "seller_type", "transmission", "owner"],
    dtype=int
)

print("\nENCODED DATA:")
print(X_encoded.head())

print("\nENCODED COLUMNS:")
print(X_encoded.columns)
from sklearn.model_selection import train_test_split

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42
)

# Display dataset sizes
print("\nTRAINING DATA:", X_train.shape)
print("TESTING DATA:", X_test.shape)

print("\nDATA SPLIT SUCCESSFUL!")