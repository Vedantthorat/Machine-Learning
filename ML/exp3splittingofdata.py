import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv('health.csv')

X = df.iloc[:, :-1]   # All columns except last
y = df.iloc[:, -1]    # Last column as target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.05, random_state=0
)

print("X_train:")
print(X_train.head())  # Print the first few rows of the training features

print("\nX_test:")
print(X_test.head())   # Print the first few rows of the testing features

print("\ny_train:")
print(y_train.head())  # Print the first few rows of the training target values

print("\ny_test:")
print(y_test.head())   # Print the first few rows of the testing target values
