import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
dataset = pd.read_csv('health.csv')

# Handle missing values
numeric_cols = dataset.select_dtypes(include=[np.number]).columns
dataset[numeric_cols] = dataset[numeric_cols].fillna(dataset[numeric_cols].median())

categorical_cols = dataset.select_dtypes(include=['object']).columns
for col in categorical_cols:
    dataset[col] = dataset[col].fillna(dataset[col].mode()[0])

# One-hot encode Country
dataset_encoded = pd.get_dummies(dataset, columns=['Country'], drop_first=True)

# Feature engineering (optional)
dataset_encoded['Spending_USD_sq'] = dataset_encoded['Spending_USD'] ** 2

# X and y
X = dataset_encoded.drop('Life_Expectancy', axis=1).values
y = dataset_encoded['Life_Expectancy'].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
regressor = LinearRegression()
regressor.fit(X_train, y_train)

# Predictions
y_pred = regressor.predict(X_test)

# Evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)

# -------------------------
# SPREAD-OUT GRAPH
# -------------------------
plt.figure(figsize=(10, 6))

# Jitter for spreading
jitter_actual = y_test + np.random.normal(0, 0.4, size=len(y_test))
jitter_pred = y_pred + np.random.normal(0, 0.4, size=len(y_pred))

plt.scatter(jitter_actual, jitter_pred, alpha=0.6, s=45)
plt.xlabel('Actual Life Expectancy')
plt.ylabel('Predicted Life Expectancy')
plt.title('Actual vs Predicted Life Expectancy (Spread Graph)')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--')
plt.grid(True)
plt.show()
