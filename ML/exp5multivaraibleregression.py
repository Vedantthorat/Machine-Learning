import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv('health.csv')

# One-hot encode 'Country'
df_encoded = pd.get_dummies(df, columns=['Country'], drop_first=True)

# Features and target
X = df_encoded.drop('Life_Expectancy', axis=1)
y = df_encoded['Life_Expectancy']

# Train Linear Regression
regr = LinearRegression()
regr.fit(X, y)

# Example prediction: Year=2020, Spending_USD=5000, country dummies = 0
example = [[2020, 5000] + [0]*(X.shape[1] - 2)]

predicted = regr.predict(example)
print(predicted)
