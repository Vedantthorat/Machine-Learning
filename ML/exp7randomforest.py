import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load dataset
df = pd.read_csv('health.csv')

# Create binary target based on median Life Expectancy
median_life = df['Life_Expectancy'].median()
df['LifeClass'] = (df['Life_Expectancy'] > median_life).astype(int)

# Encode 'Country'
le = LabelEncoder()
df['Country_enc'] = le.fit_transform(df['Country'])

# Features and target
X = df[['Year', 'Spending_USD', 'Country_enc']]
y = df['LifeClass']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=42)

# Train Random Forest
clf = RandomForestClassifier(n_estimators=10, random_state=42)
clf.fit(X_train, y_train)

# Predict on test set
Pred = clf.predict(X_test)
print("Predictions:", Pred)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, Pred)
precision = precision_score(y_test, Pred)
recall = recall_score(y_test, Pred)
f1 = f1_score(y_test, Pred)

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
