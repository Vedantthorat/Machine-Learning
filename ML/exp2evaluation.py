import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load dataset
diabetes_data = load_diabetes()
X = diabetes_data.data
y = (diabetes_data.target > diabetes_data.target.mean()).astype(int)  # binary conversion

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=24)

# Train classifier
classifier = RandomForestClassifier(random_state=18)
classifier.fit(X_train, y_train)
predictions = classifier.predict(X_test)

# Confusion matrix
cm = confusion_matrix(y_test, predictions)
tn, fp, fn, tp = cm.ravel()

print("Confusion Matrix:")
print(cm)

# Plot confusion matrix WITH LABELS (TP, TN, FP, FN)
plt.figure(figsize=(6,5))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.colorbar()

# Labels for each cell
labels = [["TN", "FP"], ["FN", "TP"]]

# Add text annotations
for i in range(2):
    for j in range(2):
        plt.text(
            j, i,
            f"{labels[i][j]}\n{cm[i, j]}",
            horizontalalignment='center',
            verticalalignment='center',
            fontsize=14,
            color="black"
        )

# Axis settings
plt.xticks([0,1], ["Predicted 0", "Predicted 1"])
plt.yticks([0,1], ["Actual 0", "Actual 1"])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()
plt.show()

# Evaluation metrics
print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
print(f"Precision: {precision_score(y_test, predictions):.4f}")
print(f"Recall: {recall_score(y_test, predictions):.4f}")
print(f"F1 Score: {f1_score(y_test, predictions):.4f}")