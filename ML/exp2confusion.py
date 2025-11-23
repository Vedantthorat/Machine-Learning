from sklearn.metrics import confusion_matrix
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

true_value = [0, 1, 0, 1, 0, 1, 0, 0, 1, 1]
predicted_value = [0, 0, 0, 1, 0, 1, 1, 0, 1, 1]

cm = confusion_matrix(true_value, predicted_value)
tn, fp, fn, tp = cm.ravel()

print("Confusion Matrix:\n", cm)

# Labels matrix
labels = np.array([
    [f"TN\n{tn}", f"FP\n{fp}"],
    [f"FN\n{fn}", f"TP\n{tp}"]
])

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=labels, fmt='', cmap='Blues', cbar=True)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix with TP, TN, FP, FN")
plt.show()
