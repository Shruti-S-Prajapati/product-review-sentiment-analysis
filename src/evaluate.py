import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)

# Load predictions
data = joblib.load("outputs/models/predictions.pkl")
y_test = data["y_test"]

models = {
    "Naive Bayes": data["nb_preds"],
    "Logistic Regression": data["lr_preds"],
    "SVM": data["svm_preds"]
}

labels_order = ['positive', 'neutral', 'negative']

# ----------------------------------------------------
# Detailed classification reports + confusion matrices
# ----------------------------------------------------
results = []

for name, preds in models.items():
    print(f"\n{'='*50}")
    print(f"Model: {name}")
    print(f"{'='*50}")
    print(classification_report(y_test, preds))

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average='weighted')
    rec = recall_score(y_test, preds, average='weighted')
    f1 = f1_score(y_test, preds, average='weighted')

    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1
    })

    # Confusion matrix
    cm = confusion_matrix(y_test, preds, labels=labels_order)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels_order, yticklabels=labels_order)
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    safe_name = name.replace(" ", "_").lower()
    plt.savefig(f"outputs/figures/confusion_matrix_{safe_name}.png")
    plt.close()

# ----------------------------------------------------
# Model comparison table + chart
# ----------------------------------------------------
results_df = pd.DataFrame(results)
print("\n\nModel Comparison Table:")
print(results_df)

results_df.to_csv("outputs/models/model_comparison.csv", index=False)

# Comparison bar chart
results_melted = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")

plt.figure(figsize=(9,5))
sns.barplot(data=results_melted, x="Metric", y="Score", hue="Model")
plt.title("Model Performance Comparison")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("outputs/figures/model_comparison.png")
plt.close()

print("\nSaved: model_comparison.csv and model_comparison.png")
print("Confusion matrices saved in outputs/figures/")
