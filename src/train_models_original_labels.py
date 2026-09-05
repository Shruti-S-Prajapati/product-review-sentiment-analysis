import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load VADER-labeled dataset (has both VADER_Sentiment and original Sentiment)
df = pd.read_csv("data/flipkart_reviews_vader_labeled.csv")
df = df.dropna(subset=['Cleaned_Review'])
df = df[df['Cleaned_Review'].str.strip() != '']

X_text = df['Cleaned_Review']
y_original = df['Sentiment'].str.lower()   # ORIGINAL dataset label this time

# Reuse same TF-IDF settings for fair comparison
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_tfidf = tfidf.fit_transform(X_text)

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y_original, test_size=0.2, random_state=42, stratify=y_original
)

print("Train shape:", X_train.shape, "Test shape:", X_test.shape)
print("\nTrain distribution:\n", y_train.value_counts())

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced'),
    "SVM": LinearSVC(class_weight='balanced', max_iter=5000)
}

results = []
labels_order = ['positive', 'neutral', 'negative']

for name, model in models.items():
    print(f"\n{'='*50}\nTraining {name} on ORIGINAL labels\n{'='*50}")
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    print(f"{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds))

    results.append({"Model": name, "Accuracy": acc})

    cm = confusion_matrix(y_test, preds, labels=labels_order)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
                xticklabels=labels_order, yticklabels=labels_order)
    plt.title(f"Confusion Matrix (Original Labels) - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    safe_name = name.replace(" ", "_").lower()
    plt.savefig(f"outputs/figures/confusion_matrix_original_{safe_name}.png")
    plt.close()

results_df = pd.DataFrame(results)
print("\n\nComparison (Original Labels) Table:")
print(results_df)
results_df.to_csv("outputs/models/model_comparison_original_labels.csv", index=False)

print("\nDone. Compare this accuracy with your VADER-label results (~98%).")