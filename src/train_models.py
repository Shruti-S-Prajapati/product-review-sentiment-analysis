import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

# Load saved TF-IDF train/test split
X_train, X_test, y_train, y_test = joblib.load("outputs/models/train_test_split.pkl")
print("Data loaded")
print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

# ----------------------------------------------------
# 1. Naive Bayes
# ----------------------------------------------------
print("\nTraining Naive Bayes...")
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
nb_preds = nb_model.predict(X_test)
print("Naive Bayes Accuracy:", accuracy_score(y_test, nb_preds))

# ----------------------------------------------------
# 2. Logistic Regression
# ----------------------------------------------------
print("\nTraining Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, class_weight='balanced')
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)
print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_preds))

# ----------------------------------------------------
# 3. Support Vector Machine (Linear SVM — faster for text, RAM-friendly)
# ----------------------------------------------------
print("\nTraining SVM...")
svm_model = LinearSVC(class_weight='balanced', max_iter=5000)
svm_model.fit(X_train, y_train)
svm_preds = svm_model.predict(X_test)
print("SVM Accuracy:", accuracy_score(y_test, svm_preds))

# ----------------------------------------------------
# Save all models + predictions for evaluation step
# ----------------------------------------------------
joblib.dump(nb_model, "outputs/models/naive_bayes_model.pkl")
joblib.dump(lr_model, "outputs/models/logistic_regression_model.pkl")
joblib.dump(svm_model, "outputs/models/svm_model.pkl")

joblib.dump(
    {
        "y_test": y_test,
        "nb_preds": nb_preds,
        "lr_preds": lr_preds,
        "svm_preds": svm_preds
    },
    "outputs/models/predictions.pkl"
)

print("\nAll models and predictions saved to outputs/models/")