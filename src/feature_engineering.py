import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import joblib

# Load VADER-labeled dataset
df = pd.read_csv("data/flipkart_reviews_vader_labeled.csv")
print("Dataset loaded:", df.shape)

# Drop rows where Cleaned_Review might be empty/NaN after all processing
df = df.dropna(subset=['Cleaned_Review'])
df = df[df['Cleaned_Review'].str.strip() != '']

X_text = df['Cleaned_Review']
y = df['VADER_Sentiment']   # target = VADER label

# TF-IDF Vectorization
tfidf = TfidfVectorizer(
    max_features=5000,   # cap vocabulary size to stay RAM-friendly
    ngram_range=(1, 2)   # unigrams + bigrams (captures "not good" type phrases)
)

X_tfidf = tfidf.fit_transform(X_text)
print("\nTF-IDF matrix shape:", X_tfidf.shape)

# Train-test split (stratified to preserve class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTrain shape:", X_train.shape)
print("Test shape:", X_test.shape)
print("\nTrain class distribution:\n", y_train.value_counts())
print("\nTest class distribution:\n", y_test.value_counts())

# Save vectorizer and split data for next steps (model training)
joblib.dump(tfidf, "outputs/models/tfidf_vectorizer.pkl")
joblib.dump((X_train, X_test, y_train, y_test), "outputs/models/train_test_split.pkl")

print("\nSaved TF-IDF vectorizer and train/test split to outputs/models/")