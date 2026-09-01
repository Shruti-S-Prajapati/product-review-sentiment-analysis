import pandas as pd
import re
from nltk.corpus import stopwords

# Load subset
df = pd.read_csv("data/flipkart_reviews_subset.csv")

print("Dataset loaded successfully!")
print("Shape:", df.shape)

# Stopwords
stop_words = set(stopwords.words("english"))

# Keep important negation words
negation_words = {
    "not", "no", "nor", "never",
    "don't", "didn't", "won't",
    "doesn't", "isn't", "wasn't", "aren't"
}

stop_words = stop_words - negation_words


def clean_text(text):
    # Convert to string
    text = str(text)

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Keep only letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Remove stopwords
    words = text.split()

    words = [
        word for word in words
        if word not in stop_words and len(word) > 2
    ]

    return " ".join(words)


# Create cleaned text
print("\nCleaning reviews...")

df["Cleaned_Review"] = df["Review"].apply(clean_text)

# Remove empty reviews
df = df[df["Cleaned_Review"].str.strip() != ""]

# Show example
print("\nBefore vs After:")
print("Original :", df["Review"].iloc[0])
print("Cleaned  :", df["Cleaned_Review"].iloc[0])

# Final information
print("\nFinal shape:", df.shape)

print("\nSentiment distribution:")
print(df["Sentiment"].value_counts())

# Save cleaned dataset
df.to_csv(
    "data/flipkart_reviews_cleaned.csv",
    index=False
)

print("\nSaved successfully!")
print("File: data/flipkart_reviews_cleaned.csv")