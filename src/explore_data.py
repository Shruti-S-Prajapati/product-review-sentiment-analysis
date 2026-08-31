import pandas as pd

# Load full dataset
df = pd.read_csv("data/Flipkart_review.csv")

# Basic info
print("Shape:", df.shape)
print("\nNull values:\n", df.isnull().sum())
print("\nSentiment value counts:\n", df['Sentiment'].value_counts())
print("\nSample Review:\n", df['Review'].iloc[0])

# Drop rows where Review is missing (can't analyze empty text)
df = df.dropna(subset=['Review'])

# Subsample to keep it RAM-friendly (stratified by Sentiment to keep class balance)
samples = []

for sentiment in df['Sentiment'].unique():
    class_data = df[df['Sentiment'] == sentiment]
    n = min(len(class_data), 8000)

    samples.append(
        class_data.sample(n=n, random_state=42)
    )

df_sample = pd.concat(samples, ignore_index=True)

print("\nSubsampled shape:", df_sample.shape)
print("\nSubsampled sentiment distribution:")
print(df_sample['Sentiment'].value_counts())

# Save the working subset
df_sample.to_csv(
    "data/flipkart_reviews_subset.csv",
    index=False
)

print("\nSaved subset to data/flipkart_reviews_subset.csv")