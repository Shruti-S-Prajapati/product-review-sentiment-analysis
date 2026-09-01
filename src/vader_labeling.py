import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Load cleaned dataset
df = pd.read_csv("data/flipkart_reviews_cleaned.csv")
print("Dataset loaded:", df.shape)

# Initialize VADER
analyzer = SentimentIntensityAnalyzer()

def get_vader_label(text):
    text = str(text)
    scores = analyzer.polarity_scores(text)
    compound = scores['compound']

    if compound >= 0.05:
        label = 'positive'
    elif compound <= -0.05:
        label = 'negative'
    else:
        label = 'neutral'

    return pd.Series([compound, label])

print("\nApplying VADER... this will take a couple minutes")
df[['VADER_Compound', 'VADER_Sentiment']] = df['Review'].apply(get_vader_label)

# --- Compare VADER labels vs original dataset's Sentiment labels ---
print("\nVADER Sentiment distribution:")
print(df['VADER_Sentiment'].value_counts())

print("\nOriginal Sentiment distribution:")
print(df['Sentiment'].value_counts())

# Agreement rate between VADER and original labels
agreement = (df['VADER_Sentiment'] == df['Sentiment'].str.lower()).mean()
print(f"\nAgreement between VADER labels and original labels: {agreement*100:.2f}%")

# Show a few mismatched examples (useful for report discussion)
mismatches = df[df['VADER_Sentiment'] != df['Sentiment'].str.lower()]
print(f"\nTotal mismatches: {len(mismatches)}")
print("\nSample mismatch:")
if len(mismatches) > 0:
    print("Review:", mismatches['Review'].iloc[0])
    print("Original Label:", mismatches['Sentiment'].iloc[0])
    print("VADER Label:", mismatches['VADER_Sentiment'].iloc[0])
    print("VADER Compound Score:", mismatches['VADER_Compound'].iloc[0])

# Save final labeled dataset — this is the file we build ML models on
df.to_csv("data/flipkart_reviews_vader_labeled.csv", index=False)
print("\nSaved to data/flipkart_reviews_vader_labeled.csv")