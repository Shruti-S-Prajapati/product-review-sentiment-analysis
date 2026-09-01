import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# Load VADER-labeled dataset
df = pd.read_csv("data/flipkart_reviews_vader_labeled.csv")
print("Dataset loaded:", df.shape)

sns.set_style("whitegrid")

# ----------------------------------------------------
# 1. Sentiment Class Distribution (VADER labels)
# ----------------------------------------------------
plt.figure(figsize=(6,4))
sns.countplot(data=df, x='VADER_Sentiment', order=['positive','neutral','negative'],
              palette={'positive':'green','neutral':'gray','negative':'red'})
plt.title("VADER Sentiment Distribution")
plt.tight_layout()
plt.savefig("outputs/figures/sentiment_distribution.png")
plt.close()

# ----------------------------------------------------
# 2. Review Length Distribution
# ----------------------------------------------------
df['Review_Length'] = df['Review'].astype(str).apply(lambda x: len(x.split()))

plt.figure(figsize=(7,4))
sns.histplot(df['Review_Length'], bins=40, kde=True)
plt.title("Review Length Distribution (in words)")
plt.xlabel("Word Count")
plt.tight_layout()
plt.savefig("outputs/figures/review_length_distribution.png")
plt.close()

print("\nReview length stats:")
print(df['Review_Length'].describe())

# ----------------------------------------------------
# 3. Rating vs VADER Sentiment
# ----------------------------------------------------
plt.figure(figsize=(7,4))
sns.countplot(data=df, x='Rate', hue='VADER_Sentiment',
              hue_order=['positive','neutral','negative'],
              palette={'positive':'green','neutral':'gray','negative':'red'})
plt.title("Product Rating vs VADER Sentiment")
plt.tight_layout()
plt.savefig("outputs/figures/rating_vs_sentiment.png")
plt.close()

# ----------------------------------------------------
# 4. Word Clouds (Positive vs Negative)
# ----------------------------------------------------
positive_text = ' '.join(df[df['VADER_Sentiment'] == 'positive']['Cleaned_Review'].astype(str))
negative_text = ' '.join(df[df['VADER_Sentiment'] == 'negative']['Cleaned_Review'].astype(str))

wc_pos = WordCloud(width=800, height=400, background_color='white', colormap='Greens').generate(positive_text)
plt.figure(figsize=(10,5))
plt.imshow(wc_pos, interpolation='bilinear')
plt.axis('off')
plt.title("Positive Reviews - Word Cloud")
plt.tight_layout()
plt.savefig("outputs/figures/wordcloud_positive.png")
plt.close()

wc_neg = WordCloud(width=800, height=400, background_color='white', colormap='Reds').generate(negative_text)
plt.figure(figsize=(10,5))
plt.imshow(wc_neg, interpolation='bilinear')
plt.axis('off')
plt.title("Negative Reviews - Word Cloud")
plt.tight_layout()
plt.savefig("outputs/figures/wordcloud_negative.png")
plt.close()

# ----------------------------------------------------
# 5. Top 20 most frequent words overall
# ----------------------------------------------------
from collections import Counter
all_words = ' '.join(df['Cleaned_Review'].astype(str)).split()
common_words = Counter(all_words).most_common(20)
words_df = pd.DataFrame(common_words, columns=['Word', 'Count'])

plt.figure(figsize=(8,6))
sns.barplot(data=words_df, y='Word', x='Count', palette='viridis')
plt.title("Top 20 Most Frequent Words")
plt.tight_layout()
plt.savefig("outputs/figures/top_words.png")
plt.close()

print("\nTop 20 words:")
print(words_df)

print("\nAll EDA plots saved in outputs/figures/")