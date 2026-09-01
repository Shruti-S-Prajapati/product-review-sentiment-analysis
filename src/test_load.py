import pandas as pd

df = pd.read_csv("data/Flipkart_review.csv")
print(df.shape)
print(df.columns.tolist())
print(df.head())