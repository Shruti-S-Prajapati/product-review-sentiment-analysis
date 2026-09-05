import pandas as pd
import joblib

# ----------------------------------------------------
# 1. Main dataset (for overview, key stats, sentiment distribution, word cloud, charts)
# ----------------------------------------------------
df = pd.read_csv("data/flipkart_reviews_vader_labeled.csv")
df['Review_Length'] = df['Review'].astype(str).apply(lambda x: len(x.split()))

main_export = df[[
    'product_name', 'product_price', 'Rate', 'Review', 'Cleaned_Review',
    'Summary', 'Sentiment', 'VADER_Sentiment', 'VADER_Compound', 'Review_Length'
]]
main_export.to_csv("outputs/powerbi_main_data.csv", index=False)
print("Saved: outputs/powerbi_main_data.csv", main_export.shape)

# ----------------------------------------------------
# 2. Model comparison (both experiments combined into one table)
# ----------------------------------------------------
vader_target = pd.read_csv("outputs/models/model_comparison.csv")
vader_target['Target_Type'] = 'VADER Labels'

original_target = pd.read_csv("outputs/models/model_comparison_original_labels.csv")
original_target['Target_Type'] = 'Original Labels'
# align columns (original comparison only had Accuracy)
for col in ['Precision', 'Recall', 'F1-Score']:
    if col not in original_target.columns:
        original_target[col] = None

combined_comparison = pd.concat([vader_target, original_target], ignore_index=True)
combined_comparison.to_csv("outputs/powerbi_model_comparison.csv", index=False)
print("Saved: outputs/powerbi_model_comparison.csv")
print(combined_comparison)

# ----------------------------------------------------
# 3. Sample prediction results (actual vs predicted, for best model = SVM)
# ----------------------------------------------------
preds_data = joblib.load("outputs/models/predictions.pkl")
predictions_df = pd.DataFrame({
    "Actual_VADER_Sentiment": preds_data["y_test"].values,
    "Predicted_SVM": preds_data["svm_preds"],
    "Predicted_NaiveBayes": preds_data["nb_preds"],
    "Predicted_LogisticRegression": preds_data["lr_preds"]
})
predictions_df["Correct_Prediction_SVM"] = predictions_df["Actual_VADER_Sentiment"] == predictions_df["Predicted_SVM"]

predictions_df.to_csv("outputs/powerbi_predictions.csv", index=False)
print("Saved: outputs/powerbi_predictions.csv", predictions_df.shape)

print("\nAll files ready for Power BI in outputs/ folder")