import re
import joblib
import warnings
import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer

warnings.filterwarnings("ignore")

# -----------------------------
# Downloads
# -----------------------------
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")
nltk.download("vader_lexicon")

# -----------------------------
# Config
# -----------------------------
INPUT_FILE = "amazon_reviews.csv"
OUTPUT_DATA_FILE = "amazon_reviews_processed.csv"
MODEL_FILE = "sentiment_model.pkl"
TEXT_COL = "content"
RATING_COL = "score"

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
sia = SentimentIntensityAnalyzer()


# -----------------------------
# Text cleaning
# -----------------------------
def clean_text(text):
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"http\\S+|www\\S+|https\\S+", "", text)   # remove URLs
    text = re.sub(r"<.*?>", "", text)                       # remove HTML
    text = re.sub(r"\\d+", "", text)                        # remove numbers
    text = re.sub(r"[^a-zA-Z\\s]", "", text)                # remove punctuation
    text = re.sub(r"\\s+", " ", text).strip()               # normalize spaces

    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

    return " ".join(words)


# -----------------------------
# Label creation from Amazon score
# -----------------------------
def score_to_label(score):
    """
    1-2 => negative
    3   => neutral
    4-5 => positive
    """
    try:
        score = int(score)
    except:
        return None

    if score in [1, 2]:
        return "negative"
    elif score == 3:
        return "neutral"
    elif score in [4, 5]:
        return "positive"
    return None


# -----------------------------
# VADER baseline
# -----------------------------
def vader_score(text):
    if pd.isna(text):
        return 0.0
    return sia.polarity_scores(str(text))["compound"]


def vader_label(compound_score):
    if compound_score >= 0.05:
        return "positive"
    elif compound_score <= -0.05:
        return "negative"
    else:
        return "neutral"


# -----------------------------
# Load and prepare data
# -----------------------------
def load_and_prepare_data():
    print("Loading dataset...")
    df = pd.read_csv(INPUT_FILE)

    print("\\nColumns in dataset:")
    print(df.columns.tolist())

    required_cols = [TEXT_COL, RATING_COL]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Keep only needed columns
    df = df[[TEXT_COL, RATING_COL]].copy()

    # Drop missing text
    df = df.dropna(subset=[TEXT_COL, RATING_COL]).copy()

    # Clean text
    print("\\nCleaning text...")
    df["cleaned_text"] = df[TEXT_COL].apply(clean_text)

    # Remove empty rows after cleaning
    df = df[df["cleaned_text"].str.strip() != ""].copy()

    # Ground-truth sentiment from star rating
    df["sentiment_label"] = df[RATING_COL].apply(score_to_label)
    df = df.dropna(subset=["sentiment_label"]).copy()

    # VADER baseline
    df["vader_score"] = df[TEXT_COL].apply(vader_score)
    df["vader_label"] = df["vader_score"].apply(vader_label)

    # Save processed data
    df.to_csv(OUTPUT_DATA_FILE, index=False)

    print(f"\\nSaved processed dataset: {OUTPUT_DATA_FILE}")
    print(f"Total usable rows: {len(df)}")

    print("\\nClass distribution:")
    print(df["sentiment_label"].value_counts())

    return df


# -----------------------------
# EDA plots
# -----------------------------
def plot_class_distribution(df):
    counts = df["sentiment_label"].value_counts()

    plt.figure(figsize=(8, 5))
    plt.bar(counts.index, counts.values)
    plt.title("Class Distribution (Ground Truth from Ratings)")
    plt.xlabel("Sentiment")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("class_distribution.png")
    plt.close()

    print("Saved: class_distribution.png")


def plot_review_length_distribution(df):
    df = df.copy()
    df["review_length"] = df["cleaned_text"].apply(lambda x: len(str(x).split()))

    plt.figure(figsize=(8, 5))
    plt.hist(df["review_length"], bins=30)
    plt.title("Review Length Distribution")
    plt.xlabel("Number of Words")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig("review_length_distribution.png")
    plt.close()

    print("Saved: review_length_distribution.png")


def plot_review_length_boxplot(df):
    df = df.copy()
    df["review_length"] = df["cleaned_text"].apply(lambda x: len(str(x).split()))

    grouped = [
        df[df["sentiment_label"] == "positive"]["review_length"],
        df[df["sentiment_label"] == "negative"]["review_length"],
        df[df["sentiment_label"] == "neutral"]["review_length"]
    ]

    plt.figure(figsize=(8, 5))
    plt.boxplot(grouped, tick_labels=["positive", "negative", "neutral"])
    plt.title("Review Length by Sentiment")
    plt.ylabel("Number of Words")
    plt.tight_layout()
    plt.savefig("review_length_boxplot.png")
    plt.close()

    print("Saved: review_length_boxplot.png")


def get_top_words(text_series, top_n=15):
    all_words = " ".join(text_series.astype(str)).split()
    return Counter(all_words).most_common(top_n)


def plot_top_words(df, label):
    subset = df[df["sentiment_label"] == label]

    if subset.empty:
        print(f"No data for label: {label}")
        return

    top_words = get_top_words(subset["cleaned_text"], top_n=15)
    words = [w for w, c in top_words]
    counts = [c for w, c in top_words]

    plt.figure(figsize=(10, 6))
    plt.barh(words, counts)
    plt.title(f"Top Words - {label.capitalize()}")
    plt.xlabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"top_words_{label}.png")
    plt.close()

    print(f"Saved: top_words_{label}.png")


# -----------------------------
# Train ML model
# -----------------------------
def train_model(df):
    X = df["cleaned_text"]
    y = df["sentiment_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            max_features=30000,
            ngram_range=(1, 2)
        )),
        ("clf", LogisticRegression(max_iter=3000))
    ])

    print("\\nTraining Logistic Regression model...")
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


# -----------------------------
# Evaluation helpers
# -----------------------------
def save_confusion_matrix(y_true, y_pred, labels, filename, title):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Saved: {filename}")


def evaluate_predictions(y_true, y_pred, prefix="model"):
    labels = ["positive", "negative", "neutral"]

    accuracy = accuracy_score(y_true, y_pred)
    print(f"\\n{prefix.upper()} Accuracy: {accuracy:.4f}")

    report_text = classification_report(y_true, y_pred, labels=labels)
    print(f"\\n{prefix.upper()} Classification Report:")
    print(report_text)

    report_dict = classification_report(y_true, y_pred, labels=labels, output_dict=True)
    pd.DataFrame(report_dict).transpose().to_csv(f"{prefix}_classification_report.csv")
    print(f"Saved: {prefix}_classification_report.csv")

    save_confusion_matrix(
        y_true, y_pred, labels,
        f"{prefix}_confusion_matrix.png",
        f"{prefix.capitalize()} Confusion Matrix"
    )

    return accuracy


def evaluate_vader_baseline(df):
    print("\\nEvaluating VADER baseline against rating-based labels...")
    y_true = df["sentiment_label"]
    y_pred = df["vader_label"]

    results_df = df[[TEXT_COL, RATING_COL, "sentiment_label", "vader_score", "vader_label"]].copy()
    results_df.to_csv("vader_predictions.csv", index=False)
    print("Saved: vader_predictions.csv")

    return evaluate_predictions(y_true, y_pred, prefix="vader")


def evaluate_trained_model(model, X_test, y_test):
    print("\\nTesting trained model...")
    y_pred = model.predict(X_test)

    results_df = pd.DataFrame({
        "cleaned_text": X_test.values,
        "actual_sentiment": y_test.values,
        "predicted_sentiment": y_pred
    })
    results_df.to_csv("test_predictions.csv", index=False)
    print("Saved: test_predictions.csv")

    accuracy = evaluate_predictions(y_test, y_pred, prefix="trained_model")

    plt.figure(figsize=(6, 4))
    plt.bar(["Trained Model Accuracy"], [accuracy])
    plt.ylim(0, 1)
    plt.title("Trained Model Accuracy")
    plt.ylabel("Score")
    plt.tight_layout()
    plt.savefig("trained_model_accuracy_chart.png")
    plt.close()
    print("Saved: trained_model_accuracy_chart.png")

    return accuracy


# -----------------------------
# Save model
# -----------------------------
def save_model(model):
    joblib.dump(model, MODEL_FILE)
    print(f"Saved: {MODEL_FILE}")


# -----------------------------
# Predict new reviews
# -----------------------------
def predict_new_reviews(model):
    new_reviews = [
        "This app is excellent and very easy to use",
        "Terrible experience, checkout keeps failing",
        "It is okay, not bad but not great either"
    ]

    new_reviews_cleaned = [clean_text(x) for x in new_reviews]
    predictions = model.predict(new_reviews_cleaned)

    prediction_df = pd.DataFrame({
        "Review_Text": new_reviews,
        "Cleaned_Text": new_reviews_cleaned,
        "Predicted_Sentiment": predictions
    })

    prediction_df.to_csv("new_review_predictions.csv", index=False)
    print("Saved: new_review_predictions.csv")
    print("\\nSample predictions:")
    print(prediction_df)


# -----------------------------
# Main
# -----------------------------
def main():
    df = load_and_prepare_data()

    # EDA / graphs
    plot_class_distribution(df)
    plot_review_length_distribution(df)
    plot_review_length_boxplot(df)
    plot_top_words(df, "positive")
    plot_top_words(df, "negative")
    plot_top_words(df, "neutral")

    # Baseline evaluation
    vader_accuracy = evaluate_vader_baseline(df)

    # Train/test model
    model, X_train, X_test, y_train, y_test = train_model(df)
    trained_model_accuracy = evaluate_trained_model(model, X_test, y_test)

    # Save model
    save_model(model)

    # Predict examples
    predict_new_reviews(model)

    # Summary file
    summary = pd.DataFrame({
        "method": ["VADER baseline", "TF-IDF + Logistic Regression"],
        "accuracy": [vader_accuracy, trained_model_accuracy]
    })
    summary.to_csv("model_comparison_summary.csv", index=False)
    print("Saved: model_comparison_summary.csv")

    print("\\nProcess completed successfully.")
    print(f"VADER Accuracy: {vader_accuracy:.4f}")
    print(f"Trained Model Accuracy: {trained_model_accuracy:.4f}")


if __name__ == "__main__":
    main()