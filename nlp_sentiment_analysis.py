"""
╔══════════════════════════════════════════════════════════╗
║   Muhammad Mubashir - NLP Module                        ║
║   Sentiment Analysis with TF-IDF & ML                  ║
╚══════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
import string
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. SAMPLE DATASET
# ─────────────────────────────────────────────
REVIEWS = [
    # Positive
    ("This product is absolutely amazing! Best purchase ever.", "positive"),
    ("Excellent quality, fast delivery. Highly recommended!", "positive"),
    ("I love this! Works perfectly and great value for money.", "positive"),
    ("Outstanding customer service and top-notch product quality.", "positive"),
    ("Very satisfied with my purchase. Will definitely buy again!", "positive"),
    ("Fantastic product, exceeded all my expectations!", "positive"),
    ("Great build quality and easy to use. Very happy!", "positive"),
    ("Perfect! Exactly what I needed. Fast shipping too.", "positive"),
    ("Super happy with this. Recommend to everyone!", "positive"),
    ("Five stars! Brilliant product, amazing experience.", "positive"),
    ("Wonderful product, works as described. Very pleased.", "positive"),
    ("Incredible value for the price. Highly satisfied!", "positive"),
    ("Best in class product. Very impressed with quality.", "positive"),
    ("Loved it! Everything was perfect from delivery to use.", "positive"),
    ("Superb quality and great packaging. Will order again.", "positive"),
    # Negative
    ("Terrible product. Broke after one day. Waste of money!", "negative"),
    ("Very disappointed. Does not work as advertised.", "negative"),
    ("Awful experience. Customer service was horrible.", "negative"),
    ("Poor quality, cheap material. Not worth the price at all.", "negative"),
    ("Do not buy this! Complete waste of time and money.", "negative"),
    ("Worst product I have ever bought. Total junk.", "negative"),
    ("Defective item received. Very unhappy with service.", "negative"),
    ("Nothing works properly. Returning immediately.", "negative"),
    ("Absolutely terrible. Broke within hours of use.", "negative"),
    ("Huge disappointment. Quality is very poor.", "negative"),
    ("Not as described. Looks nothing like the photos.", "negative"),
    ("Very bad experience. Will never shop here again.", "negative"),
    ("Cheap and flimsy. Stopped working after a week.", "negative"),
    ("Useless product. Complete fraud. Avoid at all costs.", "negative"),
    ("Pathetic quality. Customer support is non-existent.", "negative"),
    # Neutral
    ("Product is okay. Nothing special but does the job.", "neutral"),
    ("Average quality. Meets basic expectations nothing more.", "neutral"),
    ("It is fine for the price. Not great, not terrible.", "neutral"),
    ("Decent product. Could be better in some areas.", "neutral"),
    ("Works as expected. Average experience overall.", "neutral"),
    ("So-so product. Has some good and bad points.", "neutral"),
    ("Mediocre experience. Expected a bit more honestly.", "neutral"),
    ("Neither good nor bad. Just an average product.", "neutral"),
    ("It does what it says but nothing extraordinary.", "neutral"),
    ("Acceptable quality for the cost. No major complaints.", "neutral"),
]

# Augment dataset
def augment(reviews, factor=15):
    augmented = list(reviews)
    np.random.seed(42)
    for _ in range(factor):
        for text, label in reviews:
            words = text.split()
            if len(words) > 4:
                idx = np.random.randint(1, len(words)-1)
                new_words = words[:idx] + words[idx:]
                augmented.append((' '.join(new_words), label))
    return augmented


# ─────────────────────────────────────────────
# 2. TEXT PREPROCESSING
# ─────────────────────────────────────────────
class TextPreprocessor:
    def __init__(self):
        self.stop_words = {
            'a', 'an', 'the', 'is', 'it', 'in', 'on', 'at', 'to', 'for',
            'of', 'and', 'or', 'but', 'with', 'this', 'that', 'was', 'are',
            'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'could', 'should', 'may', 'might', 'shall', 'can', 'i',
            'my', 'me', 'we', 'our', 'you', 'your', 'they', 'their', 'its',
            'from', 'by', 'as', 'so', 'if', 'up', 'out', 'about', 'than',
            'into', 'through', 'after', 'over', 'also', 'very', 'just', 'all',
        }

    def clean(self, text):
        text = text.lower()
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'[^a-z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        tokens = [w for w in text.split() if w not in self.stop_words and len(w) > 2]
        return ' '.join(tokens)

    def transform(self, texts):
        return [self.clean(t) for t in texts]


# ─────────────────────────────────────────────
# 3. MODELS
# ─────────────────────────────────────────────
class SentimentAnalyzer:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.pipelines = {
            'Logistic Regression + TF-IDF': Pipeline([
                ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=5000,
                                          sublinear_tf=True)),
                ('clf',   LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
            ]),
            'Naive Bayes + Count': Pipeline([
                ('cv',  CountVectorizer(ngram_range=(1, 2), max_features=3000)),
                ('clf', MultinomialNB(alpha=0.5)),
            ]),
            'Random Forest + TF-IDF': Pipeline([
                ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=3000)),
                ('clf',   RandomForestClassifier(n_estimators=100, random_state=42,
                                                  n_jobs=-1)),
            ]),
        }
        self.best_pipeline = None
        self.best_name     = None

    def train(self, X_train, y_train, X_test, y_test):
        print("\n" + "=" * 60)
        print("🧠 SENTIMENT ANALYSIS — MODEL TRAINING")
        print("=" * 60)

        best_acc = 0
        self.results = {}
        for name, pipe in self.pipelines.items():
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            acc    = accuracy_score(y_test, y_pred)
            self.results[name] = acc
            print(f"\n  [{name}]")
            print(f"    Accuracy: {acc:.4f}")
            print(classification_report(y_test, y_pred,
                                        target_names=['negative', 'neutral', 'positive'],
                                        zero_division=0))
            if acc > best_acc:
                best_acc = acc
                self.best_pipeline = pipe
                self.best_name     = name

        print(f"\n🏆 Best: {self.best_name}  (Acc = {best_acc:.4f})")

    def predict(self, texts):
        cleaned = self.preprocessor.transform(texts)
        preds   = self.best_pipeline.predict(cleaned)
        probas  = self.best_pipeline.predict_proba(cleaned)
        return preds, probas

    def plot_results(self, X_test, y_test):
        import os; os.makedirs('visualizations', exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Muhammad Mubashir — Sentiment Analysis",
                     fontsize=13, fontweight='bold')

        # Accuracy comparison
        names = list(self.results.keys())
        accs  = list(self.results.values())
        short = ['LR+TF-IDF', 'NaiveBayes', 'RF+TF-IDF']
        bars  = axes[0].bar(short, accs, color=['#2196F3', '#4CAF50', '#FF9800'],
                            edgecolor='white', linewidth=1.5)
        for bar, val in zip(bars, accs):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                         f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
        axes[0].set_title('Model Accuracy Comparison')
        axes[0].set_ylabel('Accuracy')
        axes[0].set_ylim(0.5, 1.05)
        axes[0].grid(True, axis='y', alpha=0.3)

        # Confusion matrix
        y_pred = self.best_pipeline.predict(X_test)
        cm     = confusion_matrix(y_test, y_pred)
        import seaborn as sns
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['neg', 'neu', 'pos'],
                    yticklabels=['neg', 'neu', 'pos'],
                    ax=axes[1], linewidths=0.5)
        axes[1].set_title(f'Confusion Matrix\n({self.best_name})')
        axes[1].set_ylabel('Actual')
        axes[1].set_xlabel('Predicted')

        plt.tight_layout()
        plt.savefig('visualizations/sentiment_results.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("✅ NLP results saved → visualizations/sentiment_results.png")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Muhammad Mubashir — NLP Sentiment Analysis")
    print("=" * 60)

    # Data
    data   = augment(REVIEWS, factor=15)
    df     = pd.DataFrame(data, columns=['text', 'label'])
    df     = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"\n📦 Dataset: {len(df):,} samples")
    print(df['label'].value_counts().to_string())

    # Preprocess
    prep = TextPreprocessor()
    df['clean_text'] = prep.transform(df['text'])

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_text'], df['label'],
        test_size=0.2, stratify=df['label'], random_state=42)

    # Train
    analyzer = SentimentAnalyzer()
    analyzer.train(X_train, y_train, X_test, y_test)
    analyzer.plot_results(X_test, y_test)

    # Live demo
    print("\n" + "=" * 60)
    print("🎯 LIVE PREDICTION DEMO")
    print("=" * 60)
    test_reviews = [
        "Absolutely love this product! Best purchase I have made.",
        "Terrible quality. Broke immediately. Total waste of money.",
        "It is okay. Does what it is supposed to do I guess.",
        "Amazing experience! Will definitely recommend to friends.",
        "Very disappointed with this purchase. Not worth the price.",
    ]
    preds, probas = analyzer.predict(test_reviews)
    for review, pred, proba in zip(test_reviews, preds, probas):
        emoji = {'positive': '😊', 'negative': '😞', 'neutral': '😐'}
        conf  = max(proba) * 100
        print(f"\n  Review : {review[:55]}...")
        print(f"  Result : {emoji[pred]} {pred.upper()}  (confidence: {conf:.1f}%)")

    print("\n✅ NLP module complete!")


if __name__ == '__main__':
    main()
