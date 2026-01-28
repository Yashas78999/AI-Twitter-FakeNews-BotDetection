import pandas as pd
import re
import nltk
import pickle

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# Load LIAR dataset (TSV)
df = pd.read_csv("data/fake_news.tsv", sep="\t", header=None)

# Select correct columns
# Column 1 -> label
# Column 2 -> statement (text)
df = df[[1, 2]]
df.columns = ["label", "text"]

print("Dataset preview:")
print(df.head())

# Convert labels to binary
# true labels -> 1, false labels -> 0
df = df[df['label'].isin(['true', 'false'])]
df['label'] = df['label'].map({'true': 1, 'false': 0})

# Clean text
df['clean_text'] = df['text'].apply(clean_text)

X = df['clean_text']
y = df['label']

# TF-IDF Vectorization
tfidf = TfidfVectorizer(max_features=5000)
X_vec = tfidf.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model
pickle.dump(model, open("ml_model.pkl", "wb"))
pickle.dump(tfidf, open("tfidf.pkl", "wb"))

print("\n✅ ML model trained and saved successfully")