import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# Load dataset (LIAR)
df = pd.read_csv("data/fake_news.tsv", sep="\t", header=None)
df = df[[1, 2]]
df.columns = ["label", "text"]

# Binary labels
df = df[df['label'].isin(['true', 'false'])]
df['label'] = df['label'].map({'true': 1, 'false': 0})

df['clean_text'] = df['text'].apply(clean_text)

X = df['clean_text']
y = df['label']

# Tokenization
tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(X)

X_seq = tokenizer.texts_to_sequences(X)
X_pad = pad_sequences(X_seq, maxlen=200)

X_train, X_test, y_train, y_test = train_test_split(
    X_pad, y, test_size=0.2, random_state=42
)

# LSTM model
model = Sequential([
    Embedding(5000, 128, input_length=200),
    LSTM(128),
    Dense(1, activation='sigmoid')
])

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.fit(X_train, y_train, epochs=3, batch_size=64, validation_data=(X_test, y_test))

loss, acc = model.evaluate(X_test, y_test)
print("DL Model Accuracy:", acc)