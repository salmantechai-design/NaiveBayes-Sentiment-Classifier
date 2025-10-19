# ============================
# Sentiment Analysis using Naive Bayes
# ============================

import nltk
from nltk.corpus import movie_reviews
import random
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score

# Download dataset if not already
nltk.download('movie_reviews')

# Prepare data
documents = [(list(movie_reviews.words(fileid)), category)
             for category in movie_reviews.categories()
             for fileid in movie_reviews.fileids(category)]

# Shuffle data
random.shuffle(documents)

# Convert words to sentences
texts = [" ".join(words) for words, label in documents]
labels = [label for words, label in documents]

# Convert text to numerical form
vectorizer = CountVectorizer(stop_words='english')
X = vectorizer.fit_transform(texts)

# Split into train & test sets
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

# Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

# Test model
y_pred = model.predict(X_test)

# Accuracy
acc = accuracy_score(y_test, y_pred)
print(f"🎯 Model Accuracy: {acc * 100:.2f}%")

# Test on your own text
custom = ["This movie was amazing!", "I hated the film, it was boring."]
custom_features = vectorizer.transform(custom)
predictions = model.predict(custom_features)

for text, sentiment in zip(custom, predictions):
    print(f"📝 Text: {text}")
    print(f"💬 Sentiment: {sentiment}")
    print("--------------")
