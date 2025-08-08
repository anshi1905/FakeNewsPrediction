import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle
from sklearn.utils import resample

# Load datasets
true = pd.read_csv('True.csv')
fake = pd.read_csv('Fake.csv')

# Label data
true['label'] = 1
fake['label'] = 0

# Balance the dataset (optional but recommended)
min_len = min(len(true), len(fake))
true_balanced = resample(true, replace=False, n_samples=min_len, random_state=42)
fake_balanced = resample(fake, replace=False, n_samples=min_len, random_state=42)

# Combine and shuffle
news = pd.concat([true_balanced, fake_balanced], axis=0).sample(frac=1, random_state=42).reset_index(drop=True)

# Drop unnecessary columns
news = news.drop(['title', 'subject', 'date'], axis=1)

# Text cleaning function
def wordopt(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', "", text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Keep only letters and spaces
    text = re.sub(r'\s+', ' ', text).strip()  # Remove extra whitespace
    return text

# Apply cleaning
news['text'] = news['text'].apply(wordopt)

# Features and labels
x = news['text']
y = news['label']

# Split data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

# Vectorize text
vectorizer = TfidfVectorizer()
xv_train = vectorizer.fit_transform(x_train)
xv_test = vectorizer.transform(x_test)

# Train model
model = LogisticRegression()
model.fit(xv_train, y_train)

# Save model and vectorizer
with open('fake_news_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("✅ Model training complete and saved.")
