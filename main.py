import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
data = pd.read_csv("spam_ham_dataset.csv")
print(data.head())
X = data.drop('label', axis=1)
y = data['label']


from sklearn.feature_extraction.text import CountVectorizer

X = data['text']
y = data['label']

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
