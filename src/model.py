import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def load_data(path="data/mail_data.csv"):
    df = pd.read_csv(path)
    df = df.fillna('')
    df['Category'] = df['Category'].map({'spam': 0, 'ham': 1})
    return df

def train_model(df):
    X = df['Message']
    Y = df['Category']

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=3
    )

    vectorizer = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)
    X_train_features = vectorizer.fit_transform(X_train)
    X_test_features = vectorizer.transform(X_test)

    model = LogisticRegression()
    model.fit(X_train_features, Y_train)

    return model, vectorizer, X_test_features, Y_test

def evaluate_model(model, X_test, Y_test):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(Y_test, predictions)
    return accuracy

def predict_email(model, vectorizer, email):
    features = vectorizer.transform([email])
    prediction = model.predict(features)
    return "SPAM" if prediction[0] == 0 else "NOT SPAM"