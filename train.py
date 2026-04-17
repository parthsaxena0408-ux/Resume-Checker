import pandas as pd
from preprocess import preprocess
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.svm import LinearSVC
import numpy as np
import pickle
import os


def train():
    # 🔹 Load dataset
    df = pd.read_csv("../data/Resume.csv")

    texts = df['Resume_str'].astype(str)
    labels = df['Category']

    # 🔹 Preprocess
    texts = [preprocess(t) for t in texts]

    # 🔹 Train-test split
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    #  TUNED TF-IDF (better CV)
    vectorizer = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1,3),
        min_df=3,
        max_df=0.8,
        sublinear_tf=True
    )

    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    #  FINAL MODEL
    model = LinearSVC(
        class_weight='balanced',
        max_iter=5000
    )

    model.fit(X_train, y_train)

    #  Top-1 Accuracy
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    #  Top-2 Accuracy
    decision_scores = model.decision_function(X_test)
    top2_preds = np.argsort(decision_scores, axis=1)[:, -2:]

    correct = 0
    for i, true_label in enumerate(y_test):
        if true_label in model.classes_[top2_preds[i]]:
            correct += 1

    top2_acc = correct / len(y_test)

    print(f"Top-1 Accuracy: {acc * 100:.2f}%")
    print(f"Top-2 Accuracy: {top2_acc * 100:.2f}% ")

    #  Stratified Cross Validation (better CV)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X_all = vectorizer.transform(texts)

    scores = cross_val_score(model, X_all, labels, cv=cv)
    print(f"CV Accuracy: {scores.mean() * 100:.2f}%")

    # 🔹 Save model
    os.makedirs("../models", exist_ok=True)
    pickle.dump(model, open("../models/model.pkl", "wb"))
    pickle.dump(vectorizer, open("../models/vectorizer.pkl", "wb"))

    print(" Model trained & saved successfully!")


if __name__ == "__main__":
    train()