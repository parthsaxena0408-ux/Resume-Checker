import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

stop_words = set(stopwords.words('english'))

custom_stopwords = {
    "resume","cv","objective","summary","experience",
    "education","project","projects","skills"
}

stop_words = stop_words.union(custom_stopwords)

lemmatizer = WordNetLemmatizer()


def preprocess(text):
    text = text.lower()

    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'[^a-z0-9\+\.\#\s]', ' ', text)

    words = word_tokenize(text)

    words = [
        lemmatizer.lemmatize(w)
        for w in words
        if w not in stop_words and len(w) > 2
    ]

    return " ".join(words)