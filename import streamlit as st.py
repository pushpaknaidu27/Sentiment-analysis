import os

import streamlit as st
import requests
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import TweetTokenizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt

# Download NLTK data once when the app starts.
nltk.download("stopwords", quiet=True)

NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")

st.title("Real-Time Sentiment Monitoring Dashboard")

topic = st.text_input("Enter topic", "election")
api_key = st.text_input("News API key", value=NEWS_API_KEY, type="password")

if st.button("Fetch News"):
    if not api_key:
        st.warning("Please enter a valid News API key.")
        st.stop()

    # -----------------------
    # 1 DATA COLLECTION
    # -----------------------
    url = f"https://newsapi.org/v2/everything?q={topic}&apiKey={api_key}"

    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        st.error(f"Request failed while fetching news: {exc}")
        st.stop()
    except ValueError:
        st.error("The API response was not valid JSON.")
        st.stop()

    if data.get("status") == "error":
        st.error(f"API Error: {data.get('message', 'Unknown error')}")
        st.stop()

    articles = []
    for article in data.get("articles", []):
        title = article.get("title")
        if title:
            articles.append(title)

    if not articles:
        st.warning("No articles found for the entered topic.")
        st.stop()

    df = pd.DataFrame(articles, columns=["text"])

    st.subheader("Collected Headlines")
    st.dataframe(df)

    # -----------------------
    # 2 TEXT PREPROCESSING
    # -----------------------
    tokenizer = TweetTokenizer()
    stop_words = set(stopwords.words("english"))

    def clean_text(text):
        tokens = tokenizer.tokenize(str(text).lower())
        tokens = [w for w in tokens if w.isalpha()]
        tokens = [w for w in tokens if w not in stop_words]
        return " ".join(tokens)

    df["clean_text"] = df["text"].apply(clean_text)

    # -----------------------
    # 3 SENTIMENT ANALYSIS
    # -----------------------
    analyzer = SentimentIntensityAnalyzer()
    combined_text = " ".join(df["clean_text"])
    score = analyzer.polarity_scores(combined_text)

    if score["compound"] >= 0.05:
        overall_sentiment = "POSITIVE"
    elif score["compound"] <= -0.05:
        overall_sentiment = "NEGATIVE"
    else:
        overall_sentiment = "NEUTRAL"

    st.subheader("Overall Sentiment of All Headlines")
    st.write("Sentiment:", overall_sentiment)
    st.write("Score:", round(score["compound"], 3))

    # -----------------------
    # 4 MISINFORMATION DETECTION
    # -----------------------
    keywords = ["fake", "fraud", "rigged", "false"]

    def detect_misinformation(text):
        text_lower = str(text).lower()
        for word in keywords:
            if word in text_lower:
                return "Possible Misinformation"
        return "Not Misinformation"

    df["misinformation"] = df["clean_text"].apply(detect_misinformation)

    st.subheader("Misinformation Detection")
    st.dataframe(df[["text", "misinformation"]])

    # -----------------------
    # 5 SENTIMENT DISTRIBUTION
    # -----------------------
    positive = 0
    negative = 0

    for text in df["clean_text"]:
        s = analyzer.polarity_scores(text)["compound"]
        if s >= 0.05:
            positive += 1
        else:
            negative += 1

    fig, ax = plt.subplots()
    ax.bar(["Positive", "Negative"], [positive, negative])
    ax.set_title("Sentiment Distribution of Headlines")
    st.pyplot(fig)

    # -----------------------
    # 6 SAVE RESULTS
    # -----------------------
    df.to_csv("sentiment_results.csv", index=False)
    st.success("Results saved to sentiment_results.csv")

# Run with: python -m streamlit run "import streamlit as st.py"