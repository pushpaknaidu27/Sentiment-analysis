import streamlit as st
import requests
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import TweetTokenizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt

# download stopwords
nltk.download("stopwords")

# NEWS API KEY
API_KEY = "YOUR_NEWS_API_KEY"

st.title("Real-Time Sentiment Monitoring Dashboard")

topic = st.text_input("Enter topic", "election")

if st.button("Fetch News"):

    # -----------------------
    # 1 DATA COLLECTION
    # -----------------------
    url = f"https://newsapi.org/v2/everything?q={topic}&apiKey=2c08dee92e7246a7a4ebaedc26f001e3"

    response = requests.get(url)

    data = response.json()

    if "articles" not in data:
        st.error("API Error: " + str(data))
        st.stop()

    articles = []

    for article in data["articles"]:
        if article["title"] is not None:
            articles.append(article["title"])

    df = pd.DataFrame(articles, columns=["text"])

    st.subheader("Collected Headlines")
    st.dataframe(df)

    # -----------------------
    # 2 TEXT PREPROCESSING
    # -----------------------
    tokenizer = TweetTokenizer()
    stop_words = set(stopwords.words("english"))

    def clean_text(text):

        tokens = tokenizer.tokenize(text.lower())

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

        for word in keywords:
            if word in text:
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


## python -m streamlit run news_dashboard.py