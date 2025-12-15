import streamlit as st
import joblib

model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

st.title("Fake News Detection System")

user_input = st.text_area("Enter a news article or headline")

if st.button("Predict"):
    transformed = vectorizer.transform([user_input])
    prediction = model.predict(transformed)[0]
    probability = model.predict_proba(transformed)[0]

    if prediction == 0:
        label = "Fake News"
    else:
        label = "Real News"

    st.write("Prediction:", label)
    st.write("Confidence:", max(probability))
