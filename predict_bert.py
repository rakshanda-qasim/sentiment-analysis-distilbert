from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",
    model="models/distilbert_model"
)

def predict_sentiment_bert(text):

    result = classifier(text)[0]

    return result['label'], result['score']