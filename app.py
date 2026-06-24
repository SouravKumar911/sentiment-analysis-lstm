from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import tensorflow as tf
import pickle

from tensorflow.keras.preprocessing.sequence import pad_sequences

app = FastAPI()

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)

model = tf.keras.models.load_model(
    "sentiment_lstm.h5"
)

with open(
    "tokenizer.pkl",
    "rb"
) as f:
    tokenizer = pickle.load(f)

MAX_LEN = 200


class Review(BaseModel):
    text: str


@app.get("/")
async def home():
    return FileResponse(
        "templates/index.html"
    )


@app.post("/predict")
async def predict(review: Review):

    seq = tokenizer.texts_to_sequences(
        [review.text]
    )

    pad = pad_sequences(
        seq,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    prediction = model.predict(
        pad,
        verbose=0
    )

    score = float(
        prediction[0][0]
    )

    if score >= 0.5:

        sentiment = "😊 Positive Review"
        confidence = score * 100

    else:

        sentiment = "😞 Negative Review"
        confidence = (1 - score) * 100

    return {
        "sentiment": sentiment,
        "confidence": round(confidence, 2)
    }