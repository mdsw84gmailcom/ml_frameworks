from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("models/iris_model.joblib")


class IrisInput(BaseModel):
    features: list[float]


@app.get("/")
def root():
    return {"message": "Model API is running"}


@app.post("/predict")
def predict(data: IrisInput):
    print("Received:", data.features)
    X = np.array(data.features).reshape(1, 4)
    prediction = model.predict(X)[0]
    return {"prediction": int(prediction)}
