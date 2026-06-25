import pandas as pd 
from fastapi import FastAPI
from pydantic import BaseModel
import joblib 



app = FastAPI(title="LOAN APPROVAL PREDICTION API")

model = joblib.load("model.joblib")

class CustomerData(BaseModel):
    person_age: int
    person_income: int 
    loan_amnt: int
    loan_percent_income:float
    credit_score: int 
    person_gender: str 
    loan_intent: str

@app.get("/")
def home():
    return {"message: welcome to loan approval prediction api"}

@app.post("/predict")
def predict(data: CustomerData):

    df = pd.DataFrame([data.dict()])

    prediction = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])

    return {
        "Prediction": "Default" if prediction == 1 else "Not Default",
        "Probabity": round(probability, 4)
    }