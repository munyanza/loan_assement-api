import pandas as pd 
import joblib 
import logging


# ============== LOGGING =================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("testing.log"),
        logging.StreamHandler()
    ]
)


# ================ PREDICT ==================

def predict():

    model = joblib.load("model.joblib")
    logging.info("Model loaded successfully")

    new_data = pd.DataFrame([{
        "person_age":25,
        "person_income":100000,
        "loan_amnt":30000,
        "loan_percent_income":3.0,
        "credit_score":300,
        "person_gender":'Male',
        "loan_intent":"EDUCATION"
    }])


    prediction = model.predict(new_data)[0]
    probabilty = model.predict_proba(new_data)[0]

    pre_default = probabilty[1] * 100
    pre_no_dafaule = probabilty[0] * 100

    result = "Default" if prediction == 1 else "Not Default"
    
    logging.info("============ PREDICTION RESULTS ==============")
    logging.info(f"Result: {result}")
    logging.info(f"Confidence (Default): {pre_default:.1f}")
    logging.info(f"Confidence (No Default): {pre_no_dafaule:.1f}")
    logging.info("===============================================")


if __name__ == "__main__":
    predict()