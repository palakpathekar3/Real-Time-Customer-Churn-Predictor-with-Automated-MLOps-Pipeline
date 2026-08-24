from fastapi import FastAPI
from pydantic import BaseModel, Field
from prometheus_fastapi_instrumentator import Instrumentator
import pandas as pd
import mlflow
import mlflow.sklearn


# --------------------------------------------------
# MLflow Configuration
# --------------------------------------------------

from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "model"

model = mlflow.sklearn.load_model(str(MODEL_PATH))

# --------------------------------------------------
# FastAPI App
# --------------------------------------------------

app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn using MLflow model",
    version="1.0.0",
)

Instrumentator().instrument(app).expose(app)


# --------------------------------------------------
# Request Schema
# --------------------------------------------------

class CustomerData(BaseModel):

    Gender: str
    Senior_Citizen: str = Field(alias="Senior Citizen")
    Partner: str
    Dependents: str

    Tenure_Months: int = Field(alias="Tenure Months")

    Phone_Service: str = Field(alias="Phone Service")
    Multiple_Lines: str = Field(alias="Multiple Lines")
    Internet_Service: str = Field(alias="Internet Service")
    Online_Security: str = Field(alias="Online Security")
    Online_Backup: str = Field(alias="Online Backup")
    Device_Protection: str = Field(alias="Device Protection")
    Tech_Support: str = Field(alias="Tech Support")
    Streaming_TV: str = Field(alias="Streaming TV")
    Streaming_Movies: str = Field(alias="Streaming Movies")

    Contract: str

    Paperless_Billing: str = Field(alias="Paperless Billing")
    Payment_Method: str = Field(alias="Payment Method")

    Monthly_Charges: float = Field(alias="Monthly Charges")
    Total_Charges: float = Field(alias="Total Charges")
    CLTV: float


# --------------------------------------------------
# Health Check
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running",
        "model": "CustomerChurnModel",
        "version": 1,
    }


# --------------------------------------------------
# Prediction Endpoint
# --------------------------------------------------

@app.post("/predict")
def predict_churn(customer: CustomerData):

    data = customer.model_dump(by_alias=True)

    input_df = pd.DataFrame([data])

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    return {
        "churn_prediction": int(prediction),
        "churn_label": "Yes" if prediction == 1 else "No",
        "churn_probability": round(float(probability), 4),
    }