# 🚀 Real-Time Customer Churn Predictor with Automated MLOps Pipeline

A production-oriented machine learning application that predicts customer churn using a trained MLflow model and exposes the prediction service through a FastAPI REST API.

The project integrates **MLflow, FastAPI, Docker, and Prometheus** to demonstrate an end-to-end MLOps workflow covering model packaging, API serving, containerization, and application monitoring.

---

## 📌 Project Overview

Customer churn prediction helps businesses identify customers who are likely to discontinue their services.

This project provides a real-time prediction API that:

1. Accepts customer information through a REST API.
2. Loads a trained customer-churn model packaged with MLflow.
3. Generates a churn prediction.
4. Returns the predicted churn label and probability.
5. Exposes Prometheus metrics for API monitoring.
6. Runs inside a Docker container for reproducible deployment.

---

## 🏗️ Architecture

```text
                    ┌──────────────────────┐
                    │      Client/User     │
                    └──────────┬───────────┘
                               │
                               │ HTTP POST /predict
                               ▼
                    ┌──────────────────────┐
                    │      FastAPI API     │
                    │                      │
                    │  /                  │
                    │  /predict           │
                    │  /metrics           │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │    MLflow Model      │
                    │  model/model.skops   │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Churn Prediction     │
                    │                      │
                    │ Label + Probability  │
                    └──────────────────────┘

                               │
                               ▼
                    ┌──────────────────────┐
                    │     Prometheus       │
                    │      Metrics         │
                    └──────────────────────┘

                    Docker Container
🛠️ Tech Stack
Technology	Purpose
Python	Core programming language
FastAPI	REST API development
Pydantic	Request validation
Pandas	Data processing
Scikit-learn	Machine learning
MLflow	Model packaging and management
Skops	Model serialization
Docker	Containerization
Prometheus	API/application monitoring
Git	Version control
GitHub	Source-code hosting
📂 Project Structure
Customer-Churn-MLOps-Agent/
│
├── api/
│   └── main.py
│
├── model/
│   ├── MLmodel
│   ├── conda.yaml
│   ├── model.skops
│   ├── python_env.yaml
│   ├── registered_model_meta
│   └── requirements.txt
│
├── data/
│
├── models/
│
├── monitoring/
│
├── notebooks/
│
├── src/
│
├── tests/
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── mlflow.db
└── requirements.txt
🤖 Machine Learning Pipeline

The project follows an end-to-end ML workflow:

Raw Customer Data
       │
       ▼
Data Preparation
       │
       ▼
Feature Processing
       │
       ▼
Model Training
       │
       ▼
Model Evaluation
       │
       ▼
MLflow Model Packaging
       │
       ▼
FastAPI Serving
       │
       ▼
Docker Deployment
       │
       ▼
Prometheus Monitoring
⚡ FastAPI Application

The API is implemented in:

api/main.py
Available Endpoints
GET /

Health/status endpoint.

Example response:

{
  "message": "Customer Churn Prediction API is running",
  "model": "CustomerChurnModel",
  "version": 1
}
POST /predict

Predicts whether a customer is likely to churn.

The API validates incoming data using a Pydantic model and passes the resulting DataFrame to the trained MLflow model.

Example response:

{
  "churn_prediction": 0,
  "churn_label": "No",
  "churn_probability": 0.4556
}

Where:

churn_prediction = 0 → Customer predicted not to churn
churn_prediction = 1 → Customer predicted to churn
churn_probability → Model's estimated churn probability
📊 Prometheus Monitoring

Prometheus instrumentation is integrated into the FastAPI application using:

prometheus-fastapi-instrumentator

Metrics are exposed through:

GET /metrics

Example metrics include:

http_requests_total
http_request_duration_seconds
http_request_size_bytes
http_response_size_bytes
process_cpu_seconds_total
process_resident_memory_bytes
python_gc_objects_collected_total

The application records API-level information such as:

Request count
HTTP method
Endpoint
HTTP status code
Request duration
Request/response size
Process metrics

For example:

http_requests_total{
    handler="/predict",
    method="POST",
    status="2xx"
}

This makes the API observable and provides a foundation for production monitoring.

🐳 Docker Deployment

The application is containerized using Docker.

Build the Docker Image

From the project root:

docker build -t customer-churn-mlops-agent .
Run the Container
docker run -d \
  --name customer-churn-prometheus \
  -p 8002:8000 \
  customer-churn-mlops-agent:latest

The API is then available at:

http://localhost:8002
🔍 Docker Testing
Test the Metrics Endpoint

PowerShell:

(Invoke-WebRequest -UseBasicParsing http://localhost:8002/metrics).Content

To inspect prediction metrics:

(Invoke-WebRequest -UseBasicParsing http://localhost:8002/metrics).Content |
Select-String 'handler="/predict"'

Example:

http_requests_total{
    handler="/predict",
    method="POST",
    status="2xx"
} 1.0

This confirms that Prometheus instrumentation is recording prediction requests.

🧪 API Testing

A prediction request can be sent to:

POST http://localhost:8002/predict

The request body must contain the customer attributes expected by the CustomerData Pydantic schema.

Example structure:

{
  "Gender": "Female",
  "Senior Citizen": "No",
  "Partner": "Yes",
  "Dependents": "No",
  "Tenure Months": 12,
  "Phone Service": "Yes",
  "Multiple Lines": "No",
  "Internet Service": "DSL",
  "Online Security": "No",
  "Online Backup": "Yes",
  "Device Protection": "No",
  "Tech Support": "No",
  "Streaming TV": "No",
  "Streaming Movies": "No",
  "Contract": "Month-to-month",
  "Paperless Billing": "Yes",
  "Payment Method": "Electronic check",
  "Monthly Charges": 50.0,
  "Total Charges": 600.0,
  "CLTV": 5000.0
}

Example output:

{
  "churn_prediction": 0,
  "churn_label": "No",
  "churn_probability": 0.4556
}
📦 MLflow Model

The trained model is packaged using MLflow.

The deployed model artifacts are stored in:

model/

Important files include:

model/
├── MLmodel
├── model.skops
├── conda.yaml
├── python_env.yaml
├── registered_model_meta
└── requirements.txt

The FastAPI application loads the model using:

mlflow.sklearn.load_model(str(MODEL_PATH))

This separates model serving from the training environment and allows the API to load the packaged model during container startup.

🔐 Input Validation

FastAPI uses Pydantic for request validation.

Example:

class CustomerData(BaseModel):
    Gender: str
    Tenure_Months: int = Field(alias="Tenure Months")
    Monthly_Charges: float = Field(alias="Monthly Charges")
    Total_Charges: float = Field(alias="Total Charges")

This helps ensure that incoming API requests follow the expected schema before reaching the ML model.

⚙️ Local Development
1. Clone the Repository
git clone https://github.com/palakpathekar3/Real-Time-Customer-Churn-Predictor-with-Automated-MLOps-Pipeline.git
cd Real-Time-Customer-Churn-Predictor-with-Automated-MLOps-Pipeline
2. Create a Virtual Environment

Windows:

python -m venv .venv

Activate it:

.venv\Scripts\Activate.ps1
3. Install Dependencies
python -m pip install -r requirements.txt
4. Start FastAPI
uvicorn api.main:app --reload

The API will be available at:

http://localhost:8000

Interactive Swagger documentation:

http://localhost:8000/docs
🐳 Recommended Docker Workflow

For a reproducible deployment:

docker build -t customer-churn-mlops-agent .

Then:

docker run -d \
  --name customer-churn-prometheus \
  -p 8002:8000 \
  customer-churn-mlops-agent:latest

Check the container:

docker ps

Check logs:

docker logs customer-churn-prometheus
📈 Monitoring Verification

After starting the container:

Client
  │
  ├── POST /predict
  │
  ▼
FastAPI
  │
  ▼
ML Model
  │
  ▼
Prediction

Then:

GET /metrics
       │
       ▼
Prometheus Instrumentator
       │
       ▼
HTTP request metrics

The implementation was verified with Docker by successfully recording:

handler="/predict"
method="POST"
status="2xx"
🧹 Git & Docker Hygiene

The project uses:

.gitignore

Used to prevent local development artifacts from being committed:

.venv/
__pycache__/
*.pyc
.env
.ipynb_checkpoints/
.vscode/
mlflow.db
notebooks/mlruns/
.dockerignore

Used to reduce unnecessary Docker build context:

.venv
__pycache__
*.pyc
.git
notebooks/mlruns
notebooks/mlflow.db
data/raw
🚀 MLOps Features

This project demonstrates several important MLOps practices:

✅ ML model packaging with MLflow
✅ Model serialization with Skops
✅ REST API deployment with FastAPI
✅ Pydantic input validation
✅ Docker containerization
✅ Prometheus API instrumentation
✅ HTTP request monitoring
✅ Git version control
✅ GitHub repository management
✅ Reproducible dependency management
🔮 Future Improvements

Possible next-stage improvements include:

 Add a dedicated Prometheus server
 Add Grafana dashboards
 Add CI/CD using GitHub Actions
 Add automated model validation
 Add automated testing with Pytest
 Add model performance monitoring
 Add data drift detection
 Add model drift detection
 Add Docker Compose configuration
 Deploy the API to a cloud platform
 Add centralized logging
 Add authentication and API security
🎯 Project Goal

The primary goal of this project is to demonstrate how a machine learning model can be transformed from a trained artifact into a deployable, containerized, observable ML service.

The project combines:

Machine Learning
      +
MLflow
      +
FastAPI
      +
Docker
      +
Prometheus
      =
MLOps Deployment
👩‍💻 Author

Palak Pathekar

B.Tech — Computer Science & Engineering (AI/ML)

GitHub:
https://github.com/palakpathekar3

LinkedIn:
https://www.linkedin.com/in/palak-pathekar-774469258/