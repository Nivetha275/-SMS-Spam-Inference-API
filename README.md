# Real-Time SMS Spam Detection API

A machine learning REST API that classifies SMS messages as Spam or Ham using TF-IDF and Logistic Regression.

## Features

- Real-time SMS spam prediction
- FastAPI REST API
- Prediction confidence and class probabilities
- Input validation using Pydantic
- Automated API tests using Pytest
- Docker configuration

## Tech Stack

- Python
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- FastAPI
- Uvicorn
- Pytest
- Docker

## Project Structure

SMS-Spam-Inference-API/
- app/
  - main.py
  - model.py
- models/
  - spam_model.pkl
  - tfidf_vectorizer.pkl
- tests/
  - test_api.py
- requirements.txt
- Dockerfile
- .dockerignore
- README.md

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API welcome message |
| GET | /health | Health check |
| POST | /predict | Predict SMS message |

## Example Request

POST /predict

{
    "message": "Congratulations! You won a free prize."
}

## Example Response

{
    "prediction": "Spam",
    "probability": 0.98,
    "spam_probability": 0.98,
    "ham_probability": 0.02
}

Note: Probability values above are illustrative.

## Run Locally

Install dependencies:

pip install -r requirements.txt

Start API:

uvicorn app.main:app --reload

Open API documentation:

http://127.0.0.1:8000/docs

## Run Tests

pytest -v

## Docker

Build image:

docker build -t sms-spam-api .

Run container:

docker run -p 8000:8000 sms-spam-api

## Model Details

- Algorithm: Logistic Regression
- Text preprocessing: TF-IDF
- Dataset: SMS Spam Collection TSV dataset
- Classes: Spam and Ham

## Testing Status

- Five automated API tests passed in Google Colab.
- Docker image build and container execution are not yet validated.

## Author

Nivetha
