# End-to-End Time Series Forecasting System with API

## Objective
Forecast next 8 weeks of sales using historical sales data.

## Features
- Data preprocessing
- Missing value handling
- Time series forecasting
- Multiple model training
- Automatic best model selection
- REST API using FastAPI

## Models Implemented
1. ARIMA
2. Facebook Prophet
3. XGBoost
4. LSTM

## Feature Engineering
- Lag Features (t-1, t-7, t-30)
- Rolling Mean
- Rolling Standard Deviation
- Day of Week
- Month Feature
- Holiday Flag

## Validation
Time series train-test split without data leakage.

## API Endpoint
/forecast

## Run Project

### Run Forecasting
python train.py

### Run API
uvicorn app:app --reload

## Output
- RMSE comparison of all models
- Best model selection
- Forecast for next 8 weeks

## API Documentation

After running the API server:

uvicorn app:app --reload

Open the following URL in browser:

http://127.0.0.1:8000/docs

Use the interactive FastAPI Swagger UI to test the /forecast endpoint.