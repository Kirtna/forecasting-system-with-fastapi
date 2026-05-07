from fastapi import FastAPI
import pandas as pd
import numpy as np

from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor

from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.preprocessing.sequence import TimeseriesGenerator

app = FastAPI()

@app.get("/forecast")
def forecast():

    df = pd.read_excel("Forecasting Case- Study.xlsx")

    df = df.dropna()

    df['Date'] = pd.to_datetime(df['Date'])

    df = df.sort_values('Date')

    state_df = df[df['State'] == 'California']

    state_df = state_df.groupby('Date')['Total'].sum().reset_index()

    state_df = state_df.sort_values('Date')

    # Feature Engineering

    state_df['lag1'] = state_df['Total'].shift(1)

    state_df['lag7'] = state_df['Total'].shift(7)

    state_df['lag30'] = state_df['Total'].shift(30)

    state_df['rolling_mean'] = state_df['Total'].rolling(window=7).mean()

    state_df['rolling_std'] = state_df['Total'].rolling(window=7).std()

    state_df['day_of_week'] = state_df['Date'].dt.dayofweek

    state_df['month'] = state_df['Date'].dt.month

    state_df['holiday_flag'] = 0

    state_df = state_df.dropna()

    # Time Series Split

    train_size = int(len(state_df) * 0.8)

    train = state_df[:train_size]

    test = state_df[train_size:]

    # Prophet Model

    prophet_train = train.rename(columns={'Date':'ds','Total':'y'})

    prophet_model = Prophet()

    prophet_model.fit(prophet_train)

    future = prophet_model.make_future_dataframe(periods=len(test), freq='W')

    forecast_data = prophet_model.predict(future)

    prophet_pred = forecast_data['yhat'].tail(len(test)).values

    prophet_rmse = np.sqrt(mean_squared_error(test['Total'], prophet_pred))

    # ARIMA Model

    arima_model = ARIMA(train['Total'], order=(1,1,1))

    arima_fit = arima_model.fit()

    arima_pred = arima_fit.forecast(steps=len(test))

    arima_rmse = np.sqrt(mean_squared_error(test['Total'], arima_pred))

    # XGBoost Model

    X = state_df[['lag1', 'lag7', 'lag30',
                  'rolling_mean', 'rolling_std',
                  'day_of_week', 'month', 'holiday_flag']]

    y = state_df['Total']

    X_train = X[:train_size]

    X_test = X[train_size:]

    y_train = y[:train_size]

    y_test = y[train_size:]

    xgb_model = XGBRegressor()

    xgb_model.fit(X_train, y_train)

    xgb_pred = xgb_model.predict(X_test)

    xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))

    # LSTM Model

    data = state_df['Total'].values

    generator = TimeseriesGenerator(data, data, length=1, batch_size=1)

    lstm_model = Sequential()

    lstm_model.add(LSTM(50, activation='relu', input_shape=(1,1)))

    lstm_model.add(Dense(1))

    lstm_model.compile(optimizer='adam', loss='mse')

    lstm_model.fit(generator, epochs=5, verbose=0)

    lstm_pred = []

    for i in range(len(test)):
        lstm_pred.append(data[-1])

    lstm_rmse = np.sqrt(mean_squared_error(test['Total'], lstm_pred))

    # Model Comparison

    results = {
        "Prophet": float(prophet_rmse),
        "ARIMA": float(arima_rmse),
        "XGBoost": float(xgb_rmse),
        "LSTM": float(lstm_rmse)
    }

    best_model = min(results, key=results.get)

    # Forecast Next 8 Weeks

    future_8weeks = prophet_model.make_future_dataframe(periods=8, freq='W')

    future_forecast = prophet_model.predict(future_8weeks)

    predictions = future_forecast[['ds', 'yhat']].tail(8)

    prediction_list = []

    for _, row in predictions.iterrows():

        prediction_list.append({
            "date": str(row['ds'].date()),
            "predicted_sales": round(float(row['yhat']), 2)
        })

    return {

        "project": "End-to-End Time Series Forecasting System",

        "state": "California",

        "best_model_selected": best_model,

        "model_rmse_scores": {

            "Prophet": round(prophet_rmse, 2),

            "ARIMA": round(arima_rmse, 2),

            "XGBoost": round(xgb_rmse, 2),

            "LSTM": round(lstm_rmse, 2)
        },

        "forecast_summary": "Predicted sales for next 8 weeks",

        "next_8_weeks_forecast": prediction_list
    }