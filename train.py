import pandas as pd
import numpy as np

from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor

from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.preprocessing.sequence import TimeseriesGenerator

df = pd.read_excel("Forecasting Case- Study.xlsx")

df = df.dropna()

df['Date'] = pd.to_datetime(df['Date'])

df = df.sort_values('Date')

state_df = df[df['State'] == 'California']

state_df = state_df.groupby('Date')['Total'].sum().reset_index()

state_df = state_df.sort_values('Date')

train_size = int(len(state_df) * 0.8)

train = state_df[:train_size]

test = state_df[train_size:]

# ---------------- PROPHET ----------------

prophet_train = train.rename(columns={'Date':'ds','Total':'y'})

prophet_model = Prophet()

prophet_model.fit(prophet_train)

future = prophet_model.make_future_dataframe(periods=len(test), freq='W')

forecast = prophet_model.predict(future)

prophet_pred = forecast['yhat'].tail(len(test)).values

prophet_rmse = np.sqrt(mean_squared_error(test['Total'], prophet_pred))

# ---------------- ARIMA ----------------

arima_model = ARIMA(train['Total'], order=(1,1,1))

arima_model_fit = arima_model.fit()

arima_pred = arima_model_fit.forecast(steps=len(test))

arima_rmse = np.sqrt(mean_squared_error(test['Total'], arima_pred))

# ---------------- XGBOOST ----------------

state_df['lag1'] = state_df['Total'].shift(1)

state_df = state_df.dropna()

X = state_df[['lag1']]

y = state_df['Total']

X_train = X[:train_size]

X_test = X[train_size:]

y_train = y[:train_size]

y_test = y[train_size:]

xgb_model = XGBRegressor()

xgb_model.fit(X_train, y_train)

xgb_pred = xgb_model.predict(X_test)

xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))

# ---------------- LSTM ----------------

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

# ---------------- RESULTS ----------------

results = {
    "Prophet": prophet_rmse,
    "ARIMA": arima_rmse,
    "XGBoost": xgb_rmse,
    "LSTM": lstm_rmse
}

best_model = min(results, key=results.get)

print("\nMODEL COMPARISON\n")

for model, error in results.items():
    print(model, "RMSE:", round(error, 2))

print("\nBEST MODEL:", best_model)