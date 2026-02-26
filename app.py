import streamlit as st
import pandas as pd
import pickle
import numpy as np
st.set_page_config(page_title="Sales Forecast Dashboard", layout="wide")

col_logo, col_title = st.columns([1, 5])

with col_logo:
    st.image("company_logo.png", width=120)

with col_title:
    st.title("Sales Forecasting & Business Intelligence Dashboard")
st.markdown("""
### 📊 Project Overview
This dashboard uses Machine Learning to forecast future sales 
based on historical patterns.

It helps businesses:
- Predict demand
- Reduce inventory risk
- Improve financial planning
- Support data-driven decisions
""")

model = pickle.load(open("sales_model.pkl","rb"))

data = pd.read_csv("sales_data.csv")
data['Date'] = pd.to_datetime(data['Date'])
data = data.sort_values('Date')

data['Day'] = data['Date'].dt.day
data['Month'] = data['Date'].dt.month
data['Lag_1'] = data['Sales'].shift(1)
data['Rolling_3'] = data['Sales'].rolling(3).mean()

data = data.dropna()

X = data[['Day','Month','Lag_1','Rolling_3']]

predictions = model.predict(X)

data['Predicted Sales'] = predictions
# KPI Section
latest_actual = data['Sales'].iloc[-1]
latest_predicted = data['Predicted Sales'].iloc[-1]
difference = latest_actual - latest_predicted

col1, col2, col3 = st.columns(3)

col1.metric("Latest Actual Sales", f"{latest_actual:.2f}")
col2.metric("Latest Predicted Sales", f"{latest_predicted:.2f}")
col3.metric("Prediction Error", f"{difference:.2f}")

st.line_chart(data[['Sales','Predicted Sales']])
st.dataframe(data.tail())
st.subheader("Sales Data with Predictions")
st.dataframe(data)

st.subheader("Sales Forecast Graph")
st.line_chart(data[['Sales', 'Predicted Sales']])