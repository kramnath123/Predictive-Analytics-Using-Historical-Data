import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------------------------------------------
# Page Configuration
# ---------------------------------------------------

st.set_page_config(
    page_title="Predictive Analytics Dashboard",
    page_icon="📈",
    layout="wide"
)

# ---------------------------------------------------
# Dashboard Title
# ---------------------------------------------------

st.title("📈 Predictive Analytics Using Historical Data")
st.markdown("Forecast future sales trends using Machine Learning")

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

df = pd.read_csv("historical_data.csv")

# ---------------------------------------------------
# Features and Target
# ---------------------------------------------------

X = df[['Month']]
y = df['Sales']

# ---------------------------------------------------
# Train Model
# ---------------------------------------------------

model = LinearRegression()

model.fit(X, y)

# ---------------------------------------------------
# Predictions
# ---------------------------------------------------

df['Predicted Sales'] = model.predict(X)

# ---------------------------------------------------
# Future Forecast
# ---------------------------------------------------

future_months = pd.DataFrame({
    'Month': [21, 22, 23, 24, 25]
})

future_predictions = model.predict(future_months)

future_df = pd.DataFrame({
    'Month': future_months['Month'],
    'Forecasted Sales': future_predictions
})

# ---------------------------------------------------
# Model Evaluation
# ---------------------------------------------------

mae = mean_absolute_error(y, df['Predicted Sales'])
r2 = r2_score(y, df['Predicted Sales'])

# ---------------------------------------------------
# KPI Metrics
# ---------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Historical Sales", f"{df['Sales'].sum()}")

with col2:
    st.metric("Model Accuracy (R²)", f"{r2:.2f}")

with col3:
    st.metric("Mean Absolute Error", f"{mae:.2f}")

st.markdown("---")

# ---------------------------------------------------
# Historical vs Predicted Chart
# ---------------------------------------------------

chart_df = pd.DataFrame({
    'Month': df['Month'],
    'Actual Sales': df['Sales'],
    'Predicted Sales': df['Predicted Sales']
})

line_chart = px.line(
    chart_df,
    x='Month',
    y=['Actual Sales', 'Predicted Sales'],
    markers=True,
    title='Actual vs Predicted Sales'
)

st.plotly_chart(line_chart, use_container_width=True)

# ---------------------------------------------------
# Forecast Chart
# ---------------------------------------------------

forecast_chart = px.bar(
    future_df,
    x='Month',
    y='Forecasted Sales',
    title='Future Sales Forecast'
)

st.plotly_chart(forecast_chart, use_container_width=True)

# ---------------------------------------------------
# Historical Data Table
# ---------------------------------------------------

st.subheader("Historical Data")

st.dataframe(df)

# ---------------------------------------------------
# Forecast Data Table
# ---------------------------------------------------

st.subheader("Forecasted Future Sales")

st.dataframe(future_df)

# ---------------------------------------------------
# Download Button
# ---------------------------------------------------

csv = future_df.to_csv(index=False).encode('utf-8')

st.download_button(
    label="Download Forecast Data",
    data=csv,
    file_name='forecast_sales.csv',
    mime='text/csv'
)

# ---------------------------------------------------
# Footer
# ---------------------------------------------------

st.markdown("---")
st.markdown("Developed by Rahul | Predictive Analytics Project")
