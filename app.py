import streamlit as st
import pandas as pd
import numpy as np
import pickle

@st.cache_resource

def load_artifacts():
    with open("xgboost_demand_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("label_encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    return model, encoders

model, label_encoders = load_artifacts()

st.title("Demand Forecasting App")
st.header("Input Features")

price = st.number_input("Price", min_value= 0.0, value= 50.0)
discount = st.number_input("Discount (%)", min_value= 0, max_value= 100, value= 10)
inventory_level = st.number_input("Inventory Level", min_value= 0, value= 100)
promotion = st.selectbox("Promotion", [0,1])
competitor_pricing = st.number_input("Competitor Price", min_value= 0.0, value= 50.0)
category= st.selectbox(
    "Category",
    label_encoders["Category"].classes_.tolist()
)
seasonality = st.selectbox("Seasonality", ["Winter", "Spring", "Summer", "Autumn"])
weekday = st.selectbox("Weekday", ['Saturday', 'Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'])
region = st.selectbox("Region", ['North', 'South', 'East', 'West'])
sid = st.selectbox("Store ID", ['S001', 'S002', 'S003', 'S004', 'S005'])
pid = st.selectbox("Product ID" ,['P0001', 'P0002', 'P0003', 'P0004', 'P0005', 'P0006', 'P0007', 'P0008',
 'P0009', 'P0010', 'P0011', 'P0012', 'P0013', 'P0014', 'P0015', 'P0016',
 'P0017', 'P0018', 'P0019', 'P0020'])
epid = st.selectbox("Epidemic", ['Yes', 'No'])
epid = 0 if epid =='No' else 1

input_data = pd.DataFrame({
    "Price": [price],
    "Discount": [discount],
    "Inventory Level": [inventory_level],
    "Promotion": [promotion],
    "Competitor Pricing": [competitor_pricing],
    "Category": [category],
    "Seasonaloty": [seasonality],
    "Weekday": [weekday],
    "Region": [region],
    "Store ID": [sid],
    "Product ID": [pid],
    "Epidemic": [epid]
})

for col, encoder in label_encoders.items():
    if col in input_data.columns:
        input_data[col] = encoder.transform(input_data[col])

if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    st.success(f"Predicted Demand: {int(prediction)} Units")
