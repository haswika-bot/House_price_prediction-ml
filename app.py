import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("house_price_model.pkl")

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# Title
st.title("🏠 House Price Prediction")

st.write(
    "Enter the house details below to estimate its price "
    "using Machine Learning."
)

# Input fields
st.header("Enter House Details")

area = st.number_input(
    "Area of House",
    min_value=1,
    value=1500
)

bedrooms = st.number_input(
    "Number of Bedrooms",
    min_value=1,
    value=3
)

bathrooms = st.number_input(
    "Number of Bathrooms",
    min_value=1,
    value=2
)

floors = st.number_input(
    "Number of Floors",
    min_value=1,
    value=2
)

year_built = st.number_input(
    "Year Built",
    min_value=1800,
    max_value=2026,
    value=2015
)

location = st.selectbox(
    "Location",
    ["Downtown", "Suburban"]
)

condition = st.selectbox(
    "House Condition",
    ["Excellent", "Good", "Fair"]
)

garage = st.selectbox(
    "Garage Availability",
    ["Yes", "No"]
)

# Prediction button
if st.button("Predict House Price"):

    input_data = pd.DataFrame({
        "Area": [area],
        "Bedrooms": [bedrooms],
        "Bathrooms": [bathrooms],
        "Floors": [floors],
        "YearBuilt": [year_built],
        "Location": [location],
        "Condition": [condition],
        "Garage": [garage]
    })

    prediction = model.predict(input_data)

    st.success("Prediction Completed!")

    st.subheader("Estimated House Price")

    st.write(f"## {prediction[0]:,.2f}")

    st.info(
        "This is an estimated price generated "
        "by the trained Machine Learning model."
    )
