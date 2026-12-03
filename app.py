
import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# Professional Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #f0f4f8;
}

h1 {
    color: #16325c;
    text-align: center;
    font-size: 40px;
}

h2, h3 {
    color: #24527a;
}

.stButton > button {
    background-color: #16325c;
    color: white;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: bold;
    border: none;
}

.stButton > button:hover {
    background-color: #24527a;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #e1eaf5;
}

.stAlert {
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# Load Model
model = joblib.load("car_price_model.pkl")
model_columns = joblib.load("model_columns.pkl")


# Reset Function
def reset_form():
    for key in [
        "car_name",
        "car_year",
        "car_km",
        "fuel_type",
        "seller_type",
        "transmission",
        "previous_owner"
    ]:
        st.session_state.pop(key, None)


# Sidebar Navigation
st.sidebar.title("🚗 Car Predictor")
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Navigation",
    ["Home", "About Project", "How It Works"]
)

if menu == "Home":
    st.sidebar.success("Welcome to Car Price Prediction!")

elif menu == "About Project":
    st.sidebar.info(
        "This project uses Machine Learning "
        "to predict used car selling prices."
    )

elif menu == "How It Works":
    st.sidebar.info(
        "1. Enter car details.\n"
        "2. Click Predict Car Price.\n"
        "3. View the estimated price."
    )


# Welcome Section
st.title("🚗 Car Price Prediction System")

st.markdown("""
### Welcome to Smart Car Price Prediction!

Get an estimated selling price for your car using
Machine Learning.

Enter your car details below and discover its estimated
market value instantly.
""")

st.divider()


# About Prediction
st.header("🚘 About This Prediction")

st.info("""
This Machine Learning system predicts the estimated
selling price of a used car based on:

- Car name
- Manufacturing year
- Kilometres driven
- Fuel type
- Seller type
- Transmission
- Previous owner
""")


# Car Image Section
st.header("🚘 Explore Car Price Prediction")

st.image(
    "https://images.unsplash.com/photo-1492144534655-ae79c964c9d7",
    caption="Used Car Price Prediction System",
    use_container_width=True
)


# Car Details
st.header("🚗 Enter Car Details")

col1, col2 = st.columns(2)

with col1:

    car_name = st.selectbox(
        "Car Name",
        ["Maruti Swift", "Hyundai i20", "Honda City", "Toyota Innova"],
        key="car_name"
    )

    year = st.number_input(
        "Manufacturing Year",
        min_value=1990,
        max_value=2026,
        value=2018,
        key="car_year"
    )

    km_driven = st.number_input(
        "Kilometres Driven",
        min_value=0,
        max_value=500000,
        value=50000,
        key="car_km"
    )

    fuel = st.selectbox(
        "Fuel Type",
        ["Petrol", "Diesel", "CNG", "LPG"],
        key="fuel_type"
    )


with col2:

    seller_type = st.selectbox(
        "Seller Type",
        ["Individual", "Dealer", "Trustmark Dealer"],
        key="seller_type"
    )

    transmission = st.selectbox(
        "Transmission",
        ["Manual", "Automatic"],
        key="transmission"
    )

    owner = st.selectbox(
        "Previous Owner",
        [
            "First Owner",
            "Second Owner",
            "Third Owner",
            "Fourth & Above Owner",
            "Test Drive Car"
        ],
        key="previous_owner"
    )


# Prediction Buttons
st.divider()

col1, col2 = st.columns(2)

with col1:
    predict_button = st.button(
        "🚗 Predict Car Price",
        key="predict_button"
    )

with col2:
    st.button(
        "🔄 Reset Details",
        key="reset_button",
        on_click=reset_form
    )


# Prediction Section
if predict_button:

    input_data = pd.DataFrame([{
        "name": car_name,
        "year": year,
        "km_driven": km_driven,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner
    }])

    input_encoded = pd.get_dummies(
        input_data,
        dtype=int
    )

    input_encoded = input_encoded.reindex(
        columns=model_columns,
        fill_value=0
    )

    prediction = model.predict(input_encoded)

    st.divider()

    st.subheader("🎉 Your Car Price Prediction")

    st.markdown(
        f"""
        <div style="
            background-color: #16325c;
            padding: 30px;
            border-radius: 15px;
            text-align: center;
        ">
            <h3 style="color: white;">
                Estimated Selling Price
            </h3>
            <h1 style="color: #00ff99;">
                ₹{prediction[0]:,.0f}
            </h1>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.balloons()


# Professional Footer
st.divider()

st.markdown("""
<div style="text-align: center; color: gray; padding: 15px;">
    <h4>🚗 Smart Car Price Prediction</h4>
    <p>Powered by Machine Learning</p>
    <p>© 2026 Car Price Prediction System | All Rights Reserved</p>
</div>
""", unsafe_allow_html=True)