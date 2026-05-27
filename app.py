import streamlit as st
import numpy as np
import joblib

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Used Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# =====================================
# LOAD MODEL
# =====================================

model = joblib.load(
    "models/decision_tree_model.pkl"
)

encoders = joblib.load(
    "models/label_encoders.pkl"
)

# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>

.main-header{
    background:linear-gradient(
        135deg,
        #2563eb,
        #1d4ed8
    );
    padding:20px;
    border-radius:15px;
    text-align:center;
    color:white;
    margin-bottom:20px;
}

.prediction-box{
    padding:20px;
    border-radius:12px;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# HEADER
# =====================================

st.markdown("""
<div class="main-header">
<h1>🚗 Used Car Price Prediction</h1>
<p>Decision Tree Regressor with Hyperparameter Tuning</p>
</div>
""", unsafe_allow_html=True)

st.write(
    "Enter vehicle information and predict its estimated selling price."
)

# =====================================
# INPUT SECTION
# =====================================

col1, col2 = st.columns(2)

with col1:

    km_driven = st.number_input(
        "Kilometers Driven",
        min_value=0,
        value=50000
    )

    fuel = st.selectbox(
        "Fuel Type",
        list(
            encoders["fuel"].classes_
        )
    )

    seller_type = st.selectbox(
        "Seller Type",
        list(
            encoders["seller_type"].classes_
        )
    )

with col2:

    transmission = st.selectbox(
        "Transmission",
        list(
            encoders["transmission"].classes_
        )
    )

    owner = st.selectbox(
        "Owner",
        list(
            encoders["owner"].classes_
        )
    )

    car_age = st.slider(
        "Car Age (Years)",
        min_value=0,
        max_value=30,
        value=5
    )

# =====================================
# PREDICT BUTTON
# =====================================

if st.button(
    "Predict Selling Price",
    use_container_width=True
):

    try:

        # ==========================
        # ENCODE CATEGORICAL VALUES
        # ==========================

        fuel_encoded = encoders[
            "fuel"
        ].transform(
            [fuel]
        )[0]

        seller_encoded = encoders[
            "seller_type"
        ].transform(
            [seller_type]
        )[0]

        transmission_encoded = encoders[
            "transmission"
        ].transform(
            [transmission]
        )[0]

        owner_encoded = encoders[
            "owner"
        ].transform(
            [owner]
        )[0]

        # ==========================
        # EXACT FEATURE ORDER
        # SAME AS TRAINING.PY
        # ==========================

        sample = np.array([[
            km_driven,
            fuel_encoded,
            seller_encoded,
            transmission_encoded,
            owner_encoded,
            car_age
        ]])

        # ==========================
        # PREDICTION
        # ==========================

        prediction = model.predict(
            sample
        )[0]

        # ==========================
        # RESULT
        # ==========================

        st.markdown("---")

        st.success(
            f"Estimated Selling Price: ₹ {prediction:,.0f}"
        )

        st.subheader(
            "Vehicle Details"
        )

        st.write(
            f"Fuel Type: {fuel}"
        )

        st.write(
            f"Seller Type: {seller_type}"
        )

        st.write(
            f"Transmission: {transmission}"
        )

        st.write(
            f"Owner: {owner}"
        )

        st.write(
            f"Kilometers Driven: {km_driven:,}"
        )

        st.write(
            f"Car Age: {car_age} years"
        )

        with st.expander(
            "View Encoded Features"
        ):
            st.write(sample)

    except Exception as e:

        st.error(
            f"Prediction Error: {str(e)}"
        )