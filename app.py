
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction")
st.write("Predict house prices using Decision Tree Regression.")

# Load dataset
@st.cache_data
def load_data():
    data = pd.read_csv("housing_price_dataset.csv")
    data.columns = data.columns.str.strip()
    data = data[['SquareFeet', 'Price']].dropna()
    return data

try:
    data = load_data()

    # Features and target
    X = data[['SquareFeet']]
    y = data['Price']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    # Model configuration
    st.sidebar.header("Model Settings")

    depth = st.sidebar.slider(
        "Maximum Tree Depth",
        min_value=1,
        max_value=20,
        value=5
    )

    model = DecisionTreeRegressor(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Predictions and evaluation
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    st.subheader("Dataset Overview")
    st.write(data.head())
    st.write("Dataset Shape:", data.shape)

    col1, col2 = st.columns(2)

    col1.metric("Mean Squared Error", f"{mse:,.2f}")
    col2.metric("R2 Score", f"{r2:.4f}")

    # User input
    st.subheader("Predict House Price")

    area = st.number_input(
        "Enter House Area (Square Feet)",
        min_value=1,
        max_value=100000,
        value=2100
    )

    if st.button("Predict Price"):
        prediction = model.predict(
            pd.DataFrame({'SquareFeet': [area]})
        )

        st.success(
            f"Predicted House Price: ₹{prediction[0]:,.2f}"
        )

    # Visualization
    st.subheader("House Area vs House Price")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        X_test['SquareFeet'],
        y_test,
        label="Actual Prices",
        alpha=0.5
    )

    ax.scatter(
        X_test['SquareFeet'],
        y_pred,
        label="Predicted Prices",
        alpha=0.5
    )

    ax.set_xlabel("Square Feet")
    ax.set_ylabel("House Price")
    ax.set_title("Actual vs Predicted House Prices")
    ax.legend()

    st.pyplot(fig)

except FileNotFoundError:
    st.error(
        "housing_price_dataset.csv not found. "
        "Place the dataset in the project folder."
    )

except Exception as e:
    st.error(f"An error occurred: {e}")
