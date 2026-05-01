import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = pd.read_csv("house_data.csv")

data = data.dropna()
data.fillna(data.mean(), inplace=True)

X = data[['area', 'bedrooms', 'age']]
y = data['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

st.title("House Price Prediction")

area = st.number_input("Enter area")
bedrooms = st.number_input("Enter number of bedrooms")
age = st.number_input("Enter age of house")

if st.button("Predict Price"):
    new_data = pd.DataFrame([[area, bedrooms, age]], columns=['area', 'bedrooms', 'age'])
    prediction = model.predict(new_data)
    st.success(f"Predicted Price: {prediction[0]:.2f}")