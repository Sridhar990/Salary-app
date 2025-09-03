import streamlit as st
import joblib
import pandas as pd
import numpy as np
model=joblib.load("models.pkl")
le_depart=joblib.load("le_depart.pkl")
le_City=joblib.load("le_City.pkl")
le_name=joblib.load("le_name.pkl")

st.title("Salary prediction app")
st.write("Enter the employee details below to predict salary:")
department=st.text_input("Department","IT")
city=st.text_input("City","Paris")
name=st.text_input("Name","Eve")

input_df=pd.DataFrame({"Department":[department],
                       "City":[city],
                       "Name":[name]
                      })
input_df["Department"]=le_depart.transform([department])
input_df["City"]=le_City.transform([city])
input_df["Name"]=le_name.transform([name])

prediction=model.predict(input_df)[0]
st.success(f"salary_prediction:{prediction}")
