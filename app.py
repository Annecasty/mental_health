import pandas as pd
import streamlit as st
import joblib

#loading the model and scaler
model = joblib.load('rf_top10.pkl')
scaler = joblib.load('scaler.pkl')
names = joblib.load('features.pkl')

st.title("Mental Health Prediction App")
st.write("This app predicts the likelihood of mental health issues based on user input.")
st.write("Please fill in the following details:")

#input fields
abnormal_short_term_variability = st.number_input("Abnormal Short Term Variability", min_value=0.0, max_value=100.0, value=50.0)
histogram_mean = st.number_input("Histogram Mean", min_value=50.0, max_value=200.0, value=70.0)
percentage_of_time_with_abnormal_long_term_variability = st.number_input("Percentage of Time with Abnormal Long Term Variability", min_value=0.0, max_value=100.0, value=20.0)
mean_value_of_short_term_variability = st.number_input("Mean Value of Short Term Variability", min_value=0.0, max_value=10.0, value=3.0)
mean_value_of_long_term_variability = st.number_input("Mean Value of Long Term Variability", min_value=0.0, max_value=70.0, value=30.0)
prolongued_decelerations = st.number_input("Prolongued Decelerations", min_value=0.0, max_value=0.009, value=0.002, format="%.3f")
baseline_value = st.number_input("Baseline Value", min_value=70.0, max_value=200.0, value=120.0)
accelerations = st.number_input("Accelerations", min_value=0.0, max_value=0.03, value=0.01, format="%.3f")
uterine_contractions = st.number_input("Uterine Contractions", min_value=0.0, max_value=0.019, value=0.01, format="%.3f")
histogram_number_of_peaks = st.number_input("Histogram Number of Peaks", min_value=0.0, max_value=25.0, value=5.0)

#creating a dataframe for the model
input_data = pd.DataFrame([{
    'Abnormal_Short_Term_Variability': abnormal_short_term_variability,
    'Histogram_Mean': histogram_mean,
    'Percentage_of_time_with_abnormal_long_term_variability': percentage_of_time_with_abnormal_long_term_variability,
    'Mean_Value_of_Short_Term_Variability': mean_value_of_short_term_variability,
    'Mean_Value_of_Long_Term_Variability': mean_value_of_long_term_variability,
    'Prolongued_Decelerations': prolongued_decelerations,
    'Baseline_Value': baseline_value,
    'Accelerations': accelerations,
    'Uterine_Contractions': uterine_contractions,
    'Histogram_Number_of_Peaks': histogram_number_of_peaks
    }], columns=names)

try:
   input_data_scaled = scaler.transform(input_data[names])
except ValueError:

    scaler_feature_names = scaler.feature_names_in_ if hasattr(scaler, 'feature_names_in_') else None

    if scaler_feature_names is not None:
        full_input_data = pd.DataFrame(0, index=[0], columns=scaler_feature_names)

        for feature in names:
            if feature in full_input_data.columns:
                full_input_data[feature] = input_data[feature].iloc[0]

    full_scaled = scaler.transform(full_input_data)

    names_indices = [list(scaler_feature_names).index(feature) for feature in names if feature in scaler_feature_names]
    input_data_scaled = full_scaled[:, names_indices]

    input_data_scaled = input_data[names].values

#making prediction
if st.button("Predict Fetus Status"):
    prediction = model.predict(input_data_scaled)
    if prediction[0] == 1:
        result = 'healthy'
    elif prediction[0] == 2:
        result = 'at risk'
    else:
        result = 'in distress'
    
    st.success(f"The fetus is: {result}")