import streamlit as st
import pandas as pd
import tensorflow as tf
import joblib
import numpy as np

# Load the trained model
try:
    model = tf.keras.models.load_model('diabetes_model.h5')
    st.success("Model loaded successfully!")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop() # Stop the app if the model can't be loaded

# Load the fitted scaler
try:
    scaler = joblib.load('scaler.pkl')
    st.success("Scaler loaded successfully!")
except Exception as e:
    st.error(f"Error loading scaler: {e}")
    st.stop() # Stop the app if the scaler can't be loaded


# Assuming you know the feature names from your training data
# You can get these from X.columns in your training script before dropping the target
# Replace with your actual feature names
feature_names = ['HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke',
                 'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
                 'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
                 'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education',
                 'Income']

st.title('Diabetes Prediction Assistant')
st.write('Enter the health indicators below to predict the likelihood of diabetes.')

# Create input fields for each feature
input_data = {}
for feature in feature_names:
    # You might want to use different input types (e.g., st.checkbox for binary)
    # For simplicity, using number_input for all. Adjust as needed based on your features.
    if feature in ['HighBP', 'HighChol', 'CholCheck', 'Smoker', 'Stroke',
                   'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
                   'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'DiffWalk', 'Sex']:
        # Assuming binary features are 0 or 1
        input_data[feature] = st.selectbox(f'Select {feature}', options=[0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
    elif feature == 'BMI':
        input_data[feature] = st.number_input('Enter BMI', min_value=10.0, max_value=60.0, value=25.0) # Adjust range as needed
    elif feature in ['GenHlth', 'MentHlth', 'PhysHlth', 'Education', 'Income', 'Age']:
         # Assuming these are numerical/ordinal. Adjust min/max/value based on data.
         min_val, max_val, default_val = 1, 5, 3 # Example range, adjust based on your data description
         if feature == 'MentHlth' or feature == 'PhysHlth':
              min_val, max_val, default_val = 0, 30, 0 # Days of poor health
         elif feature == 'Age':
              min_val, max_val, default_val = 1, 13, 7 # Age categories
         elif feature == 'Education':
              min_val, max_val, default_val = 1, 6, 4 # Education categories
         elif feature == 'Income':
               min_val, max_val, default_val = 1, 8, 5 # Income categories
         input_data[feature] = st.number_input(f'Enter {feature}', min_value=min_val, max_value=max_val, value=default_val)
    else:
         input_data[feature] = st.number_input(f'Enter {feature}')


# Create a button to make predictions
if st.button('Predict Diabetes'):
    # Convert input data to a pandas DataFrame
    input_df = pd.DataFrame([input_data])

    # Scale the input data using the loaded scaler
    input_scaled = scaler.transform(input_df)

    # Make prediction
    prediction_prob = model.predict(input_scaled)
    prediction = (prediction_prob > 0.5).astype("int32")

    # Display the result
    st.subheader('Prediction Result:')
    if prediction[0] == 1:
        st.error('Based on the provided information, the model predicts a higher likelihood of having diabetes.')
    else:
        st.success('Based on the provided information, the model predicts a lower likelihood of having diabetes.')

    st.write(f'Prediction Probability: {prediction_prob[0][0]:.4f}')

st.sidebar.header('About')
st.sidebar.write('This application uses a trained neural network model to predict the likelihood of diabetes based on health indicators.')
st.sidebar.write('The model was trained on the Diabetes Health Indicators Dataset.')