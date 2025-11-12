import streamlit as st

import joblib as jb
import numpy as np
#st.set_page_config(
 #   page_title='driver churn prediction'
#)
st.title('🔍will your driver churn or not?')    #tell us the titl
st.write('enter the input value below 👇!')   #we can add discriptio
model = jb.load('clf.pkl')              #loading the mode we saved
features_name = [
    'Enter the driver ID :','Enter total business value :','Enter the age of the driver :','Enter the gender :','Enter education level :',
    'Enter the income :','Enter joining designation :','Enter the average grade :',
    'Enter the city number :','Enter increased income :','Enter quarterly rating :','Enter the rating :',
    'Enter the year :','Enter the month :','Enter the working day :'
]    

    
user_inputs = []
for feature in features_name:
     value = st.number_input(f'{feature}')
     user_inputs.append(value)

if st.button('predict'):
    data = np.array(user_inputs).reshape(1,-1)
    prediction = model.predict(data)
    st.success(prediction[0])
