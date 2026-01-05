import streamlit as st
import pickle
import pandas as pd
import numpy as np
with open("rater_pickle.pkl", "rb") as obj:
  data=pickle.load(obj)
  model=data['model']
  encoder=data['encoder']
  session_list=data['Session_Duration_Minutes']
  page_list=data['Pages_Viewed']
  amount_list=data['Total_Amount']
  age_list=data['Age']

st.title('Customer Rating of Turkish online retail platform')

user_input = {
    'Session_Duration_Minutes': st.selectbox('Session Range Used (minutes)',session_list),
    'Age': st.selectbox('Customer Age Range',age_list),
    'Pages_Viewed': st.selectbox('Pages Viewed',page_list),
    'Total_Amount': st.selectbox('Amount Range',amount_list)
}

button=st.button('Predict Customer Rate')

if button:
  user_df = pd.DataFrame([user_input])
  user_one = encoder.transform(user_df)
  prediction = model.predict(user_one)
  st.write('Customer Rate mostly :',int(prediction[0]))
