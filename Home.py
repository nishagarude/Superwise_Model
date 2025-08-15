import streamlit as st 
import pandas as pd 
import matplotlib.pyplot as plt
import os 
from datasets import Dataset

st.title("Superwise Learning Model")


uploaded_file = st.file_uploader("📂 Upload a csv or Excel File",type=['csv','xlsx'])
if uploaded_file is not None:
    # step 2 : Read file into Dataframe
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
    st.session_state.df = df
    st.success("File uploaded successfully")
    st.dataframe(df.head())
    
     # Convert pandas DataFrame to Hugging Face Dataset 
    hf_dataset = Dataset.from_pandas(df)
    st.write("Hugging face Dataset loaded")
    st.write(hf_dataset)
    
    
if st.button(" Data Cleaning "):
   st.switch_page("pages/2_Data_Cleaning.py")

        
    