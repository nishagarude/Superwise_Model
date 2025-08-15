import streamlit as st 
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

st.title("🧹 Data Cleaning ")

# Check the Null values 
if "df" not in st.session_state:
    st.warning("Please upload a file first")
    if st.button ("Home"):
        st.switch_page("Home.py")
    st.stop()
    
df = st.session_state.df 


null_counts = df.isnull().sum()
st.subheader("Null Values per Column")
st.write(null_counts)
    
#fig, ax = plt.subplots()
#null_counts.plot(kind = 'bar', ax=ax)
#ax.set_title("Null Values per column")
#ax.set_ylabel("Count")
#st.pyplot(fig)
    
# Remove Null Values
if st.button ("Remove Rows with Null Values"):
    df.dropna(inplace=True)
    st.session_state.df = df 
    st.success("Rows with null values removed")
    #st.dataframe(df.head())
    
    null_counts = df.isnull().sum()
    st.write(null_counts)
  
# Convert Categorical column into numeric

if st.button("Covert Categorical to Numeric (Label Encoding)"):
    cat_cols = df.select_dtypes(include=['object']).columns
    if len(cat_cols) > 0:
        le = LabelEncoder()
        for col in cat_cols:
            df[col] = le.fit_transform(df[col].astype(str))
        st.session_state.df = df
        st.success("Categorical columns converted using Label Encoding")
        st.dataframe(df.head())
    else:
        st.info("No Categorical Column Found. ")
        
# Drop The column Into dataset
st.subheader("Drop Columns")
col_to_drop = st.multiselect("Select columns to Drop", df.columns)
if st.button("Drop Selected Column"):
    if col_to_drop:
        df.drop(columns = col_to_drop, inplace = True)
        st.session_state.df = df
        st.success(f"Dropped columns : {col_to_drop}")
        st.dataframe(df.head())
    else:
        st.info("No Columns selected.")
        

    
# Link to another page

col1,col2 = st.columns(2)

if col1.button("Home"):
    st.switch_page("Home.py")

if col2.button("Go To Visualization"):
    st.switch_page("pages/3_Visulization.py")



