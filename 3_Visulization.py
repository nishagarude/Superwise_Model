import streamlit as st 
import matplotlib.pyplot as plt

st.title("📊 Data Visulization")

if "df" not in st.session_state:
    st.warning("Please upload a file first")
    if st.button ("Home"):
        st.switch_page("Home.py")
else:
    df = st.session_state.df
    numeric_cols = df.select_dtypes(include = 'number').columns
    
    if len(numeric_cols) == 0:
        st.info("No numeric columns found for visulization")
    else:
        selected_col = st.selectbox("Select a numeric column",numeric_cols)
        fig, ax = plt.subplots()
        df[selected_col].hist(ax=ax, bins=20)
        ax.set_title(f"Histogram of {selected_col}")
        ax.set_xlabel(selected_col)
        ax.set_ylabel("Frequency")
        st.pyplot(fig)
        
    col1,col2 = st.columns(2)
    if col1.button("Home"):
        st.switch_page("Home.py")
    if col2.button("Go To Model Selection"):
        st.switch_page("pages/4_Model_Selection.py")