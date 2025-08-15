import streamlit as st 
from sklearn.model_selection import train_test_split
import pandas as pd

st.title("✂ Train-Test Split")

if "df" not in st.session_state:
    st.warning("Please upload a file first")
    if st.button ("Home"):
        st.switch_page("Home.py")
else:    
    df = st.session_state.df

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    target_col = st.selectbox("Select Target Column",df.columns)

    test_size = st.slider("Test Size(fraction)",0.1,0.5,0.2)

    if st.button("Split Dataset"):
        x = df.drop(columns=[target_col])
        y = df[target_col]
        X_train,x_test,y_train,y_test = train_test_split(x,y, test_size = test_size, random_state = 42)
    
        st.session_state.X_train = X_train
        st.session_state.x_test = x_test
        st.session_state.y_train  = y_train
        st.session_state.y_test  = y_test
        st.session_state.problem_type = "classification" if len(set(y)) < 20 and y.dtype != float else "regression"

        st.success(f"✅ Data split done. Problem type: {st.session_state.problem_type}")
          
        #st.success("Train-Test Split Completed")
      
       
    
        st.subheader("Dependent Variable - X")
        st.dataframe(X_train.head())
        
    
        st.subheader("Independant Variable - Y")
        st.dataframe(y_train.head())
        st.write(f"Traning set : X _ Train : {X_train.shape} ,  Y_Train : {y_train.shape} ")
        st.write(f"Testing set: X_Test : {x_test.shape}, Y_Test : {y_test.shape}")
    
    col1,col2 = st.columns(2)
    if col1.button("Home"):
        st.switch_page("Home.py")
    if col2.button("Go To Algoritham"):
        st.switch_page("pages/5_Algorithams.py")
