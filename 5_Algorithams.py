import streamlit as st
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.svm import SVC, SVR
from sklearn.metrics import accuracy_score, mean_squared_error, classification_report, confusion_matrix
import joblib 

st.set_page_config(page_title="Model Training", page_icon="🤖")

st.title("⚙️ Superwised Algoritham")

if "X_train" not in st.session_state:
    st.warning("Please Train The Model")
    if st.button ("Home"):
        st.switch_page("Home.py")
else:
    X_train = st.session_state.X_train
    x_test = st.session_state.x_test
    y_train = st.session_state.y_train
    y_test = st.session_state.y_test
    problem_type = st.session_state.problem_type

    results = {}
    
     # --- Logistic Regression Button ---
    if st.button("🚀 Run Logistic Regression"):
        if problem_type == "classification":
            model = LogisticRegression(max_iter=1000)
            model.fit(X_train, y_train)
            preds = model.predict(x_test)
            acc = accuracy_score(y_test, preds)
            cfm = confusion_matrix(y_test,preds)
            st.success(f"Confustion_Metrix : {cfm}")
            css = classification_report(y_test,preds)
            st.success(f"Classification_Report: {css}")
           # st.success(f"Accuracy Score : {acc}")
            st.success(f"Logistic Regression Accuracy: {acc:.4f}")
        else:
            st.error("❌ Logistic Regression is only for classification problems.")

    # --- Linear Regression Button ---
    if st.button("📈 Run Linear Regression"):
        if problem_type == "regression":
            model = LinearRegression()
            model.fit(X_train, y_train)
            preds = model.predict(x_test)
            rmse = mean_squared_error(y_test, preds, squared=False)
            st.success(f"Linear Regression RMSE: {rmse:.4f}")
        else:
            st.error("❌ Linear Regression is only for regression problems.")
            
    # ----- KNN Button -------
    if st.button("🤝 KNN"):
        if problem_type == "classification":
            model = KNeighborsClassifier()
            model.fit(X_train, y_train)
            preds = model.predict(x_test)
            st.success(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
        else:
            model = KNeighborsRegressor()
            model.fit(X_train, y_train)
            preds = model.predict(x_test)
            st.success(f"RMSE: {mean_squared_error(y_test, preds, squared=False):.4f}")
       

    # --- Decision Tree Button ---
    if st.button("🌳 Run Decision Tree"):
        if problem_type == "classification":
            model = DecisionTreeClassifier()
            model.fit(X_train, y_train)
            preds = model.predict(x_test)
            acc = accuracy_score(y_test, preds)
            st.success(f"Decision Tree Accuracy: {acc:.4f}")
        else:
            model = DecisionTreeRegressor()
            model.fit(X_train, y_train)
            preds = model.predict(x_test)
            rmse = mean_squared_error(y_test, preds, squared=False)
            st.success(f"Decision Tree RMSE: {rmse:.4f}")

    # --- Run All Models Button ---
    if st.button("⚡ Run All Models"):
        results = {}
        if problem_type == "classification":
            models = {
                "🤖 Logistic Regression": LogisticRegression(max_iter=1000),
                "🌳 Decision Tree": DecisionTreeClassifier(),
                "🤝 KNN": KNeighborsClassifier(),
                "🌲 Random Forest": RandomForestClassifier(),
                #"🚀 Gradient Boosting": GradientBoostingClassifier(),
                #"📐 SVM": SVC()
            }
            for name, model in models.items():
                model.fit(X_train, y_train)
                preds = model.predict(x_test)
                results[name] = round(accuracy_score(y_test, preds), 4)
            st.subheader("📊 Accuracy Scores")
            st.write(results)

        else:
            models = {
                "🤖 Logistic Regression": LogisticRegression(max_iter=1000),
                "🌳 Decision Tree": DecisionTreeClassifier(),
                "🤝 KNN": KNeighborsClassifier(),
                "🌲 Random Forest": RandomForestClassifier(),
                #"Gradient Boosting Regressor": GradientBoostingRegressor()
            }
            for name, model in models.items():
                model.fit(X_train, y_train)
                preds = model.predict(x_test)
                results[name] = round(mean_squared_error(y_test, preds, squared=False), 4)
            st.subheader("📊 RMSE Scores (Lower is better)")
            st.write(results)
            
            
    # Save model as pickle
            joblib.dump(model,"app_model.pkl")
            st.success("Model saved as app_model.pkl")

       
            
    

    