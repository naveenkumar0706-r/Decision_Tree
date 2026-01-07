import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# App title
st.title("Decision Tree Classification App")
st.subheader("Buys Computer Dataset")

# Load dataset
df = pd.read_csv("decision_tree_dataset.csv")

# Show dataset
st.write("### Dataset Preview")
st.dataframe(df)

# Separate features and target
X = df.drop("Buys_Computer", axis=1)
y = df["Buys_Computer"]

# Encode categorical variables
X_encoded = pd.get_dummies(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.3, random_state=42
)

# Train Decision Tree model
model = DecisionTreeClassifier(criterion="entropy", random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

st.write("### Model Accuracy")
st.success(f"Accuracy: {accuracy:.2f}")

# Classification report
st.write("### Classification Report")
st.text(classification_report(y_test, y_pred))

# User input section
st.write("### Predict Buys Computer")

age = st.selectbox("Age", df["Age"].unique())
income = st.selectbox("Income", df["Income"].unique())
student = st.selectbox("Student", df["Student"].unique())
credit_rating = st.selectbox("Credit Rating", df["Credit_Rating"].unique())

# Create input dataframe
input_data = pd.DataFrame({
    "Age": [age],
    "Income": [income],
    "Student": [student],
    "Credit_Rating": [credit_rating]
})

# Encode input data
input_encoded = pd.get_dummies(input_data)

# Align columns with training data
input_encoded = input_encoded.reindex(columns=X_encoded.columns, fill_value=0)

# Prediction button
if st.button("Predict"):
    result = model.predict(input_encoded)
    st.success(f"Prediction: {result[0]}")
