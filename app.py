import streamlit as st
import pandas as pd
import joblib
st.title("LOAN APPROVAL PREDICTION")
st.subheader("Enter Applicanat details")
model=joblib.load("loan_model.pkl")
preprocessor=joblib.load("preprocessor.pkl")
name=st.text_input("Name:")
gender=st.selectbox("Gender",["-","Male","Female"])
married_status=st.selectbox("Married",["-","Yes","No"])
dependents=st.selectbox("Number of Dependents",["0","1","2","3+"])
education=st.selectbox("Education",["-","Graduate","Not Graduate"])
self_employeed=st.selectbox("Self Employeed",["-",'Yes',"No"])
applicant_income=st.number_input("Applicant Income",min_value=0)
applicant_income=applicant_income/100
coapplicant_income=st.number_input("Coapplicant Income",min_value=0)
coapplicant_income=coapplicant_income / 100
loan_amount=st.number_input("Loan Amount",min_value=0)
loan_amount=loan_amount/1000
loan_amount_term=st.number_input("Loan Amount Term (years)",min_value=1)
loan_amount_term=loan_amount_term*12
credit_history=st.selectbox("Credit History",["-",'0',"1"])
property_area=st.selectbox("Property Area",["-","Urban","Rural","Semiurban"])
if st.button("PREDICT LOAN STATUS"):
    if "-" in [gender, married_status, education,self_employeed, credit_history, property_area]:
        st.warning("Please select all required details.")
    else:
        st.write("Applicant details submitted successfully")
        input_data={
            "Gender":gender,
            "Married":married_status,
            "Dependents":dependents,
            "Education":education,
            "Self_Employed":self_employeed,
            "ApplicantIncome":applicant_income,
            "CoapplicantIncome":coapplicant_income,
            "LoanAmount":loan_amount,
            "Loan_Amount_Term":loan_amount_term,
            "Credit_History":float(credit_history),
            "Property_Area":property_area
            }
        df=pd.DataFrame([input_data])
        processed_data=preprocessor.transform(df)
        prediction=model.predict(processed_data)[0]
        if prediction=="Y":
            st.success("APPROVED")
        else:
            st.error("REJECTED")
