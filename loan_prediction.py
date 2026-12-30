import pandas as pd 
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report,average_precision_score
import joblib
df=pd.read_csv("D:/Loan predict/Loan-Approval-Prediction.csv")
df.head()
df.shape
df.info()
df.isnull().sum()
df.duplicated().sum()
df["Loan_Status"].value_counts()
num_col=df.select_dtypes(include="number").columns
cate_col=df.select_dtypes(include="str").columns
for col in num_col:
    df[col] = df[col].fillna(df[col].median())

for col in cate_col:
    df[col] = df[col].fillna(df[col].mode()[0])
df.isnull().sum()
df=df.drop("Loan_ID",axis=1)
X=df.drop("Loan_Status",axis=1)
y=df["Loan_Status"]
num_col=X.select_dtypes(include="number").columns
cate_col=X.select_dtypes(include="str").columns
preprocessor=ColumnTransformer(
    transformers=[("num",StandardScaler(),num_col),
                  ("cat",OneHotEncoder(),cate_col)])
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
X_train=preprocessor.fit_transform(X_train)
X_test=preprocessor.transform(X_test)
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
print(accuracy_score(y_test,y_pred))
print(confusion_matrix(y_test,y_pred))
print(classification_report(y_test,y_pred))
y_prob = model.predict_proba(X_test)
print(y_prob[:5])
joblib.dump(model, "D:/Loan predict/loan_model.pkl")

joblib.dump(preprocessor, "D:/Loan predict/preprocessor.pkl")