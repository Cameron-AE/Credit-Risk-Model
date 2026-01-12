import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report,average_precision_score
from sklearn.preprocessing import OneHotEncoder

df=pd.read_csv("Data/filtered_credit_risk.csv")

x=df[["Age",
      "Income",
      "Home",
      "Emp_length",
      "Intent",
      "Amount",
      "Rate",
      "Percent_income",
      "Cred_length"]]

y=df["Default"]

#Encoding categorical features
ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore") 
encoded = ohe.fit_transform(x[["Home", "Intent"]])                 

encoded_df = pd.DataFrame(
    encoded,
    columns=ohe.get_feature_names_out(["Home", "Intent"])
)

x_encoded = pd.concat(
    [
        x.drop(columns=["Home", "Intent"]).reset_index(drop=True),
        encoded_df.reset_index(drop=True)
    ],
    axis=1
)

#Training Model
x_train,x_test,y_train,y_test=train_test_split(x_encoded,y, random_state=42,test_size=0.2)
model=GradientBoostingClassifier(n_estimators=800, learning_rate=0.03, max_depth=3,random_state=42) #n_estimators and learning rate can be tweaked for various performance changes

model.fit(x_train,y_train)

y_proba = model.predict_proba(x_test)[:, 1] #Get the predicted probabilities for the positive class from the model

y_pred_035 = (y_proba >= 0.3).astype(int) #Conver probabilities to binary predictions using 0.3 as the classification threshold
print("Threshold = 0.3")

print(classification_report(y_test, y_pred_035))
pr_auc=average_precision_score(y_test,y_proba)
print(f"PR-AUC:{pr_auc}")