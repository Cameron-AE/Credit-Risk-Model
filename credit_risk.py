import pandas as pd 
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score, classification_report, average_precision_score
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

ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
encoded = ohe.fit_transform(x[["Home", "Intent"]])

encoded_df = pd.DataFrame(
    encoded,
    columns=ohe.get_feature_names_out(["Home", "Intent"])
)

# combine encoded columns with numerical features
x_encoded = pd.concat(
    [
        x.drop(columns=["Home", "Intent"]).reset_index(drop=True),
        encoded_df.reset_index(drop=True)
    ],
    axis=1
)
x_train,x_test,y_train,y_test=train_test_split(x_encoded,y, random_state=42, test_size=0.2)

model=RandomForestClassifier(n_estimators=800, random_state=42, class_weight="balanced")
model.fit(x_train,y_train)



y_pred=model.predict(x_test)







y_proba = model.predict_proba(x_test)[:, 1]

y_pred_035 = (y_proba >= 0.3).astype(int)
print("Threshold = 0.35")
print(classification_report(y_test, y_pred_035))


# --- Predict on new applicant input ------------------------

new_applicant = {
    "Age": 40,
    "Income": 400000,
    "Home": "RENT",
    "Emp_length": 20,
    "Intent": "PERSONAL",
    "Amount": 10000,
    "Rate": 14,
    "Percent_income": 0.21,
    "Cred_length": 5
}


input_df = pd.DataFrame([new_applicant])

# Encode categorical features 
encoded = ohe.transform(input_df[["Home", "Intent"]])

encoded_df = pd.DataFrame(
    encoded,
    columns=ohe.get_feature_names_out(["Home", "Intent"])
)

# Combine encoded + numeric features 
input_processed = pd.concat(
    [
        input_df.drop(columns=["Home", "Intent"]).reset_index(drop=True),
        encoded_df.reset_index(drop=True)
    ],
    axis=1
)

# Ensure column order matches training data
input_processed = input_processed[x_encoded.columns]

# --- Predict ---
threshold = 0.35

prob_default = model.predict_proba(input_processed)[0, 1]
default_pred = int(prob_default >= threshold)



accuracy_scores=accuracy_score(y_test,y_pred_035)
r_squared=r2_score(y_test,y_pred_035)
pr_auc=average_precision_score(y_test,y_proba)


print("\n=== Prediction for New Applicant ===")
for k, v in new_applicant.items():
    print(f"{k:15}: {v}")

print("\n--- Credit Risk Prediction ---")
print(f"Probability of Default : {prob_default:.3f}")
print(f"Predicted Default      : {default_pred}")
print("-------------------------")
print("Metrics")
print(f"Accuracy:{accuracy_scores}")
print(f"PR-AUC:{pr_auc}")