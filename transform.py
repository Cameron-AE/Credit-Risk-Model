import pandas as pd 


df=pd.read_csv("Data/credit_risk.csv")
filtered_df = df[
    (df["Emp_length"] <= 40) &
    (df["Age"] <= 90)
]


filtered_df=filtered_df.dropna(subset="Rate")
filtered_df=filtered_df.drop(columns=["Id","Unnamed: 0"], errors="ignore")

filtered_df["Default"]=filtered_df["Default"].map({"Y":1,"N":0})




filtered_df.to_csv("Data/filtered_credit_risk.csv", index=False)


print(filtered_df.head())