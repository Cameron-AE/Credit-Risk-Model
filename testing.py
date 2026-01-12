import pandas as pd
import my_library as ml


df=pd.read_csv("Data/filtered_credit_risk.csv")


ml.data_summary(df)

averages=df[["Rate","Income","Age"]].mean()
# print(averages)

class_variations=df[["Intent"]].value_counts()
# print(class_variations)