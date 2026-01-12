features: Age,Income,Home,Emp_length,Intent,Amount,Rate,Percent_income,Cred_length<br><br>
Created a Credit Risk model that takes in the features listed above and predicts if a customer is likely to Default payments.<br>
Originally built the model using a Random Forest algorithm however was reaching a plateau on the performance of the model so I moved onto gradient boosting and it yielded better results. <br>


<br> Model configuration<br>
n_estimators=800<br>
learning_rate=0.03<br>
max_depth=3<br>
<br>
Metrics for Gradient Boosting:<br>
Threshold = 0.3<br>
              precision    recall  f1-score   support<br>
<br>
           0       0.99      0.80      0.89      4761<br>
           1       0.50      0.95      0.65       966<br>
<br>
    accuracy                           0.83      5727<br>
   macro avg       0.74      0.88      0.77      5727<br>
weighted avg       0.90      0.83      0.85      5727<br>
<br>
PR-AUC:0.523607333166813<br>

This model can catch individuals with a high risk of defaulting 95% of the time, <br>
However, this comes at the cost of a lower precision:<br>
only 50% of applicants flagged as high-risk actually default, meaning a significant number of safe applicants are incorrectly rejected.<br>
<br>
Given the class imbalance with our target values,PR-AUC was used as a primary evaluation metric.<br>
The PR-AUC value of randomly  guessing with this model is ~17.82%, given how the models PR-AUC metric is ~%52.36%,<br>
this indicates that the model is roughly 3X better than random guessing
