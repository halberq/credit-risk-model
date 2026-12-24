# This Credit Risk project will utilize a logistic regression model to estimate the probability that a borrower defaults (breach of contract for a loan)
# using borrower and loan snapshot features (point-in-time record of a borrower and loan at the moment the data is captured,
# it also evaluates ranking power (AUC and KS) and odds ratios rather than treating deliquency, default, and charge-off/write-off as a binary classification problem. 

import numpy as np, pandas as pd                    # Numpy for arrays and vectorized math, Pandas for tabular data
from sklearn.compose import ColumnTransformer       # 
from sklearn.impute import SimpleImputer            
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df=pd.read_csv("credit_risk_dataset.csv").drop_duplicates()  # Drops duplicates
df=df[~(df.person_emp_length>70)]

num=["person_income", "person_emp_length",
    "loan_percent_income", "cb_person_cred_hist_length"]
cat=["person_home_ownership", "loan_intent", "cb_person_default_on_file"]

X_tr, X_te, y_tr, y_te=train_test_split(
    df[num+cat], df.loan_status, test_size=0.2,
    stratify=df.loan_status, random_state=42
)

prep=ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"),
                          StandardScaler()), num),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat)])
model=make_pipeline(prep, LogisticRegression(max_iter=1000))
model.fit(X_tr, y_tr)

p=model.predict_proba(X_te)[:, 1]
fpr, tpr, _ = roc_curve (y_te, p)
print(f"AUC: {roc_auc_score(y_te, p):.3f}")
print(f"KS: {np.max(tpr-fpr):.3f}")

coef=pd.DataFrame({"feature": prep.get_feature_names_out(),
                   "coef": model[-1].coef_[0]})
coef["odds_ratio"]=np.exp(coef.coef)
print(coef.sort_values("coef", ascending=False).to_string(index=False))

# AUC: 0.803 - When picking a random defaulter and non-defaulter, the model correctly gives the defaulter a higher risk score 80% of the time
# KS: 0.465 - Largest gap between true positive and false positive rates across cutoffs