# This Credit Risk project will utilize a logistic regression model to estimate the probability that a borrower defaults (breach of contract for a loan)
# using borrower and loan snapshot features (point-in-time record of a borrower and loan at the moment the data is captured,
# it also evaluates ranking power (AUC and KS) and odds ratios rather than treating deliquency, default, and charge-off/write-off as a binary classification problem. 

import numpy as np, pandas as pd                    
from sklearn.compose import ColumnTransformer        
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

# Results (association, not causation. Values were calculated while holding other features constant per feature):
# AUC: 0.803 - When picking a random defaulter and non-defaulter, the model correctly gives the defaulter a higher risk score 80% of the time
# KS: 0.465 - Largest gap between true positive and false positive rates across cutoffs

# Coefficient determines the direction of odds (increase if positive coef, decrease if negative coef)
# Odds Ratio is the coefficient exponentiated. This determines by how much the odds of defaulting changes 

#                          feature      coef  odds_ratio
# cat__cb_person_default_on_file_Y  1.098495    2.999648 - Past default records involve high risk (nearly 3x increase in odds of defaulting)
#  cat__person_home_ownership_RENT  0.884857    2.422638 - Renters are likely to default 2.42x higher than others
#         num__loan_percent_income  0.877777    2.405545 - +1 standard deviation increase from the average in loan percent income increases the odds of default by 2.4x
# cat__person_home_ownership_OTHER  0.723634    2.061913 - Odds of a borrwer defaulting is 2.06x higher if they are in a non-standard living arrangement 
# cat__loan_intent_HOMEIMPROVEMENT  0.130804    1.139745 - If the borrower's intent for the loan is home improvement, the odds of them defaulting is 1.13x higher
#  num__cb_person_cred_hist_length -0.002149    0.997853 - Odds decrease 0.997x lower per +1 standard deviation of the borrower's credit history 
#           num__person_emp_length -0.061283    0.940557 - Employment length per +1 standard deviation decreases the odds of defaulting 0.94x lower
#         cat__loan_intent_MEDICAL -0.182335    0.833322 - If the intent of the loan was medical, the odds of defaulting decreases 0.83x lower
#               num__person_income -0.527553    0.590047 - The odds of defaulting decreases 0.59x lower per +1 increase in standard deviation of a person's income
#        cat__loan_intent_PERSONAL -0.540712    0.582333 - Loans for personal use likely don't default, odds decrease 0.58x lower
#       cat__loan_intent_EDUCATION -0.756583    0.469267 - Unlikely to default if intent was education
#         cat__loan_intent_VENTURE -0.905869    0.404191 - Unlikely to default if intent was venture
#   cat__person_home_ownership_OWN -1.232256    0.291634 - Unlikely to default if they are a home owner