"""SoloFinance | Run from the project directory."""
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score, confusion_matrix
from threadpoolctl import threadpool_limits

seed=42
data=pd.read_csv("Loan.csv")
excluded="ApplicationDate Age EducationLevel MaritalStatus NumberOfDependents RiskScore BaseInterestRate InterestRate MonthlyLoanPayment TotalDebtToIncomeRatio".split()
X=data.drop(columns=excluded+["LoanApproved"])
y=data.LoanApproved
assert not X.duplicated().any() and not X.isna().any().any()
a,b,c,d=train_test_split(X,y,test_size=.2,random_state=seed,stratify=y)
folds=list(StratifiedKFold(5,shuffle=True,random_state=seed).split(a,c))
cats=["EmploymentStatus","HomeOwnershipStatus","LoanPurpose"]
prep=ColumnTransformer([("num",StandardScaler(),[k for k in a if k not in cats]),
                        ("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cats)],verbose_feature_names_out=False)
metrics=["AP","F1","Precision","Recall"]
def scores(t,p,h):
    z=p>=h
    return [average_precision_score(t,p)]+[f(t,z,zero_division=0) for f in (f1_score,precision_score,recall_score)]

def run():
    models=[
        ("Dummy",DummyClassifier(strategy="most_frequent"),{}),
        ("Logit",LogisticRegression(max_iter=1500),dict(C=[.01,.1,1,10])),
        ("Tree",DecisionTreeClassifier(random_state=seed),dict(max_depth=[3,5,10,None],min_samples_leaf=[1,5,10,20])),
        ("Forest",RandomForestClassifier(n_estimators=80,random_state=seed),dict(min_samples_leaf=[1,5])),
        ("Extra",ExtraTreesClassifier(n_estimators=80,random_state=seed),dict(min_samples_leaf=[1,5]))]
    fitted=[]
    with threadpool_limits(limits=1):
        for name,model,grid in models:
            for k in (["all",15] if grid else ["all"]):
                start=perf_counter()
                pipe=Pipeline([("prep",prep),("select",SelectKBest(f_classif,k=k)),("model",model)])
                params={"model__"+key:v for key,v in grid.items()}
                if grid: params["model__class_weight"]=[None,"balanced"]
                search=GridSearchCV(pipe,params,cv=folds,scoring="average_precision",error_score="raise").fit(a,c)
                best=search.best_estimator_
                p=cross_val_predict(best,a,c,cv=folds,method="predict_proba")[:,1]
                pr,re,ts=precision_recall_curve(c,p)
                h=ts[np.argmax((2*pr*re/(pr+re+1e-15))[:-1])] if grid else .5
                cv=np.array([scores(c.iloc[j],p[j],h) for _,j in folds])
                row=dict(model=name,path=str(k),n=len(best[:-1].get_feature_names_out()),threshold=h,
                         trainAP=average_precision_score(c,best.predict_proba(a)[:,1]),seconds=perf_counter()-start,
                         settings=str({key[7:]:v for key,v in search.best_params_.items()}))
                for m,v in zip(metrics,cv.T):
                    row[m]=v.mean()
                    row[m+"SD"]=v.std(ddof=1)
                fitted.append((row,best))
                print(name,k,row["AP"],flush=True)
    # Freeze all choices before the single holdout evaluation.
    winner=max(fitted,key=lambda pair:pair[0]["AP"])[0]
    for row,best in fitted:
        p=best.predict_proba(b)[:,1]
        row.update(zip(["test"+m for m in metrics],scores(d,p,row["threshold"])))
        if row is winner:
            audit=data.loc[b.index].copy()
            audit["score"]=p
            audit["pred"]=(p>=row["threshold"]).astype(int)
            audit.to_csv("audit.csv",index=False)
            model=best[-1]
            weights=model.coef_[0] if hasattr(model,"coef_") else model.feature_importances_
            pd.Series(weights,index=best[:-1].get_feature_names_out()).sort_values(key=abs,ascending=False).to_csv("importance.csv")
    names=fitted[-1][1][:-1].get_feature_names_out()
    print("Selected:",list(names))
    results=pd.DataFrame([r for r,_ in fitted])
    results.to_csv("results.csv",index=False)
    return results
if __name__=="__main__":
    run()
