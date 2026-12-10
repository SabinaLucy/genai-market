"""Research-only VAMF: expanding annual evaluation, no deployment."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.optimize import lsq_linear

def run(frame):
    frame = frame.sort_index()
    v = pd.to_numeric(frame["vix"], errors="raise").to_numpy(float)
    if frame.index.has_duplicates or not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("Invalid VIX history")
    dates = frame.index
    l = np.log(v)
    i = np.arange(59, len(v))
    x = np.array([[l[k-j]-l[k] for j in (1,2,4,9,19,39,59)] +
        [l[k], np.log(v[k-4:k+1].mean()/v[k]),
         np.log(v[k-19:k+1].mean()/v[k]), l[k-19:k+1].std(ddof=1)] for k in i])
    c = v[i]
    momentum = v[i]-v[i-5]
    reversion = np.array([np.median(v[k-19:k+1])-v[k] for k in i])
    regime = np.where(c<20,0,np.where(c<30,1,2))
    def fit(mask,h,weight):
        model=make_pipeline(StandardScaler(),Ridge(alpha=10))
        model.fit(x[mask], l[i[mask]+h]-l[i[mask]],
                  ridge__sample_weight=np.where(regime[mask]==2,weight,1.))
        return model
    def predict(model,mask):
        return c[mask]*np.exp(model.predict(x[mask]))
    def design(mask,p):
        return np.column_stack((p-c[mask],momentum[mask],reversion[mask]))
    def coeff(z,y,prior=None):
        # Regularize toward unadjusted Ridge; no direction restriction.
        prior=np.array([1.,0.,0.]) if prior is None else prior
        penalty=25.
        return lsq_linear(np.vstack((z,np.sqrt(penalty)*np.eye(3))),
                          np.r_[y,np.sqrt(penalty)*prior],
                          bounds=([0,-2,-2],[2,2,2])).x
    def metrics(y,p,cur):
        return dict(n=len(y),mae=float(np.mean(abs(y-p))),
                    rmse=float(np.sqrt(np.mean((y-p)**2))),
                    direction_accuracy=float(np.mean(np.sign(y-cur)==np.sign(p-cur))))
    report={"status":"research_only","last_observation":str(dates[-1].date()),
            "rows":len(v),"limitations":["Historical periods previously inspected; not untouched holdout",
            "CSV closes not independently verified","Annual expanding folds; no interval calibration"],"horizons":{}}
    for h in (1,5,10):
        valid=i+h<len(v)
        target_dates=np.full(len(i),np.datetime64("NaT"),dtype="datetime64[ns]")
        target_dates[valid]=dates[i[valid]+h].to_numpy()
        folds={}
        for year in range(2016,dates[-1].year+1):
            start=np.datetime64(f"{year}-01-01")
            calstart=np.datetime64(f"{year-2}-01-01")
            end=np.datetime64(f"{year+1}-01-01")
            train=valid & (target_dates<calstart)
            cal=valid & (dates[i].to_numpy()>=calstart) & (target_dates<start)
            test=valid & (dates[i].to_numpy()>=start) & (target_dates<end)
            if min(train.sum(),cal.sum(),test.sum())<50: continue
            base=fit(train,h,1.)
            weighted=fit(train,h,3.)
            pc=predict(base,cal)
            z=design(cal,pc)
            yc=v[i[cal]+h]-c[cal]
            a=coeff(z,yc)
            ar={r:coeff(z[regime[cal]==r],yc[regime[cal]==r],a)
                if (regime[cal]==r).sum()>=100 else a for r in range(3)}
            p=predict(base,test)
            zt=design(test,p)
            preds={"persistence":c[test],"ridge":p,"crisis_weighted_ridge":predict(weighted,test),
                   "vamf_global":np.maximum(.01,c[test]+zt@a),
                   "vamf_regime":np.maximum(.01,c[test]+np.sum(zt*np.array([ar[r] for r in regime[test]]),axis=1))}
            truth=v[i[test]+h]
            folds[str(year)]={"coefficients":a.tolist(),"regime_coefficients":{str(r):ar[r].tolist() for r in ar},
                "models":{name:{"overall":metrics(truth,q,c[test]),
                    "regimes":{str(r):metrics(truth[regime[test]==r],q[regime[test]==r],c[test][regime[test]==r])
                    for r in range(3) if (regime[test]==r).any()}} for name,q in preds.items()}}
        report["horizons"][str(h)]=folds
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--csv",default="data/processed/master_df.csv")
    p.add_argument("--output",default="vamf_report.json")
    a=p.parse_args()
    report=run(pd.read_csv(a.csv,index_col=0,parse_dates=True))
    Path(a.output).write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
