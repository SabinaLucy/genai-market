import numpy as np
import pandas as pd
from src.analogues import get_vix_analogues

def evaluate():
    df = pd.read_csv("data/processed/master_df.csv", index_col="date", parse_dates=True).sort_index()
    errors = {m: {h: [] for h in (1,5,10)} for m in ("pattern","vix_only","no_change")}
    for pos in range(max(120,len(df)-1010),len(df)-10,5):
        q = df.index[pos]
        base = float(df.vix.iloc[pos])
        matches = get_vix_analogues(df,q)
        if len(matches)!=3:
            continue
        eligible = df.vix.iloc[:pos-89].to_numpy()
        chosen = []
        for i in np.argsort(abs(eligible-base),kind="stable"):
            if np.isfinite(eligible[i]) and all(abs(i-j)>=20 for j in chosen):
                chosen.append(i)
            if len(chosen)==3:
                break
        if len(chosen)!=3:
            continue
        for h in (1,5,10):
            actual = float(df.vix.iloc[pos+h])-base
            estimates = {"pattern": np.mean([a["forward_outcomes"][str(h)]["change_points"] for a in matches]),
                         "vix_only": np.mean([df.vix.iloc[i+h]-df.vix.iloc[i] for i in chosen]),
                         "no_change": 0}
            for m,v in estimates.items():
                errors[m][h].append(abs(actual-v))
    for h in (1,5,10):
        print("Horizon",h,"queries",len(errors["pattern"][h]),"MAE VIX points", {m:round(float(np.mean(errors[m][h])),4) for m in errors})
    print("Exploratory retrospective benchmark; not independent holdout or proof of predictive value.")

if __name__ == "__main__":
    evaluate()
