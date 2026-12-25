import sys
from time import perf_counter_ns
import numpy as np
import pandas as pd
import openpyxl
from src.pm.cfg42_streaming_pipeline import CFG42StreamingPipeline

df = pd.read_parquet("data/processed/pm/cfg42/cfg42_engineered_features.parquet")
print(df.groupby("split").Date.agg(["min","max","size"]))
engine = CFG42StreamingPipeline()
scores, rolling, states, elapsed = [], [], [], []
for row in df.iloc[:,:5].itertuples(index=False):
    record = row._asdict()
    t = perf_counter_ns()
    res = engine.process_observation(record)
    elapsed.append((perf_counter_ns()-t)/1e6)
    scores.append(res.get("instantaneous_cds", np.nan))
    rolling.append(res.get("cds_persist_15m", np.nan))
    states.append(res.get("monitoring_state","REJECTED"))
print("rejected, state mismatches, latency ms p50/95/99",states.count("REJECTED"),
      sum(df.monitoring_state!=states),np.percentile(elapsed,[50,95,99]))
for series,ref in [(scores,df.Condition_Deviation_Score),(rolling,df.CDS_persist_15m)]:
    print(ref.name,"max abs, exact mismatches, outside 1e-6",
          np.nanmax(abs(ref-series)), sum(ref!=series),
          sum(~np.isclose(ref,series,rtol=0,atol=1e-6,equal_nan=True)))
book=openpyxl.load_workbook(sys.argv[1],read_only=True,data_only=True)
raw=pd.DataFrame(book.active.iter_rows(min_row=3,max_col=5,values_only=True),columns=df.columns[:5]).dropna(how="all")
print("workbook",raw.shape,raw.head(1),df.iloc[:1,:5])
for k in raw.columns:
    x=raw[k]
    if k=="Date":
        print("date mismatches",sum(pd.to_datetime(x)!=df[k]))
    else:
        print(k,"max abs",abs(pd.to_numeric(x,errors="coerce")-df[k]).max(),"missing",x.isna().sum())
        filled=pd.to_numeric(x,errors="coerce").ffill()
        print("outside causal hold",sum(~np.isclose(filled,df[k],rtol=0,atol=1e-6)))
valid=raw.iloc[:,1:].notna().all(axis=1)
print("complete measured rows",sum(valid),"with 15 continuous observations",sum(valid.rolling(15).sum()==15))
print(pd.crosstab(valid,df.monitoring_state))
