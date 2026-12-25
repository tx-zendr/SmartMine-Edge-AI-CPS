"""Independent checks of two simulation runs, including rounded published statistics."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

root=Path("docs/validation")
for f in sorted((root/"stable").glob("*.csv")):
    digest=hashlib.sha256(f.read_bytes()).hexdigest()
    assert digest==hashlib.sha256((root/"repeat"/f.name).read_bytes()).hexdigest()
    print(f.name,digest)
trials=pd.read_csv(next((root/"stable").glob("*benchmark.csv")))
summary=pd.read_csv(next((root/"stable").glob("*summary.csv")))
assert len(trials)==750 and len(summary)==20
for row in summary.itertuples():
    g=trials[(trials.environment==row.environment)&(trials.scenario==row.scenario)]
    pairs=g.pivot(index="seed", columns="policy",values="produced_tons")
    assert set(pairs.index)==set(range(1,31)) and np.isfinite(pairs.values).all()
    x,b=pairs[row.policy],pairs.Dedicated_Static
    t=ttest_rel(x,b)
    assert np.isclose(t.pvalue,row.p_value,rtol=1e-9,atol=0)
    np.testing.assert_allclose([*t.confidence_interval(),(x-b).mean(),100*(x.mean()/b.mean()-1)],
                               [row.ci_95_low,row.ci_95_high,row.mean_diff_tons,row.pct_uplift],atol=.0051)
print("750 paired-design rows per run and 20 comparisons verified")
