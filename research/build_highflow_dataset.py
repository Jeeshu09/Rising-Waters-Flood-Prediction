import os
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

BASE = Path(os.environ.get(
    "RISING_WATERS_RESEARCH_DIR",
    str(Path(__file__).resolve().parent / "data")
)).expanduser()
ZIP = BASE / "CAMELS_IND_Catchments_Streamflow_Sufficient.zip"

calendar = pd.date_range("1980-01-01", "2020-12-31", freq="D")
parts = []

def daily(df):
    df.index = pd.DatetimeIndex(
        pd.to_datetime(df[["year", "month", "day"]])
    )
    assert df.index.is_unique, "Duplicate dates found"
    return df.reindex(calendar)

def clean(s):
    s = pd.to_numeric(s, errors="coerce")
    return s.where(np.isfinite(s) & (s >= 0))

with ZipFile(ZIP) as z:

    with z.open("streamflow_timeseries/streamflow_observed.csv") as f:
        flow = daily(pd.read_csv(f, low_memory=False))

    files = [
        n for n in z.namelist()
        if n.startswith("catchment_mean_forcings/")
        and n.endswith(".csv")
    ]

    for i, name in enumerate(files, 1):

        gauge = str(int(Path(name).stem))

        if gauge not in flow.columns:
            continue

        q = clean(flow[gauge])
        train_q = q.loc[:"2004-12-31"].dropna()

        if len(train_q) < 1095:
            continue

        threshold = train_q.quantile(0.95)

        if not np.isfinite(threshold) or threshold <= 0:
            continue

        with z.open(name) as f:
            weather = daily(pd.read_csv(
                f,
                usecols=["year", "month", "day", "prcp(mm/day)"]
            ))

        rain = clean(weather["prcp(mm/day)"])
        future = q.shift(-1)

        d = pd.DataFrame(index=calendar)

        d["flow_today"] = np.log1p(q / threshold)
        d["flow_lag1"] = np.log1p(q.shift(1) / threshold)
        d["flow_lag2"] = np.log1p(q.shift(2) / threshold)

        d["rain_today"] = rain
        d["rain_3days"] = rain.rolling(3).sum()
        d["rain_7days"] = rain.rolling(7).sum()

        target_date = calendar + pd.Timedelta(days=1)
        angle = 2 * np.pi * target_date.month / 12

        d["month_sin"] = np.sin(angle)
        d["month_cos"] = np.cos(angle)

        d["target"] = (future > threshold).where(future.notna())
        d["gauge"] = int(gauge)
        d["target_date"] = target_date

        d = d.dropna()
        parts.append(d)

        if i % 25 == 0:
            print("Catchments processed:", i, flush=True)

assert parts, "No eligible catchments"

data = pd.concat(parts, ignore_index=True)

features = [
    "flow_today", "flow_lag1", "flow_lag2",
    "rain_today", "rain_3days", "rain_7days",
    "month_sin", "month_cos"
]

np.savez_compressed(
    BASE / "highflow_dataset.npz",
    X=data[features].to_numpy(dtype="float32"),
    y=data["target"].to_numpy(dtype="int8"),
    gauge=data["gauge"].to_numpy(dtype="int32"),
    dates=data["target_date"].to_numpy(dtype="datetime64[D]"),
    features=np.array(features)
)

print("\n=== FINAL DATASET ===")
print("Records:", len(data))
print("Catchments:", data["gauge"].nunique())
print("Features:", features)

for start, end in [(1980, 2004), (2005, 2010), (2011, 2020)]:
    subset = data[data["target_date"].dt.year.between(start, end)]
    print(start, "-", end, ":", len(subset),
          "| High-flow cases:", int(subset["target"].sum()))

print("\nHIGH-FLOW DATASET GENERATED")
print("Existing deployed model unchanged.")
