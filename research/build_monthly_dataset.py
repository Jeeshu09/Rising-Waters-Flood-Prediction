import os
import pandas as pd
from pathlib import Path
from html.parser import HTMLParser

BASE = Path(os.environ.get(
    "RISING_WATERS_RESEARCH_DIR",
    str(Path(__file__).resolve().parent / "data")
)).expanduser()

class TableReader(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr" and self.row:
            self.rows.append(self.row)

parser = TableReader()
parser.feed(
    (BASE / "imd_kerala_rainfall.html")
    .read_text(errors="replace")
)

records = []

for row in parser.rows:
    if (
        len(row) >= 15
        and row[0].isdigit()
        and row[1].upper() == "ACTL"
    ):
        for month in range(1, 13):
            records.append({
                "date": pd.Timestamp(
                    int(row[0]), month, 1
                ),
                "rainfall": row[month + 1]
            })

rain = pd.DataFrame(records).set_index("date").sort_index()

assert rain.index.is_unique

rain["rainfall"] = pd.to_numeric(
    rain["rainfall"], errors="coerce"
)

rain.loc[rain["rainfall"] < 0, "rainfall"] = float("nan")

rain = rain.asfreq("MS")

events = pd.read_csv(
    BASE / "India_Flood_Inventory_v3.csv",
    low_memory=False
)

kerala = events[
    events["State"].str.contains(
        r"\bKerala\b", case=False, na=False
    )
    & events["Main Cause"].str.contains(
        r"\bflood", case=False, na=False
    )
].copy()

kerala["date"] = pd.to_datetime(
    kerala["Start Date"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

print("Matching event rows:", len(kerala))
print("Invalid event dates:", kerala["date"].isna().sum())

kerala = kerala.dropna(subset=["date"])

counts = (
    kerala["date"]
    .dt.to_period("M")
    .value_counts()
)

dataset = pd.DataFrame(index=rain.index)

dataset["month"] = rain.index.month
dataset["rain_previous_month"] = rain["rainfall"].shift(1)
dataset["rain_3_months"] = rain["rainfall"].shift(1).rolling(3).sum()
dataset["rain_6_months"] = rain["rainfall"].shift(1).rolling(6).sum()

dataset["reported_flood_onset"] = (
    dataset.index.to_period("M")
    .isin(counts.index).astype(int)
)

dataset = dataset.loc["1968":"2022"].dropna()

dataset.to_csv(
    BASE / "kerala_monthly_dataset.csv",
    index_label="date"
)

print("\n=== NEW DATASET ===")
print("Records:", len(dataset))
print("Period:", dataset.index.min(), "to", dataset.index.max())
print("\nClass distribution:")
print(dataset["reported_flood_onset"].value_counts())

print("\nSample:")
print(dataset.head().to_string())

print("\nNEW DATASET GENERATED")
print("Existing deployed model unchanged.")
