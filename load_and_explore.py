import pandas as pd

# load csv
CSV_PATH = "data/piano_practice_log.csv"

df = pd.read_csv(CSV_PATH)

print("\nColumns in dataset:")
print(df.columns.tolist())


# remove accidental whitespace
df.columns = df.columns.str.strip()

# convert data types
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# numeric columns
numeric_columns = [
    "Length of Practice (Minutes)",
    "Difficulty that day (1-10)",
    "Flow that day (1-10)",
    "Mistake count"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    else:
        print(f"Missing expected column: {col}")

# drop rows with missing values
df = df.dropna(subset=numeric_columns)

# exploration
print("\nfirst 5 rows:")
print(df.head())

print("\ndataset info:")
print(df.info())

print("\nsummary stats:")
print(df[numeric_columns].describe())

print("\navg mistakes per piece:")
print(df.groupby("Title of Piece")["Mistake count"].mean())

print("\nyay it works")
