
import pandas as pd

df = pd.read_csv("dataset/weather.csv")

print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

print("\nTime Range:")
dates = pd.to_datetime(df["date"])
print("Start:", dates.min())
print("End:", dates.max())

print("\nSampling Interval:")
print(dates.diff().value_counts().head())
