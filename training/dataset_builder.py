import pandas as pd

df=pd.read_csv("data/orderbook.csv")

df.to_csv("data/features.csv",index=False)

print("features.csv created")
