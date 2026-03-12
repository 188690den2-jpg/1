import pandas as pd

def build_orderbook_features(df):

    df["spread"] = df["ask_price"] - df["bid_price"]

    df["midprice"] = (df["ask_price"] + df["bid_price"]) / 2

    df["imbalance"] = (
        df["bid_size"] - df["ask_size"]
    ) / (
        df["bid_size"] + df["ask_size"]
    )

    df["microprice"] = (
        df["bid_price"] * df["ask_size"] +
        df["ask_price"] * df["bid_size"]
    ) / (
        df["bid_size"] + df["ask_size"]
    )

    return df
