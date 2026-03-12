import pandas as pd

def build_orderflow(trades):

    trades["buy_volume"] = trades.apply(
        lambda x: x["volume"] if x["side"]=="Buy" else 0,
        axis=1
    )

    trades["sell_volume"] = trades.apply(
        lambda x: x["volume"] if x["side"]=="Sell" else 0,
        axis=1
    )

    trades["ofi"] = trades["buy_volume"] - trades["sell_volume"]

    return trades
