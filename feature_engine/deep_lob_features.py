import numpy as np

def build_deep_lob(orderbook):

    bids = orderbook["bids"]
    asks = orderbook["asks"]

    features = []

    for p, v in bids:
        features.append(float(p))
        features.append(float(v))

    for p, v in asks:
        features.append(float(p))
        features.append(float(v))

    return np.array(features)
