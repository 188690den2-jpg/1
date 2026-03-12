import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import websocket
import json
import torch
import numpy as np
from collections import deque
import csv

from models.temporal_deep_lob import TemporalDeepLOB
from execution.paper_engine import PaperEngine


SYMBOL = "SOLUSDT"
URL = "wss://stream.bybit.com/v5/public/linear"

SEQ_LEN = 50
FEATURES = 40

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# загрузка модели
model = None

paper = PaperEngine()

buffer = deque(maxlen=SEQ_LEN)


# построение DeepLOB признаков
def build_features(orderbook):

    bids = orderbook.get("b", [])
    asks = orderbook.get("a", [])

    while len(bids) < 10:
        bids.append([0,0])

    while len(asks) < 10:
        asks.append([0,0])

    bids = bids[:10]
    asks = asks[:10]

    features = []

    for p,v in bids:
        features.append(float(p))
        features.append(float(v))

    for p,v in asks:
        features.append(float(p))
        features.append(float(v))

    return features


def save_dataset(features):

    os.makedirs("data", exist_ok=True)

    with open("data/live_dataset.csv","a",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(features)


def on_message(ws,message):

    try:

        data = json.loads(message)

        if "data" not in data:
            return

        orderbook = data["data"]

        features = build_features(orderbook)

        buffer.append(features)

        save_dataset(features)

        print("buffer:", len(buffer))

        if len(buffer) < SEQ_LEN:
            return

        seq = np.array(buffer)

        x = torch.tensor(seq).float().unsqueeze(0).to(device)

        with torch.no_grad():

            out = model(x)

            signal = torch.argmax(out).item()

        price = float(orderbook["a"][0][0])

        print("signal:", signal)

        paper.execute(signal,price)

    except Exception as e:

        print("Error:", e)


def on_open(ws):

    print("Connected to Bybit")

    sub = {
        "op":"subscribe",
        "args":[f"orderbook.50.{SYMBOL}"]
    }

    ws.send(json.dumps(sub))


def on_error(ws,error):

    print("WebSocket error:", error)


def on_close(ws,a,b):

    print("Connection closed")


ws = websocket.WebSocketApp(
    URL,
    on_message=on_message,
    on_open=on_open,
    on_error=on_error,
    on_close=on_close
)

print("AI trader running...")

ws.run_forever()
