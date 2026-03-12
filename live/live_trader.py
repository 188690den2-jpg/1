import sys,os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
import pandas as pd
import time

from models.deep_lob_transformer import DeepLOBTransformer
from execution.signal_engine import SignalEngine
from execution.paper_engine import PaperEngine


device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

model=DeepLOBTransformer(40).to(device)
model.load_state_dict(torch.load("model.pth"))
model.eval()

signal_engine=SignalEngine(model)
paper=PaperEngine()

while True:

    df=pd.read_csv("data/features.csv")

    row=df.iloc[-1]

    features=row.iloc[1:41].values

    price=float(row["ask_price_1"])

    signal=signal_engine.predict(features)

    paper.execute(signal,price)

    time.sleep(1)
