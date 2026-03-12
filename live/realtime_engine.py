import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
import pandas as pd

from models.deep_lob_transformer import DeepLOBTransformer
from execution.signal_engine import SignalEngine
from execution.risk_manager import RiskManager
from execution.execution_engine import ExecutionEngine


model = DeepLOBTransformer(3)
model.load_state_dict(torch.load("model.pth"))
model.eval()

signal_engine = SignalEngine(model)
risk = RiskManager()
execution = ExecutionEngine()

df = pd.read_csv("data/features.csv")

for i in range(len(df)):

    row = df.iloc[i]

    features = [
        row["spread"],
        row["imbalance"],
        row["microprice"]
    ]

    signal = signal_engine.predict(features)

    if risk.allow_trade(signal):
        execution.execute(signal)
