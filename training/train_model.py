import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

from models.deep_lob_transformer import DeepLOBTransformer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

df = pd.read_csv("data/features.csv")

# берём 40 признаков стакана
features = df.iloc[:,1:41]

# переводим всё в числа
features = features.apply(pd.to_numeric, errors="coerce")

# удаляем строки с NaN
df = df.loc[features.index]
features = features.dropna()
df = df.loc[features.index]

# numpy
features = features.values.astype(np.float32)

# midprice
df["midprice"] = (df["ask_price_1"] + df["bid_price_1"]) / 2

# label
df["label"] = (df["midprice"].shift(-5) > df["midprice"]).astype(int)
labels = df["label"].fillna(0).values

# нормализация
scaler = StandardScaler()
features = scaler.fit_transform(features)

X = torch.tensor(features).float().unsqueeze(1).to(device)
y = torch.tensor(labels).long().to(device)

model = DeepLOBTransformer(40).to(device)

loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(10):

    pred = model(X)

    loss = loss_fn(pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print("Epoch", epoch+1, "Loss:", loss.item())

torch.save(model.state_dict(), "model.pth")

print("Model saved")
