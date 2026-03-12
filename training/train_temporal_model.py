import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

from models.temporal_deep_lob import TemporalDeepLOB


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DEVICE:", device)


df = pd.read_csv("data/live_dataset.csv")

print("rows:", len(df))


features = df.values

scaler = StandardScaler()

features = scaler.fit_transform(features)


SEQ = 50

X=[]
y=[]

for i in range(len(features)-SEQ-5):

    X.append(features[i:i+SEQ])

    price_now = features[i+SEQ][20]
    price_future = features[i+SEQ+5][20]

    if price_future > price_now:
        label = 2
    elif price_future < price_now:
        label = 0
    else:
        label = 1

    y.append(label)


X=np.array(X)
y=np.array(y)

print("training samples:",len(X))


X=torch.tensor(X).float().to(device)
y=torch.tensor(y).long().to(device)


model=TemporalDeepLOB().to(device)

loss_fn=torch.nn.CrossEntropyLoss()
opt=torch.optim.Adam(model.parameters(),lr=0.001)


epochs=10

for epoch in range(epochs):

    pred=model(X)

    loss=loss_fn(pred,y)

    opt.zero_grad()
    loss.backward()
    opt.step()

    print("epoch",epoch,"loss",loss.item())


torch.save(model.state_dict(),"model.pth")

print("MODEL SAVED")
