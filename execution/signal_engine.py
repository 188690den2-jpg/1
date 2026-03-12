import torch


class SignalEngine:

    def __init__(self, model):

        self.model = model
        self.device = next(model.parameters()).device

    def predict(self, features):

        x = torch.tensor(features).float()

        x = x.unsqueeze(0).unsqueeze(0)

        # отправляем на GPU
        x = x.to(self.device)

        with torch.no_grad():
            out = self.model(x)

        signal = torch.argmax(out).item()

        return signal
