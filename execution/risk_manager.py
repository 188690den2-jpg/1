class RiskManager:

    def __init__(self):

        self.max_position = 3
        self.position = 0

    def allow_trade(self,signal):

        if abs(self.position) >= self.max_position:
            return False

        return True
