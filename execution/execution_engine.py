class ExecutionEngine:

    def __init__(self):

        self.position = 0

    def execute(self,signal):

        if signal == 2:
            self.position += 1
            print("BUY")

        elif signal == 0:
            self.position -= 1
            print("SELL")
