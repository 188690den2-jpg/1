class PaperEngine:

    def __init__(self):

        self.position = 0
        self.entry_price = None
        self.cash = 10000
        self.trades = 0

    def execute(self, signal, price):

        # BUY
        if signal == 2 and self.position == 0:

            self.position = 1
            self.entry_price = price
            self.trades += 1

            print("BUY:", price)

        # SELL
        elif signal == 0 and self.position == 1:

            pnl = price - self.entry_price
            self.cash += pnl

            self.position = 0

            print("SELL:", price)
            print("PnL:", pnl)
            print("Balance:", self.cash)
            print("Trades:", self.trades)
