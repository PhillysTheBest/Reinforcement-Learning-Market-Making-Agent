class FixedSpreadAgent:
    """
    Baseline agent that always picks the Normal Spread (action 1).
    Does not adjust for inventory or volatility skew.
    """
    def __init__(self, action=1):
        self.action = action

    def get_action(self, state):
        return self.action
