from agents.alphazero_agent import AlphaZeroAgent


class RGSCAgent(AlphaZeroAgent):
    def __init__(self, game, checkpoint, simulations):
        super().__init__(game, checkpoint, simulations, regret=True)
