from agents.alphazero_agent import AlphaZeroAgent


class RGSCAgent(AlphaZeroAgent):
    def __init__(self, game, checkpoint, simulations, *, cpuct=1.0, device=None):
        super().__init__(
            game, checkpoint, simulations,
            regret=True,
            cpuct=cpuct,
            device=device,
        )
