import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
import torch.optim as optim
from tqdm import tqdm
from training.distributed import distributed_training, rank


class NeuralNet:
    # TODO: Replace this legacy interface with a typed evaluator protocol.
    def __init__(self, game):
        pass

    def train(self, examples):
        pass

    def predict(self, board):
        pass

    def save_checkpoint(self, folder, filename):
        pass

    def load_checkpoint(self, folder, filename):
        pass


class OthelloNNet(nn.Module):
    def __init__(self, game, args, *, regret=False):
        self.board_x, self.board_y = game.getBoardSize()
        self.action_size = game.getActionSize()
        self.args = args

        super(OthelloNNet, self).__init__()
        self.conv1 = nn.Conv2d(1, args.num_channels, 3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(args.num_channels, args.num_channels, 3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(args.num_channels, args.num_channels, 3, stride=1)
        padding = (int(self.board_x == 4), int(self.board_y == 4))
        self.conv4 = nn.Conv2d(args.num_channels, args.num_channels, 3, stride=1, padding=padding)

        self.bn1 = nn.BatchNorm2d(args.num_channels)
        self.bn2 = nn.BatchNorm2d(args.num_channels)
        self.bn3 = nn.BatchNorm2d(args.num_channels)
        self.bn4 = nn.BatchNorm2d(args.num_channels)

        self.features = args.num_channels * (self.board_x - 4 + 2 * padding[0]) * (self.board_y - 4 + 2 * padding[1])
        self.fc1 = nn.Linear(self.features, 1024)
        self.fc_bn1 = nn.BatchNorm1d(1024)

        self.fc2 = nn.Linear(1024, 512)
        self.fc_bn2 = nn.BatchNorm1d(512)

        self.fc3 = nn.Linear(512, self.action_size)
        self.fc4 = nn.Linear(512, 1)
        if regret:
            self.regret_head = nn.Linear(512, 1)
            self.ranking_head = nn.Linear(512, 1)

    def forward(self, s, *, return_regret=False):
        s = s.view(-1, 1, self.board_x, self.board_y)
        s = F.relu(self.bn1(self.conv1(s)))
        s = F.relu(self.bn2(self.conv2(s)))
        s = F.relu(self.bn3(self.conv3(s)))
        s = F.relu(self.bn4(self.conv4(s)))
        s = s.view(-1, self.features)

        s = F.dropout(F.relu(self.fc_bn1(self.fc1(s))), p=self.args.dropout, training=self.training)
        s = F.dropout(F.relu(self.fc_bn2(self.fc2(s))), p=self.args.dropout, training=self.training)

        pi, value = F.log_softmax(self.fc3(s), dim=1), torch.tanh(self.fc4(s))
        if return_regret:
            aux = s.detach()
            return pi, value, 4 * self.regret_head(aux).squeeze(1).sigmoid(), self.ranking_head(aux).squeeze(1)
        return pi, value


args = SimpleNamespace(lr=0.001, dropout=0.3, epochs=10, batch_size=64, num_channels=512)


class NNetWrapper(NeuralNet):
    def __init__(self, game, *, epochs=None, device=None, regret=False):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.game, self.regret = game, regret
        self.nnet = OthelloNNet(game, args, regret=regret).to(self.device)
        self.board_x, self.board_y = game.getBoardSize()
        self.action_size = game.getActionSize()
        self.epochs = args.epochs if epochs is None else epochs

    def train(self, examples, *, warmup=False):
        """Fit the policy and value heads on (board, policy, value) examples."""
        if not examples:
            raise ValueError("Training requires at least one example")
        optimizer = optim.Adam(self.nnet.parameters(), lr=args.lr)
        self.nnet.train()
        batch_size = max(2, min(args.batch_size, len(examples)))
        batch_count = max(1, len(examples) // batch_size)
        network, batch_count, batch_size = distributed_training(self.nnet, self.device, batch_count, batch_size)
        if warmup:
            self.nnet.eval()
        for epoch in range(self.epochs):
            progress = tqdm(range(batch_count), desc=f"Training epoch {epoch + 1}/{self.epochs}", disable=rank() != 0)
            for _ in progress:
                sample_ids = np.random.randint(len(examples), size=batch_size)
                boards, pis, vs, *regrets = zip(*(examples[i] for i in sample_ids))
                boards = torch.as_tensor(np.array(boards), dtype=torch.float32, device=self.device)
                target_pis = torch.as_tensor(np.array(pis), dtype=torch.float32, device=self.device)
                target_vs = torch.as_tensor(np.array(vs), dtype=torch.float32, device=self.device)

                out_pi, out_v, *aux = network(boards, return_regret=self.regret)
                policy_loss = self.loss_pi(target_pis, out_pi)
                value_loss = self.loss_v(target_vs, out_v)
                progress.set_postfix(loss_pi=policy_loss.item(), loss_v=value_loss.item())
                loss = policy_loss + value_loss
                if self.regret:
                    estimate, ranking = aux
                    target = torch.as_tensor(regrets[0], dtype=torch.float32, device=self.device)
                    regret_loss = F.mse_loss(estimate, target)
                    ranking_loss = torch.logsumexp(ranking, dim=0) - torch.logsumexp(ranking + target, dim=0)
                    progress.set_postfix(loss_pi=policy_loss.item(), loss_v=value_loss.item(),
                                         regret=regret_loss.item(), ranking=ranking_loss.item())
                    # Zero gradients on the policy/value path keep warm-up compatible with DDP.
                    loss = loss * (0 if warmup else 1) + regret_loss + ranking_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    def predict(self, board, *, return_regret=False):
        board = torch.tensor(board.copy(), dtype=torch.float32, device=self.device)
        board = board.view(1, self.board_x, self.board_y)
        self.nnet.eval()
        with torch.no_grad():
            pi, value, *aux = self.nnet(board, return_regret=return_regret)
        return pi.exp().cpu().numpy()[0], value.item(), *(score.item() for score in aux)

    def loss_pi(self, targets, outputs):
        return -(targets * outputs).sum(dim=1).mean()

    def loss_v(self, targets, outputs):
        return ((targets - outputs.view(-1)) ** 2).mean()

    def save_checkpoint(self, folder="checkpoint", filename="checkpoint.pth.tar"):
        filepath = Path(folder) / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=filepath.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with temporary.open("wb") as stream:
                payload = {"state_dict": self.nnet.state_dict()}
                if self.regret or self.game.name != "othello":
                    payload.update(game=self.game.name, size=self.game.getBoardSize(), regret=self.regret)
                torch.save(payload, stream)
            temporary.replace(filepath)
        finally:
            temporary.unlink(missing_ok=True)

    def load_checkpoint(self, folder="checkpoint", filename="checkpoint.pth.tar", *, initialize_regret=False):
        filepath = Path(folder) / filename
        with filepath.open("rb") as stream:
            checkpoint = torch.load(stream, map_location=self.device, weights_only=True)
        if checkpoint.get("game", "othello") != self.game.name or tuple(checkpoint.get("size", self.game.getBoardSize())) != self.game.getBoardSize():
            raise ValueError("checkpoint belongs to another game or board size")
        if initialize_regret and self.regret and not checkpoint.get("regret", False):
            expected = {"regret_head.weight", "regret_head.bias", "ranking_head.weight", "ranking_head.bias"}
            missing, extra = self.nnet.load_state_dict(checkpoint["state_dict"], strict=False)
            if set(missing) != expected or extra:
                raise ValueError("checkpoint cannot initialize the RGSC model")
        else:
            self.nnet.load_state_dict(checkpoint["state_dict"])
        self.checkpoint_updates = checkpoint.get("updates")
