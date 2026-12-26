"""A small CPU training session for a one-token policy on a circular rail line."""

from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

STOPS = 12
RANK = 2


class RoutePolicy(nn.Module):
    """The old timetable favors one stop ahead. Only the two factors can learn."""

    def __init__(self, rng: torch.Generator):
        super().__init__()
        stops = torch.arange(STOPS)
        offset = stops[:, None] - (stops[None, :] + 1)
        base = 3 * torch.cos(offset * (2 * torch.pi / STOPS))
        self.register_buffer("base", base, persistent=False)
        self.a = nn.Parameter(torch.randn(RANK, STOPS, generator=rng) * 0.1)
        self.b = nn.Parameter(torch.zeros(STOPS, RANK))

    def forward(self, prompts: Tensor) -> Tensor:
        inputs = F.one_hot(prompts, STOPS).float()
        return F.linear(inputs, self.base) + F.linear(F.linear(inputs, self.a), self.b)


class Session:
    """Keep the same policy, random stream and Adam moments across both phases."""

    def __init__(self, seed: int = 42):
        self.rng = torch.Generator().manual_seed(seed)
        self.policy = RoutePolicy(self.rng)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=0.08)
        self.updates = 0

    @torch.no_grad()
    def sample(self, prompts: Tensor, count: int) -> tuple[Tensor, Tensor]:
        if count < 1:
            raise ValueError("sample count must be positive")
        logp = self.policy(prompts).log_softmax(dim=-1)
        draws = torch.multinomial(logp.exp(), count, replacement=True, generator=self.rng)
        return draws, logp.gather(1, draws)

    def forward_backward(self, prompts: Tensor, objective: Callable[[Tensor], Tensor]) -> float:
        """Each call adds its loss gradient to the current step."""
        loss = objective(self.policy(prompts))
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError("objective must return a finite scalar")
        loss.backward()
        return loss.item()

    def optim_step(self) -> None:
        if not self.pending:
            raise RuntimeError("compute a gradient before stepping")
        nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.updates += 1

    @property
    def pending(self) -> bool:
        return any(p.grad is not None for p in self.policy.parameters())

    def save_state(self, path: Path) -> None:
        if self.pending:
            raise RuntimeError("finish the optimizer step before saving")
        path.parent.mkdir(exist_ok=True, parents=True)
        torch.save({
            "format": "circular-route-v1",
            "adapter": self.policy.state_dict(),
            "adam": self.optimizer.state_dict(),
            "rng": self.rng.get_state(),
            "updates": self.updates,
        }, path)

    @classmethod
    def restore(cls, path: Path) -> "Session":
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["format"] != "circular-route-v1":
            raise ValueError("incompatible training state")
        session = cls()
        session.policy.load_state_dict(state["adapter"])
        session.optimizer.load_state_dict(state["adam"])
        session.rng.set_state(state["rng"])
        session.updates = state["updates"]
        return session
