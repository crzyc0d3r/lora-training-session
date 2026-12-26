"""Teach a local train to skip one station and run as an express."""

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from session import STOPS, Session

STARTS = torch.arange(STOPS)
EXPRESS = (STARTS + 2) % STOPS
WARMUP = 10
GROUP_SIZE = 16


def reward(actions: Tensor) -> Tensor:
    """One point for the right station, a quarter for a neighboring station."""
    gap = (actions - EXPRESS[:, None]).abs()
    distance = torch.minimum(gap, STOPS - gap)
    return (distance == 0).float() + 0.25 * (distance == 1).float()


def advantages(scores: Tensor) -> Tensor:
    centered = scores - scores.mean(1, keepdim=True)
    scale = scores.std(1, correction=0, keepdim=True)
    return centered / scale.clamp_min(1e-6)


def clipped_loss(logits: Tensor, actions: Tensor, old_logp: Tensor, credit: Tensor) -> Tensor:
    new_logp = logits.log_softmax(1).gather(1, actions)
    ratio = (new_logp - old_logp).exp()
    return -torch.minimum(ratio * credit, ratio.clamp(0.8, 1.2) * credit).mean()


@torch.no_grad()
def evaluate(session: Session) -> dict:
    probs = session.policy(STARTS).softmax(dim=1)
    best = probs.argmax(1)
    return {
        "updates": session.updates,
        "mean_exact_probability": probs[STARTS, EXPRESS].mean().item(),
        "greedy_correct": (best == EXPRESS).sum().item(),
        "destinations": best.tolist(),
    }


def train(session: Session, until: int) -> list[dict]:
    """Stop at a round boundary so resuming never needs a half-used rollout."""
    if until < session.updates or (until > WARMUP and (until - WARMUP) % 2):
        raise ValueError("target must be at least the current step and even after warmup")
    if session.pending or (session.updates > WARMUP and (session.updates - WARMUP) % 2):
        raise ValueError("resume at a complete round boundary")
    rows = [{"phase": "start", **evaluate(session)}]
    while session.updates < until:
        if session.updates < WARMUP:
            loss = session.forward_backward(STARTS, lambda logits: F.cross_entropy(logits, EXPRESS))
            session.optim_step()
            info = {"phase": "supervised", "cross_entropy": loss}
        else:
            actions, old_logp = session.sample(STARTS, GROUP_SIZE)
            scores = reward(actions)
            credit = advantages(scores)

            def objective(logits: Tensor) -> Tensor:
                return clipped_loss(logits, actions, old_logp, credit)

            for _ in range(2):
                session.forward_backward(STARTS, objective)
                session.optim_step()
            info = {"phase": "grouped", "sample_reward_before": scores.mean().item()}
        rows.append({**info, **evaluate(session)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", type=int, default=50, help="total Adam steps including warmup")
    parser.add_argument("--resume", type=Path, help="continue from a trusted local checkpoint")
    parser.add_argument("--save", type=Path, help="write a checkpoint after training")
    parser.add_argument("--json", type=Path, help="write per-round measurements")
    args = parser.parse_args()
    checkpoints = {p.resolve() for p in (args.save, args.resume) if p}
    if args.json and args.json.resolve() in checkpoints:
        parser.error("choose a separate path for measurements and checkpoints")
    torch.set_num_threads(1)
    session = Session.restore(args.resume) if args.resume else Session()
    try:
        rows = train(session, args.until)
    except ValueError as error:
        parser.error(str(error))
    print("Adam steps  phase          mean P(express)   greedy")
    for row in rows:
        print(f"{row['updates']:10d}  {row['phase']:<13}  "
              f"{row['mean_exact_probability']:>13.2%}   {row['greedy_correct']:2d}/{STOPS}")
    print("Final destinations from stations 0 to 11:", rows[-1]["destinations"])
    if args.save:
        session.save_state(args.save)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
