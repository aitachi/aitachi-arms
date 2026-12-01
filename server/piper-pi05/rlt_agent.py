"""Reference-anchored TD3 learner for measured PiPER chunk transitions."""
import copy
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ChunkBatch:
    state: torch.Tensor
    reference: torch.Tensor
    executed: torch.Tensor
    next_state: torch.Tensor
    next_reference: torch.Tensor
    rewards: torch.Tensor
    steps: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor


class ResidualActor(nn.Module):
    def __init__(self, input_dim, chunk_dim, residual_cap):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(input_dim + chunk_dim, 256), nn.LayerNorm(256), nn.SiLU(),
                                  nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, chunk_dim))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)
        self.register_buffer("residual_cap", residual_cap)

    def forward(self, state, reference, dropout=False):
        condition = reference
        if dropout:
            keep = torch.rand((reference.shape[0], 1), device=reference.device) >= .15
            condition = reference * keep
        shift = torch.tanh(self.body(torch.cat((state, condition), dim=-1))) * self.residual_cap
        return reference + shift


def make_critic(input_dim):
    return nn.Sequential(nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.SiLU(),
                         nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1))


class ChunkTD3:
    def __init__(self, token_dim=192, chunk_len=5, action_dim=7, device="cuda"):
        self.chunk_len = chunk_len
        self.gamma, self.tau, self.anchor = .99, .005, .10
        self.step = 0
        state_dim, chunk_dim = token_dim + action_dim, chunk_len * action_dim
        cap = torch.full((chunk_dim,), .15)
        self.actor = ResidualActor(state_dim, chunk_dim, cap).to(device)
        self.critics = nn.ModuleList(make_critic(state_dim + chunk_dim) for _ in range(2)).to(device)
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_targets = copy.deepcopy(self.critics).requires_grad_(False)
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=1e-4)
        self.critic_opt = torch.optim.AdamW(self.critics.parameters(), lr=3e-4)

    def update(self, sample: ChunkBatch):
        # Each action is the command actually sent after mediation, in the
        # same training normalization as the frozen reference. Drop any
        # batch whose next measurement or end reason is missing upstream.
        steps = sample.steps.reshape(-1, 1).long()
        assert torch.all((steps >= 1) & (steps <= self.chunk_len))
        terminal = sample.terminated.reshape(-1, 1).bool()
        truncated = sample.truncated.reshape(-1, 1).bool()
        assert not (terminal & truncated).any()
        time = torch.arange(self.chunk_len, device=sample.rewards.device)[None]
        discounted = (sample.rewards * (time < steps) * self.gamma**time).sum(1, keepdim=True)
        with torch.no_grad():
            next_actions = self.actor_target(sample.next_state, sample.next_reference)
            jitter = torch.randn_like(next_actions).mul_(.02).clamp_(-.04, .04)
            cap = self.actor_target.residual_cap
            next_actions = sample.next_reference + (next_actions + jitter - sample.next_reference).clamp(-cap, cap)
            pair = torch.cat((sample.next_state, next_actions), dim=1)
            next_value = torch.minimum(*[target(pair) for target in self.critic_targets])
            value = discounted + (~terminal) * self.gamma**steps * next_value
        actual = torch.cat((sample.state, sample.executed), dim=1)
        loss = sum(nn.functional.mse_loss(critic(actual), value) for critic in self.critics)
        assert torch.isfinite(loss)
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.critics.parameters(), 1.0)
        self.critic_opt.step()
        self.step += 1
        metrics = {"critic_loss": float(loss.detach().cpu())}
        if self.step % 2 == 0:
            self.critics.requires_grad_(False)
            actions = self.actor(sample.state, sample.reference, dropout=True)
            actor_q = self.critics[0](torch.cat((sample.state, actions), dim=1))
            anchor = nn.functional.mse_loss(actions, sample.reference)
            actor_loss = -actor_q.mean() + self.anchor * anchor
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_opt.step()
            self.critics.requires_grad_(True)
            with torch.no_grad():
                for target, source in ((self.actor_target, self.actor), (self.critic_targets, self.critics)):
                    for target_param, param in zip(target.parameters(), source.parameters(), strict=True):
                        target_param.lerp_(param, self.tau)
            metrics.update(actor_loss=float(actor_loss.detach().cpu()), anchor=float(anchor.detach().cpu()))
        return metrics
