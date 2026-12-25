"""Shared-policy PPO for the fixed-team Marlattice warehouse.

Install PyTorch separately with ``python -m pip install torch``. Create a
SharedPPO with a ParallelEnv, call update() once per rollout, and use act()
for evaluation in a separate environment.

One update() has three stages, each in its own method:
    _collect      play with the current policy and record what happened
    _advantages   judge each action against what the critic expected (GAE)
    _learn        improve the policy, but only by a small step (clipping)
docs/ppo.md derives the formulas and names the matching code.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import torch
from gymnasium.spaces import Discrete, flatdim, flatten
from pettingzoo import ParallelEnv
from torch import nn
from torch.distributions import Categorical


class Rollout(NamedTuple):
    """Recorded experience. Every tensor has shape [time, robot] first."""

    states: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor  # log pi_old(a|s), fixed while learning.
    values: torch.Tensor  # V(s) from the critic when the action was taken.
    next_values: torch.Tensor  # V(s') of the resulting state, before any reset.
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor


def _generalized_advantages(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> torch.Tensor:
    """Estimate advantages along time for each robot in a [time, robot] batch."""
    # Timeouts bootstrap from the final observation, but never from a reset.
    deltas = rewards + gamma * next_values * (~terminated) - values
    continues = ~(terminated | truncated)
    advantages = torch.empty_like(values)
    advantage = torch.zeros_like(values[0])
    for tick in reversed(range(len(values))):
        advantage = deltas[tick] + gamma * gae_lambda * continues[tick] * advantage
        advantages[tick] = advantage
    return advantages


class SharedPPO(nn.Module):
    """One actor and critic, applied to each robot's own observation."""

    def __init__(
        self,
        env: ParallelEnv,
        *,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        seed: int | None = None,
        reset_options: dict[str, Any] | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.env = env
        self.agent_ids = tuple(env.possible_agents)
        if not self.agent_ids:
            raise ValueError("SharedPPO requires a nonempty, fixed team.")
        if not (0 <= gamma <= 1 and 0 <= gae_lambda <= 1 and 0 < clip_epsilon < 1):
            raise ValueError("Invalid discount, GAE lambda, or clipping range.")

        first_agent = self.agent_ids[0]
        self.observation_space = env.observation_space(first_agent)
        action_space = env.action_space(first_agent)
        if not isinstance(action_space, Discrete) or action_space.start != 0:
            raise ValueError("SharedPPO requires a zero-based Discrete action space.")
        for agent_id in self.agent_ids[1:]:
            if (
                env.observation_space(agent_id) != self.observation_space
                or env.action_space(agent_id) != action_space
            ):
                raise ValueError("All robots must have identical observation and action spaces.")

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.reset_options = reset_options
        if seed is not None:
            torch.manual_seed(seed)

        input_size = flatdim(self.observation_space)
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
        self.actor = nn.Linear(64, int(action_space.n))
        self.critic = nn.Linear(64, 1)
        self.to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        self.observations, _ = env.reset(seed=seed, options=reset_options)

    def forward(self, observations: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        features = self.encoder(observations)
        return Categorical(logits=self.actor(features)), self.critic(features).squeeze(-1)

    def _encode_observations(self, observations: list[Any]) -> torch.Tensor:
        flat = np.stack([flatten(self.observation_space, obs) for obs in observations])
        return torch.as_tensor(flat, dtype=torch.float32, device=self.actor.weight.device)

    @torch.no_grad()
    def act(self, observation: Any, *, deterministic: bool = True) -> int:
        """Choose one action for one robot without advancing the environment."""
        distribution, _ = self(self._encode_observations([observation]))
        action = distribution.logits.argmax(dim=-1) if deterministic else distribution.sample()
        return int(action.item())

    def update(
        self,
        *,
        rollout_steps: int = 128,
        epochs: int = 4,
        minibatch_size: int = 64,
    ) -> dict[str, float]:
        """Collect fresh transitions and optimize PPO on that rollout."""
        if min(rollout_steps, epochs, minibatch_size) < 1:
            raise ValueError("Rollout steps, epochs, and minibatch size must be positive.")
        rollout = self._collect(rollout_steps)
        advantages, value_targets = self._advantages(rollout)
        return self._learn(rollout, advantages, value_targets, epochs, minibatch_size)

    @torch.no_grad()
    def _collect(self, rollout_steps: int) -> Rollout:
        """Play rollout_steps ticks with the current policy, resetting when needed."""
        device = self.actor.weight.device
        shape = (rollout_steps, len(self.agent_ids))
        rollout = Rollout(
            states=torch.empty((*shape, self.encoder[0].in_features), device=device),
            actions=torch.empty(shape, dtype=torch.long, device=device),
            old_log_probs=torch.empty(shape, device=device),
            values=torch.empty(shape, device=device),
            next_values=torch.empty(shape, device=device),
            rewards=torch.empty(shape, device=device),
            terminated=torch.empty(shape, dtype=torch.bool, device=device),
            truncated=torch.empty(shape, dtype=torch.bool, device=device),
        )

        def per_robot(values: dict[str, Any]) -> torch.Tensor:
            return torch.as_tensor([values[agent_id] for agent_id in self.agent_ids], device=device)

        def encode(observations: dict[str, Any]) -> torch.Tensor:
            return self._encode_observations([observations[a] for a in self.agent_ids])

        for tick in range(rollout_steps):
            rollout.states[tick] = encode(self.observations)
            distribution, rollout.values[tick] = self(rollout.states[tick])
            rollout.actions[tick] = distribution.sample()
            rollout.old_log_probs[tick] = distribution.log_prob(rollout.actions[tick])

            choices = rollout.actions[tick].tolist()
            joint_action = dict(zip(self.agent_ids, choices, strict=True))
            observations, rewards, terminations, truncations, _ = self.env.step(joint_action)

            rollout.rewards[tick] = per_robot(rewards)
            rollout.terminated[tick] = per_robot(terminations)
            rollout.truncated[tick] = per_robot(truncations)
            _, rollout.next_values[tick] = self(encode(observations))

            self.observations = observations
            if not self.env.agents:
                self.observations, _ = self.env.reset(options=self.reset_options)
        return rollout

    @torch.no_grad()
    def _advantages(self, rollout: Rollout) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized advantages and the critic's targets."""
        advantages = _generalized_advantages(
            rollout.rewards,
            rollout.values,
            rollout.next_values,
            rollout.terminated,
            rollout.truncated,
            self.gamma,
            self.gae_lambda,
        )
        value_targets = advantages + rollout.values
        scale = advantages.std(unbiased=False) + 1e-8
        return (advantages - advantages.mean()) / scale, value_targets

    def _learn(
        self,
        rollout: Rollout,
        advantages: torch.Tensor,
        value_targets: torch.Tensor,
        epochs: int,
        minibatch_size: int,
    ) -> dict[str, float]:
        """Take several passes over the rollout and report how far the policy moved."""
        # Every robot's tick is one training sample, so the robots share one policy.
        states = rollout.states.flatten(0, 1)
        actions = rollout.actions.flatten()
        old_log_probs = rollout.old_log_probs.flatten()
        advantages = advantages.flatten()
        value_targets = value_targets.flatten()

        for _ in range(epochs):
            permutation = torch.randperm(actions.numel(), device=actions.device)
            for indices in permutation.split(minibatch_size):
                distribution, predictions = self(states[indices])
                log_ratio = distribution.log_prob(actions[indices]) - old_log_probs[indices]
                ratio = log_ratio.exp()
                clipped_ratio = ratio.clamp(1 - self.clip_epsilon, 1 + self.clip_epsilon)
                batch_advantages = advantages[indices]
                policy_loss = -torch.minimum(
                    ratio * batch_advantages, clipped_ratio * batch_advantages
                ).mean()
                value_loss = nn.functional.mse_loss(predictions, value_targets[indices])
                entropy = distribution.entropy().mean()
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), max_norm=0.5)
                self.optimizer.step()

        with torch.no_grad():
            distribution, predictions = self(states)
            log_ratio = distribution.log_prob(actions) - old_log_probs
            ratio = log_ratio.exp()
            return {
                "mean_step_reward": rollout.rewards.mean().item(),
                "value_loss": nn.functional.mse_loss(predictions, value_targets).item(),
                "approx_kl": ((ratio - 1) - log_ratio).mean().item(),
                "clip_fraction": ((ratio - 1).abs() > self.clip_epsilon).float().mean().item(),
            }
