"""Shared-policy PPO for the fixed-team Marlattice warehouse.

Install PyTorch separately with ``python -m pip install torch``. Create a
SharedPPO with a ParallelEnv, call update() once per rollout, and use act()
for evaluation in a separate environment.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from gymnasium.spaces import Discrete, flatdim, flatten
from pettingzoo import ParallelEnv
from torch import nn
from torch.distributions import Categorical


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

        device = self.actor.weight.device
        rollout_shape = (rollout_steps, len(self.agent_ids))
        states = torch.empty((*rollout_shape, self.encoder[0].in_features), device=device)
        actions = torch.empty(rollout_shape, dtype=torch.long, device=device)
        old_log_probs = torch.empty(rollout_shape, device=device)
        values = torch.empty_like(old_log_probs)
        next_values = torch.empty_like(old_log_probs)
        rewards = torch.empty_like(old_log_probs)
        terminated = torch.empty(rollout_shape, dtype=torch.bool, device=device)
        truncated = torch.empty_like(terminated)

        with torch.no_grad():
            for tick in range(rollout_steps):
                states[tick] = self._encode_observations(
                    [self.observations[agent_id] for agent_id in self.agent_ids]
                )
                distribution, step_values = self(states[tick])
                values[tick] = step_values
                actions[tick] = distribution.sample()
                old_log_probs[tick] = distribution.log_prob(actions[tick])
                joint_action = dict(zip(self.agent_ids, actions[tick].tolist(), strict=True))
                observations, step_rewards, terminations, truncations, _ = self.env.step(joint_action)

                rewards[tick] = torch.as_tensor(
                    [step_rewards[agent_id] for agent_id in self.agent_ids], device=device
                )
                terminated[tick] = torch.as_tensor(
                    [terminations[agent_id] for agent_id in self.agent_ids], device=device
                )
                truncated[tick] = torch.as_tensor(
                    [truncations[agent_id] for agent_id in self.agent_ids], device=device
                )
                next_states = self._encode_observations(
                    [observations[agent_id] for agent_id in self.agent_ids]
                )
                _, step_next_values = self(next_states)
                next_values[tick] = step_next_values

                self.observations = observations
                if not self.env.agents:
                    self.observations, _ = self.env.reset(options=self.reset_options)

            advantages = _generalized_advantages(
                rewards, values, next_values, terminated, truncated, self.gamma, self.gae_lambda
            )
            value_targets = (advantages + values).reshape(-1)
            advantages = advantages.reshape(-1)
            advantage_scale = advantages.std(unbiased=False) + 1e-8
            advantages = (advantages - advantages.mean()) / advantage_scale

        states = states.flatten(0, 1)
        actions = actions.reshape(-1)
        old_log_probs = old_log_probs.reshape(-1)
        sample_count = actions.numel()
        for _ in range(epochs):
            permutation = torch.randperm(sample_count, device=device)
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
                "mean_step_reward": rewards.mean().item(),
                "value_loss": nn.functional.mse_loss(predictions, value_targets).item(),
                "approx_kl": ((ratio - 1) - log_ratio).mean().item(),
                "clip_fraction": ((ratio - 1).abs() > self.clip_epsilon).float().mean().item(),
            }
