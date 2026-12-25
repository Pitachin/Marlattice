# PPO, formula by formula

This page derives what [`ppo.py`](https://github.com/Pitachin/Marlattice/blob/main/src/marlattice/ppo.py) computes and names the matching code. You need basic probability, derivatives, and the idea of a neural network. For the full story, read the [PPO paper](https://arxiv.org/abs/1707.06347) and the [GAE paper](https://arxiv.org/abs/1506.02438).

## Setting

At tick $t$, robot $i$ sees its observation $o_t^i$, picks an action $a_t^i$, and receives a reward $r_t^i$. All robots use the **same** two functions:

- the **actor** $\pi_\theta(a \mid o)$, a probability for each of the five actions;
- the **critic** $V_\theta(o)$, a guess of the discounted reward still to come.

The goal is a high expected return, where a reward $k$ ticks away counts $\gamma^k$ as much ($\gamma = 0.99$):

$$G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \dots$$

From here on, the robot index is left out. Every formula applies to each robot separately.

## Stage 1: collect experience

`SharedPPO._collect` plays 256 ticks (`rollout_steps`) with the current policy. For each robot and tick it stores the observation, the action, $\log \pi_\text{old}(a_t \mid o_t)$, $V(o_t)$, $V(o_{t+1})$, the reward, and two flags:

- **terminated**: every robot arrived, so there is no future reward;
- **truncated**: time ran out. The future was cut off but not worthless.

$V(o_{t+1})$ uses the observation returned by `step()`, before any reset.

## Stage 2: was the action better than expected?

The **TD error** compares what happened with what the critic expected:

$$\delta_t = r_t + \gamma\,(1 - \text{terminated}_t)\,V(o_{t+1}) - V(o_t)$$

A positive $\delta_t$ is a pleasant surprise. After a timeout, $V(o_{t+1})$ stays in the formula because the robot could have kept collecting reward.

One TD error looks only one tick ahead and trusts the critic for the rest. The sum of $k$ of them telescopes, because each $V(o_{t+1})$ cancels with the next term:

$$\sum_{l=0}^{k-1} \gamma^l \delta_{t+l} = r_t + \gamma r_{t+1} + \dots + \gamma^{k-1} r_{t+k-1} + \gamma^k V(o_{t+k}) - V(o_t)$$

A larger $k$ relies less on the critic (less bias) but adds more randomness (more variance). **Generalized advantage estimation** averages all choices of $k$ with weights that shrink by $\lambda = 0.95$. This simplifies to one backward loop:

$$A_t = \delta_t + \gamma \lambda\,(1 - \text{ended}_t)\,A_{t+1}$$

Here $\text{ended}_t$ is 1 after a termination **or** a truncation, so nothing leaks in from the next episode. This is `_generalized_advantages`.

### Check it by hand

Take $\gamma = \lambda = 0.5$ and an episode of three ticks that terminates:

| $t$ | $r_t$ | $V(o_t)$ | $V(o_{t+1})$ | $\delta_t$ | $A_t$ |
|---:|---:|---:|---:|---|---|
| 0 | 1 | 1 | 2 | $1 + 0.5 \cdot 2 - 1 = 1$ | $1 + 0.25 \cdot (-0.5) = 0.875$ |
| 1 | 0 | 2 | 4 | $0 + 0.5 \cdot 4 - 2 = 0$ | $0 + 0.25 \cdot (-2) = -0.5$ |
| 2 | 2 | 4 | ignored | $2 + 0 - 4 = -2$ | $-2$ |

`test_gae_by_hand` in `tests/test_ppo.py` checks these numbers.

The critic's target is $A_t + V(o_t)$. The actor uses advantages rescaled to mean 0 and standard deviation 1, which keeps the step size similar from one update to the next.

## Stage 3: improve, but not too far

The policy gradient raises the probability of actions with a positive advantage. The data came from the *old* policy, so the step is only trustworthy while the new policy stays close to it. PPO measures the change with the probability ratio

$$\rho_t = \frac{\pi_\theta(a_t \mid o_t)}{\pi_\text{old}(a_t \mid o_t)} = \exp\big(\log \pi_\theta - \log \pi_\text{old}\big)$$

and maximizes the clipped objective, with $\epsilon = 0.2$:

$$L^\text{clip} = \text{mean of } \min\big(\rho_t A_t,\ \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,A_t\big)$$

| $A_t$ | $\rho_t$ | $\rho_t A_t$ | Clipped term | $\min$ | Does the gradient still push? |
|---:|---:|---:|---:|---:|---|
| $+1$ | 0.5 | 0.5 | 0.8 | 0.5 | Yes, toward a higher probability |
| $+1$ | 1.5 | 1.5 | 1.2 | 1.2 | No, it already rose enough |
| $-1$ | 0.5 | -0.5 | -0.8 | -0.8 | No, it already fell enough |
| $-1$ | 1.5 | -1.5 | -1.2 | -1.5 | Yes, toward a lower probability |

So the clip removes the reward for moving further in the *right* direction, but it always allows a mistake to be corrected.

`SharedPPO._learn` minimizes one loss with three parts:

$$\text{loss} = -L^\text{clip} + 0.5 \cdot \text{mean}\big(V(o_t) - \text{target}_t\big)^2 - 0.01 \cdot \text{mean entropy}$$

The entropy bonus rewards keeping some randomness, so the policy keeps exploring. Each rollout is used for 4 passes (`epochs`) in minibatches of 64, with Adam and a gradient norm limit of 0.5.

## What update() reports

| Metric | Meaning |
|---|---|
| `mean_step_reward` | Average reward per robot and tick in the rollout |
| `value_loss` | Mean squared error of the critic |
| `approx_kl` | $\text{mean}\big((\rho - 1) - \log \rho\big)$, an estimate of how far the policy moved |
| `clip_fraction` | Share of samples with $\lvert \rho - 1 \rvert > \epsilon$ |

## Design decisions and limits

- **Each robot is a separate training sample.** Given their observations, the robots choose independently, so $\log \pi(a^1, a^2) = \log \pi(a^1) + \log \pi(a^2)$. The code clips each robot's ratio on its own and not the joint ratio. From one robot's view the others are part of a changing environment, so the single-agent theory behind PPO does not fully apply. This variant is often called IPPO with shared parameters.
- **The critic sees one robot's observation.** A centralized critic (MAPPO) is a possible extension.
- **Arrived robots stay in the training data.** Their actions have no effect, so these samples add noise to the actor.
- **The policy does not see the clock.** Two moments that look the same get the same action probabilities. This matters for the [information experiment](experiment.md).
- **The learning rate falls to 0 in `train.py`.** Good policies sometimes collapsed for a while during training. Decay is common practice, but our own check (16 seeds: 1 of 240 checkpoints failed without decay, 0 of 240 with it) is too small to show that it helps.

## Questions to test yourself

1. Set $\lambda = 0$ and $\lambda = 1$ in the hand example. Which one equals the plain TD error, and which one uses all the rewards?
2. Why is `next_values` computed before the reset and not after it?
3. What happens to the clip table if `min` becomes `max`? Change it, train again, and compare.
