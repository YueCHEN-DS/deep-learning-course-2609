"""Professor-compatible delayed execution, daily marking, and PPO environment."""
import numpy as np
try:
    import gymnasium as gym
    from gymnasium import spaces
    BaseEnv = gym.Env
except ImportError:
    gym = None
    spaces = None
    BaseEnv = object

from src.rl.common import logits_to_weights


def portfolio_path(prices, weights, execution, end):
    """Daily wealth relatives, including the execution close at relative wealth 1."""
    p = np.asarray(prices, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (8,) or not np.isfinite(w).all() or (w < 0).any() or abs(w.sum() - 1) > 1e-6:
        raise ValueError("Invalid target weights")
    return (p[execution:end + 1] / p[execution]) @ w[:7] + w[7]


def _metrics(values, phase):
    values = np.asarray(values, dtype=np.float64)
    returns = np.diff(values) / values[:-1]
    years = max(len(returns), 1) / 252.0
    volatility = float(np.std(returns, ddof=1) * np.sqrt(252)) if len(returns) > 1 else 0.0
    sharpe = float(np.mean(returns) * 252 / volatility) if volatility > 0 else 0.0
    drawdown = float(np.max(1 - values / np.maximum.accumulate(values)))
    return {"phase": int(phase), "total_return": float(values[-1] / values[0] - 1),
            "final_value": float(values[-1]), "cagr": float((values[-1] / values[0]) ** (1 / years) - 1),
            "annualized_volatility": volatility, "sharpe": sharpe, "max_drawdown": drawdown,
            "daily_values": values.tolist()}


def _evaluate(weight_getter, prices, start_idx, end_idx):
    phases = []
    for phase in range(21):
        decision = int(start_idx) + phase
        if decision + 1 >= end_idx:
            continue
        nav = 10000.0
        values = []
        while decision + 1 <= end_idx:
            execution = decision + 1
            next_execution = min(decision + 22, int(end_idx))
            relative = portfolio_path(prices, weight_getter(decision), execution, next_execution)
            segment = nav * relative
            values.extend(segment.tolist() if not values else segment[1:].tolist())
            nav = float(segment[-1])
            if next_execution >= end_idx:
                break
            decision += 21
        phases.append(_metrics(values, phase))
    if not phases:
        raise ValueError("Insufficient evaluation rows")
    mean_log = float(np.mean([np.log(m["final_value"] / 10000) for m in phases]))
    worst_dd = max(m["max_drawdown"] for m in phases)
    return {"mean_log_wealth": mean_log, "geometric_mean_final_value": float(10000 * np.exp(mean_log)),
            "max_drawdown": float(worst_dd), "qualifies": bool(worst_dd <= .25), "phases": phases}


def evaluate_policy(policy_callable, prices, observations, start_idx, end_idx):
    return _evaluate(lambda index: policy_callable(observations[index]), prices, start_idx, end_idx)


def evaluate_weights(weights_by_idx, prices, start_idx, end_idx):
    return _evaluate(lambda index: weights_by_idx[index], prices, start_idx, end_idx)


class PortfolioEnv(BaseEnv):
    metadata = {"render_modes": []}

    def __init__(self, prices, observations, start_idx, end_idx, phase=0, drawdown_penalty=2.0):
        if spaces is None:
            raise ImportError("Install gymnasium for RL training")
        self.prices = np.asarray(prices, dtype=np.float64)
        self.observations = np.asarray(observations, dtype=np.float32)
        self.start_idx, self.end_idx = int(start_idx), int(end_idx)
        self.phase = int(phase)
        self.drawdown_penalty = float(drawdown_penalty)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(35,), dtype=np.float32)
        self.action_space = spaces.Box(-8.0, 8.0, shape=(8,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.decision = self.start_idx + self.phase
        self.nav = self.peak = 10000.0
        self.max_drawdown = 0.0
        self.daily_values = [self.nav]
        if self.decision + 22 > self.end_idx:
            raise ValueError("No fully observed training holding interval")
        return self.observations[self.decision].copy(), {}

    def step(self, action):
        weights = logits_to_weights(action)
        execution = self.decision + 1
        end = self.decision + 22
        old_nav, old_dd = self.nav, self.max_drawdown
        segment = self.nav * portfolio_path(self.prices, weights, execution, end)
        for value in segment[1:]:
            self.peak = max(self.peak, float(value))
            self.max_drawdown = max(self.max_drawdown, 1 - float(value) / self.peak)
            self.daily_values.append(float(value))
        self.nav = float(segment[-1])
        reward = np.log(self.nav / old_nav) - self.drawdown_penalty * (
            max(0, self.max_drawdown - .25) - max(0, old_dd - .25))
        self.decision += 21
        terminated = self.decision + 22 > self.end_idx
        observation = self.observations[self.decision].copy()
        return observation, float(reward), terminated, False, {
            "nav": self.nav, "max_drawdown": self.max_drawdown, "weights": weights.tolist()}
