"""Vector rollout GAE with distinct bootstrap and episode-boundary masks."""

import numpy as np


def vector_autoreset_mode(env):
    """Read reset timing through pass-through wrappers without assuming a mode."""
    while env is not None:
        mode = getattr(env, "autoreset_mode", None)
        if mode is not None:
            return mode
        mode = getattr(env, "metadata", {}).get("autoreset_mode")
        if mode is not None:
            return mode
        env = getattr(env, "env", None)
    return None


def truncation_bootstrap_values(value_function, next_obs, terminations, truncations,
                                infos, *, autoreset_mode=None):
    """Evaluate only truncated, nonterminal episodes at their final observation.

    Same-step reset replaces next_obs with reset observations: use Gymnasium's
    final_obs (or legacy final_observation), respecting its per-worker mask.
    Next-step/disabled reset still returns final observations in next_obs.
    Unknown reset timing must not silently bootstrap a reset observation.
    """
    indices = np.flatnonzero(np.asarray(truncations, dtype=bool)
                             & ~np.asarray(terminations, dtype=bool))
    result = np.zeros(len(terminations), dtype=np.float32)
    if not len(indices):
        return result
    mode = getattr(autoreset_mode, "value", autoreset_mode)
    final_observations = []
    for index in indices:
        observation = None
        for key in ("final_obs", "final_observation"):
            if key in infos and (f"_{key}" not in infos or infos[f"_{key}"][index]):
                observation = infos[key][index]
                if observation is not None:
                    break
        if observation is None:
            if mode not in ("NextStep", "Disabled"):
                raise ValueError(f"Missing final observation for truncated worker {index}; "
                                 f"autoreset_mode={mode!r}")
            observation = next_obs[index]
        final_observations.append(np.array(observation, copy=True))
    result[indices] = np.asarray(value_function(np.stack(final_observations)), dtype=np.float32)
    return result


def compute_vector_gae(rewards, values, dones, next_value, gamma=0.99, lam=0.95,
                       *, terminations=None, truncation_values=None):
    """dones cuts the GAE trace; only true terminations suppress bootstrap.

    truncation_values stores V(final observation), not the value after reset.
    Omitting the new arguments retains the legacy terminal-only calling API.
    All rollout arrays have shape (time, workers); next_value has (workers,).
    Reject unintended broadcasting and inconsistent episode masks.
    """
    rewards = np.asarray(rewards)
    values = np.asarray(values)
    next_value = np.asarray(next_value)
    if rewards.ndim != 2 or any(dim == 0 for dim in rewards.shape):
        raise ValueError("rewards must have non-empty (time, workers) shape")
    shape = rewards.shape
    if values.shape != shape:
        raise ValueError(f"values shape {values.shape} must match rewards shape {shape}")
    if next_value.shape != (shape[1],):
        raise ValueError(f"next_value must have shape ({shape[1]},)")

    def checked_mask(mask, name):
        mask = np.asarray(mask)
        if mask.shape != shape:
            raise ValueError(f"{name} shape {mask.shape} must match rewards shape {shape}")
        if not np.all((mask == 0) | (mask == 1)):
            raise ValueError(f"{name} must contain only boolean or 0/1 entries")
        return mask.astype(bool)

    boundaries = checked_mask(dones, "dones")
    terminals = boundaries if terminations is None else checked_mask(terminations, "terminations")
    if np.any(terminals & ~boundaries):
        raise ValueError("True termination must also be an episode boundary")
    time_limits = boundaries & ~terminals
    if truncation_values is None:
        if np.any(time_limits):
            raise ValueError("Time limits require final-observation truncation_values")
        truncation_values = np.zeros_like(values)
    else:
        truncation_values = np.asarray(truncation_values)
        if truncation_values.shape != shape:
            raise ValueError(f"truncation_values shape {truncation_values.shape} must match rewards shape {shape}")
        if not np.all(np.isfinite(truncation_values[time_limits])):
            raise ValueError("Time limits require finite final-observation truncation_values")
    advantages = np.zeros(rewards.shape, dtype=np.float32)
    last_gae = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in reversed(range(len(rewards))):
        next_val = next_value if t == len(rewards) - 1 else values[t + 1]
        bootstrap = np.where(boundaries[t], truncation_values[t], next_val)
        bootstrap = np.where(terminals[t], 0.0, bootstrap)
        delta = rewards[t] + gamma * bootstrap - values[t]
        last_gae = delta + gamma * lam * (1.0 - boundaries[t]) * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values
