"""Allocation methods for the three-UAV replay."""
import math

import cvxpy as cp
import numpy as np


METHODS = ("remember", "sencen", "comcen", "faircen", "memcen")
DEFAULT_SOLVER = "pso"
MEMCEN_SOLVERS = (DEFAULT_SOLVER, "enum")


def sample_rates(samples, power, config):
    received = samples * power
    signal = np.diagonal(received, axis1=1, axis2=2)
    interference = received.sum(axis=2) - signal
    return (config["B"] * np.log2(1 + signal / (interference + config["sigma2"]))).mean(axis=0)


def minimum_power(matrix, active, required, config):
    """Solve the coupled SINR inequalities at equality on an active subset."""
    idx = np.flatnonzero(active)
    power = np.zeros(len(active))
    if not len(idx):
        return power
    gain = matrix[idx, idx]
    if np.any(gain <= 0):
        return None
    targets = np.exp2(required[idx]) - 1
    coupling = targets[:, None] * matrix[np.ix_(idx, idx)] / gain[:, None]
    np.fill_diagonal(coupling, 0)
    tol = 1e-8
    if max(abs(np.linalg.eigvals(coupling))) >= 1 - tol:
        return None
    power[idx] = np.linalg.solve(np.eye(len(idx)) - coupling, targets * config["sigma2"] / gain)
    if not np.isfinite(power).all() or min(power) < -tol:
        return None
    power = np.maximum(power, 0)
    if power.max() > config["P_max"] + tol or power.sum() > config["P_sum"] + tol:
        return None
    achieved = sample_rates(matrix[None], power, config) / config["B"]
    if np.any(achieved[idx] < required[idx] - tol):
        return None
    return power


def solve_discrete(matrix, required, qom, config):
    """MemCen enumerates all subsets, including the empty initial solution."""
    n = len(required)
    active, power = np.zeros(n, dtype=bool), np.zeros(n)
    # Equal utility favors fewer uploads, then less power, then the first mask.
    best = 0.0
    for mask in range(1, 1 << n):
        candidate = (mask & (1 << np.arange(n))) != 0
        p = minimum_power(matrix, candidate, required, config)
        if p is None:
            continue
        utility = float(qom @ candidate)
        prefer = candidate.sum() < active.sum() or (
            candidate.sum() == active.sum() and p.sum() < power.sum() - 1e-12
        )
        if utility > best + 1e-12 or (abs(utility - best) <= 1e-12 and prefer):
            active, power, best = candidate, p, utility
    return active, power


def surrogates(samples, prev, power, noise):
    """Lower bounds on spectral efficiency, linearized at the last power vector."""
    result = []
    indices = range(len(prev))
    ln2 = math.log(2)
    for k in indices:
        terms = []
        for h in samples:
            base = sum(h[k, j] * prev[j] / noise for j in indices if j != k) + 1.0
            total = sum(h[k, j] * power[j] / noise for j in indices) + 1.0
            other = sum(h[k, j] * power[j] / noise for j in indices if j != k) + 1.0
            terms.append(cp.log(total) / ln2 - math.log(base) / ln2 - other / base / ln2 + 1 / ln2)
        result.append(cp.sum(cp.hstack(terms)) / len(terms))
    return result


def linear_penalty(x, last_x, beta):
    """Tangent upper bound on sum(x_k * (1 - x_k)) / beta at last_x."""
    return (cp.sum(last_x**2 + x) - 2 * (last_x @ x)) / beta


def solve_iterative(method, samples, required, config, qom):
    """SenCen and MemCen optimize selection and power. ComCen and FairCen optimize power."""
    n = len(required)
    prev = np.full(n, config["P_sum"] / n)
    last_x = np.full(n, 0.5)
    joint = method in ("sencen", "memcen")
    for _ in range(20):
        x = cp.Variable(n, nonneg=True) if joint else None
        p = cp.Variable(n, nonneg=True)
        bounds = surrogates(samples, prev, p, config["sigma2"])
        constraints = [p >= 0, p <= config["P_max"], cp.sum(p) <= config["P_sum"]]
        if joint:
            penalty = linear_penalty(x, last_x, config["beta"])
            constraints = [bounds[i] >= x[i] * required[i] for i in range(n)] + constraints
            constraints.extend([x <= 1, x >= 0])

        if method == "sencen":
            objective = cp.Minimize(-cp.sum(x) + penalty)
        elif method == "comcen":
            objective = cp.Maximize(cp.sum(cp.hstack(bounds)))
        elif method == "faircen":
            objective = cp.Maximize(cp.min(cp.hstack(bounds)))
        elif method == "memcen":
            objective = cp.Minimize(-(qom @ x) + penalty)
        else:
            raise ValueError(f"Unknown iterative method: {method}")

        problem = cp.Problem(objective, constraints)
        problem.solve(solver=cp.CLARABEL)
        if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"{method} solver status: {problem.status}")
        prev = p.value
        if joint:
            last_x = x.value
    if not joint:
        last_x = sample_rates(samples, prev, config) / config["B"] >= required
    return last_x, prev


def finalize_uploads(selection, power, samples, bits, config):
    """Apply the published run's threshold and ordered one-second deadline tolerance."""
    active = selection >= 0.8
    final = np.where(active, power, 0.0)
    for k in np.flatnonzero(active):
        rate = sample_rates(samples, final, config)[k]
        if rate <= 0 or bits[k] / rate > config["T_total"] + 1:
            active[k] = False
            final[k] = 0
    if not np.isfinite(final).all() or final.min() < 0:
        raise RuntimeError("Invalid power allocation")
    if final.max() > config["P_max"] + 1e-6 or final.sum() > config["P_sum"] + 1e-6:
        raise RuntimeError("Power budget exceeded")
    return active, final


def solve_trial(method, effective, bits, qom, config, *, memcen_solver=DEFAULT_SOLVER):
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if memcen_solver not in MEMCEN_SOLVERS:
        raise ValueError(f"Unknown MemCen solver: {memcen_solver}")
    if method == "remember":
        # Keep the initial memory without requesting any uploads.
        return np.zeros(len(bits), dtype=bool), np.zeros(len(bits)), 0.0, 0.0

    if method == "memcen" and memcen_solver == "pso":
        indices = np.linspace(0, len(effective) - 1, min(len(effective), 10), dtype=int)
        samples = effective[indices]
    else:
        samples = np.median(effective, axis=0, keepdims=True)

    required = bits / (config["T_total"] * config["B"])
    if method == "memcen" and memcen_solver == "enum":
        x, power = solve_discrete(samples[0], required, qom, config)
    else:
        x, power = solve_iterative(method, samples, required, config, qom)

    raw_rate = sample_rates(samples, power, config).sum()
    active, final = finalize_uploads(x, power, samples, bits, config)
    return active, final, raw_rate, sample_rates(samples, final, config).sum()
