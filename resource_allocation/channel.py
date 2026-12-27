"""Correlated field channels and interference-rejection combining."""
import math

import numpy as np


def _complex_normal(rng: np.random.Generator, size: int) -> np.ndarray:
    return (rng.normal(size=size) + 1j * rng.normal(size=size)) / math.sqrt(2.0)


def build_real_channel_vectors(
    positions: np.ndarray,
    *,
    seed: int,
    receiver_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rx_antennas: int = 256,
    reference_power_gain: float = 1e-5,
    pathloss_exponent: float = 3.0,
    rician_k_db: float = 10.0,
    blockage_probability: float = 0.0,
    blockage_loss_db: float = 20.0,
    correlation_distance_m: float = 10.0,
    coherence_time_s: float = 0.5,
    slot_duration_s: float = 1.0,
    min_distance_m: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate correlated channels with fixed per-link blockage during each trial."""
    coordinates = np.asarray(positions, dtype=np.float64)
    if coordinates.ndim != 3 or coordinates.shape[2] != 3:
        raise ValueError("positions must have shape (frames, UAVs, 3)")
    receiver = np.asarray(tuple(receiver_xyz), dtype=np.float64)
    if receiver.shape != (3,) or not np.all(np.isfinite(receiver)):
        raise ValueError("receiver_xyz must contain three finite coordinates")
    positive = (
        rx_antennas,
        reference_power_gain,
        pathloss_exponent,
        correlation_distance_m,
        coherence_time_s,
        slot_duration_s,
        min_distance_m,
    )
    if any(not math.isfinite(float(value)) or value <= 0 for value in positive):
        raise ValueError("all channel dimensions and scale parameters must be positive")
    if not 0 <= blockage_probability <= 1:
        raise ValueError("blockage_probability must be between 0 and 1")
    if not math.isfinite(blockage_loss_db) or blockage_loss_db < 0:
        raise ValueError("blockage_loss_db must be nonnegative and finite")

    frame_count, drone_count, _ = coordinates.shape
    link_vectors = coordinates - receiver
    distances = np.maximum(np.linalg.norm(link_vectors, axis=2), min_distance_m)
    rng = np.random.default_rng(seed)
    blocked_links = rng.random(drone_count) < blockage_probability
    attenuation = np.where(blocked_links, 10.0 ** (-blockage_loss_db / 10.0), 1.0)
    gain = reference_power_gain * distances ** (-pathloss_exponent) * attenuation
    channel_vectors = np.empty((frame_count, drone_count, rx_antennas), dtype=np.complex128)
    antenna_indices = np.arange(rx_antennas, dtype=np.float64)
    scatter = [_complex_normal(rng, rx_antennas) for _ in range(drone_count)]
    los_k_factor = 10.0 ** (rician_k_db / 10.0)

    for frame in range(frame_count):
        for uav in range(drone_count):
            if frame:
                displacement = np.linalg.norm(coordinates[frame, uav] - coordinates[frame - 1, uav])
                correlation = math.exp(-displacement / correlation_distance_m - slot_duration_s / coherence_time_s)
                innovation = _complex_normal(rng, rx_antennas)
                scatter[uav] = (correlation * scatter[uav]
                                + math.sqrt(1.0 - correlation * correlation) * innovation)

            # Blocked links have only the scattered component.
            fading = scatter[uav]
            if not blocked_links[uav]:
                x, y, _ = link_vectors[frame, uav]
                azimuth = math.atan2(y, x)
                steering = np.exp(-1j * math.pi * antenna_indices * math.sin(azimuth))
                fading = (math.sqrt(los_k_factor / (los_k_factor + 1)) * steering
                          + math.sqrt(1 / (los_k_factor + 1)) * fading)
            channel_vectors[frame, uav] = math.sqrt(gain[frame, uav]) * fading
    return channel_vectors, blocked_links


def irc_channel_matrix(channel_vectors, noise):
    """Compute IRC gains for all UAVs at unit reference power."""
    channels = np.asarray(channel_vectors, dtype=np.complex128)
    if channels.ndim != 2 or not channels.size or not np.isfinite(channels).all():
        raise ValueError("Expected a finite channel matrix with shape (users, antennas)")
    if not np.isfinite(noise) or noise <= 0:
        raise ValueError("Noise must be positive and finite")

    users = len(channels)
    matrix = np.zeros((users, users))
    for k, desired in enumerate(channels):
        others = channels[np.arange(users) != k].T
        gram = others.conj().T @ others + noise * np.eye(users - 1)
        rhs = others.conj().T @ desired
        try:
            coefficients = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            coefficients = np.linalg.pinv(gram) @ rhs
        combiner = desired - others @ coefficients
        norm = np.linalg.norm(combiner)
        if norm > np.finfo(float).tiny:
            combiner /= norm
            matrix[k] = np.abs(channels @ combiner.conj()) ** 2
    return matrix
