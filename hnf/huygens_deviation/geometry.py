# -*- coding: utf-8 -*-
"""Station-graph geometry helpers (haversine, local km coords)."""

from __future__ import annotations

import math

import numpy as np
import torch


EARTH_RADIUS_KM = 6371.0


def haversine_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray | float:
    """Great-circle distance in km."""
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def latlon_to_local_km(
    lats: np.ndarray,
    lons: np.ndarray,
    lat0: float | None = None,
    lon0: float | None = None,
) -> np.ndarray:
    """Map lat/lon to local easting/northing (km) about (lat0, lon0)."""
    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)
    if lat0 is None:
        lat0 = float(np.mean(lats))
    if lon0 is None:
        lon0 = float(np.mean(lons))
    lat0_r = math.radians(lat0)
    east = (lons - lon0) * (math.pi / 180.0) * EARTH_RADIUS_KM * math.cos(lat0_r)
    north = (lats - lat0) * (math.pi / 180.0) * EARTH_RADIUS_KM
    return np.stack([east, north], axis=-1).astype(np.float32)


def pairwise_distance_km(xy_km: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Pairwise Euclidean distance matrix from local km coordinates (N, 2)."""
    if isinstance(xy_km, torch.Tensor):
        diff = xy_km[:, None, :] - xy_km[None, :, :]
        return torch.linalg.norm(diff, dim=-1)
    diff = xy_km[:, None, :] - xy_km[None, :, :]
    return np.linalg.norm(diff, axis=-1).astype(np.float32)
