from __future__ import annotations

import logging

import numpy as np

LOGGER = logging.getLogger(__name__)

from .types import FloatArray, KalmanConfig, Quad


class KalmanCornerFilter:
    """Strategy: 16-state constant-velocity Kalman filter over four corners."""

    def __init__(self, config: KalmanConfig) -> None:
        self._config = config
        self._transition = np.eye(16, dtype=np.float64)
        for corner in range(4):
            base = corner * 4
            self._transition[base, base + 2] = 1.0
            self._transition[base + 1, base + 3] = 1.0
        self._measurement = np.zeros((8, 16), dtype=np.float64)
        for corner in range(4):
            self._measurement[corner * 2, corner * 4] = 1.0
            self._measurement[corner * 2 + 1, corner * 4 + 1] = 1.0
        self._process_noise = np.zeros((16, 16), dtype=np.float64)
        for corner in range(4):
            self._process_noise[corner * 4 + 2, corner * 4 + 2] = config.q**2
            self._process_noise[corner * 4 + 3, corner * 4 + 3] = config.q**2
        self._measurement_noise = np.eye(8, dtype=np.float64) * config.r**2
        self._position_indices = np.array([0, 1, 4, 5, 8, 9, 12, 13], dtype=np.intp)
        self._state: FloatArray | None = None
        self._covariance: FloatArray | None = None

    @property
    def initialised(self) -> bool:
        """Whether the filter has a state."""
        return self._state is not None

    @property
    def transition_matrix(self) -> FloatArray:
        """Return the 16x16 state transition matrix."""
        return self._transition.copy()

    @property
    def measurement_matrix(self) -> FloatArray:
        """Return the 8x16 measurement matrix."""
        return self._measurement.copy()

    @property
    def process_noise(self) -> FloatArray:
        """Return the 16x16 process noise matrix."""
        return self._process_noise.copy()

    @property
    def measurement_noise(self) -> FloatArray:
        """Return the 8x8 measurement noise matrix."""
        return self._measurement_noise.copy()

    @property
    def state(self) -> FloatArray:
        """Return a copy of the 16x1 state."""
        if self._state is None:
            raise RuntimeError("filter is not initialised")
        return self._state.copy()

    @property
    def covariance(self) -> FloatArray:
        """Return a copy of the 16x16 covariance."""
        if self._covariance is None:
            raise RuntimeError("filter is not initialised")
        return self._covariance.copy()

    def initialise(self, measurement: Quad) -> None:
        """Start from a measurement with zero velocity and large velocity variance."""
        state = np.zeros((16, 1), dtype=np.float64)
        state[self._position_indices, 0] = measurement.points.reshape(-1)
        covariance = np.zeros((16, 16), dtype=np.float64)
        for corner in range(4):
            base = corner * 4
            covariance[base, base] = self._config.r**2
            covariance[base + 1, base + 1] = self._config.r**2
            covariance[base + 2, base + 2] = self._config.initial_velocity_var
            covariance[base + 3, base + 3] = self._config.initial_velocity_var
        self._state = state
        self._covariance = covariance

    def predict(self) -> Quad | None:
        """Advance the state and return predicted corners."""
        if self._state is None or self._covariance is None:
            return None
        self._state = self._transition @ self._state
        self._covariance = (
            self._transition @ self._covariance @ self._transition.T
            + self._process_noise
        )
        self._covariance = (self._covariance + self._covariance.T) / 2.0
        return self._current_quad()

    def correct(self, measurement: Quad) -> Quad:
        """Fold a measured quad into the state."""
        if self._state is None or self._covariance is None:
            raise RuntimeError("filter is not initialised")
        observed = measurement.points.reshape(-1, 1)
        innovation_covariance = (
            self._measurement @ self._covariance @ self._measurement.T
            + self._measurement_noise
        )
        gain = np.linalg.solve(
            innovation_covariance, self._measurement @ self._covariance
        ).T
        innovation = observed - self._measurement @ self._state
        self._state = self._state + gain @ innovation
        identity = np.eye(16, dtype=np.float64)
        self._covariance = (identity - gain @ self._measurement) @ self._covariance
        self._covariance = (self._covariance + self._covariance.T) / 2.0
        return self._current_quad()

    def predict_then_correct(self, measurement: Quad) -> Quad:
        """Initialise on first use, otherwise predict and correct."""
        if self._state is None:
            self.initialise(measurement)
            return measurement
        self.predict()
        return self.correct(measurement)

    def reset(self) -> None:
        """Forget the current state."""
        self._state = None
        self._covariance = None

    def _current_quad(self) -> Quad:
        """Convert state positions into a quad."""
        if self._state is None:
            raise RuntimeError("filter is not initialised")
        return Quad(self._state[self._position_indices, 0].reshape(4, 2))


class NullCornerFilter:
    """Null Object: no smoothing, measurements pass through unchanged."""

    def __init__(self) -> None:
        self._last: Quad | None = None

    @property
    def initialised(self) -> bool:
        """Whether a measurement has been seen."""
        return self._last is not None

    def predict_then_correct(self, measurement: Quad) -> Quad:
        """Return the measurement unchanged."""
        self._last = measurement
        return measurement

    def predict(self) -> Quad | None:
        """Return the last measurement."""
        return self._last

    def reset(self) -> None:
        """Forget the last measurement."""
        self._last = None
