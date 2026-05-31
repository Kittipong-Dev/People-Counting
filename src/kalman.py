"""Small constant-velocity Kalman wrapper for foot-point tracking."""

from __future__ import annotations

import cv2
import numpy as np


class FootPointKalman:
    """Tracks a 2D foot point with state [x, y, vx, vy]."""

    def __init__(self, initial_position: tuple[int, int]) -> None:
        self.filter = cv2.KalmanFilter(4, 2)
        self.filter.transitionMatrix = self._transition_matrix(dt=1.0)
        self.filter.measurementMatrix = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ],
            dtype=np.float32,
        )
        self.filter.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.filter.measurementNoiseCov = np.eye(2, dtype=np.float32) * 8.0
        self.filter.errorCovPost = np.eye(4, dtype=np.float32)

        x, y = initial_position
        self.filter.statePost = np.array([[x], [y], [0], [0]], dtype=np.float32)
        self._last_prediction = (int(x), int(y))

    def predict(self, dt: float = 1.0) -> tuple[int, int]:
        """Predict the current position after dt frames/time units."""
        dt = max(float(dt), 1e-3)
        self.filter.transitionMatrix = self._transition_matrix(dt)
        prediction = self.filter.predict()
        self._last_prediction = (int(prediction[0, 0]), int(prediction[1, 0]))
        return self._last_prediction

    def correct(self, measured_position: tuple[int, int]) -> tuple[int, int]:
        measurement = np.array([[measured_position[0]], [measured_position[1]]], dtype=np.float32)
        corrected = self.filter.correct(measurement)
        return int(corrected[0, 0]), int(corrected[1, 0])

    @property
    def velocity(self) -> tuple[float, float]:
        state = self.filter.statePost
        return float(state[2, 0]), float(state[3, 0])

    @property
    def predicted_position(self) -> tuple[int, int]:
        return self._last_prediction

    @staticmethod
    def _transition_matrix(dt: float) -> np.ndarray:
        return np.array(
            [
                [1, 0, dt, 0],
                [0, 1, 0, dt],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
