"""Lip/mouth activity detection using MediaPipe Face Mesh.

Computes Mouth Aspect Ratio (MAR) per tracked face and decides
whether each face is actively speaking.
"""

import logging
from collections import deque

import cv2
import numpy as np

from utils.sync import FaceState, TrackedFrame

logger = logging.getLogger(__name__)

# MediaPipe 468-point landmark indices for lips
_LIP_UPPER = [82, 13, 312]
_LIP_LOWER = [87, 14, 317]
_LIP_CORNERS = [78, 308]


class LipDetector:
    """Computes MAR scores and speaking flags for each tracked face."""

    def __init__(self, config):
        import mediapipe as mp

        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=10,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._mar_threshold: float = config.lip.mar_threshold
        self._window: int = config.lip.mar_window_frames
        self._active_frames: int = config.lip.active_speaker_frames
        # Per-face rolling MAR history
        self._mar_history: dict[int, deque] = {}

    def _landmarks_to_array(self, landmarks, w: int, h: int) -> np.ndarray:
        """Convert MediaPipe landmark list to (468, 2) pixel array."""
        return np.array(
            [[lm.x * w, lm.y * h] for lm in landmarks.landmark],
            dtype=np.float32,
        )

    def compute_mar(self, pts: np.ndarray) -> float:
        """Compute Mouth Aspect Ratio from 468-point landmark array."""
        uppers = pts[_LIP_UPPER]
        lowers = pts[_LIP_LOWER]
        corners = pts[_LIP_CORNERS]

        vertical = np.mean(np.linalg.norm(uppers - lowers, axis=1))
        horizontal = np.linalg.norm(corners[0] - corners[1]) + 1e-6
        return float(vertical / horizontal)

    def is_speaking(self, face_id: int, mar: float) -> bool:
        """Update rolling MAR history and return True if actively speaking."""
        if face_id not in self._mar_history:
            self._mar_history[face_id] = deque(maxlen=self._window)
        self._mar_history[face_id].append(mar)
        n_open = sum(1 for m in self._mar_history[face_id] if m > self._mar_threshold)
        return n_open >= self._active_frames

    def process_frame(self, frame: np.ndarray, tracked: TrackedFrame) -> TrackedFrame:
        """Run FaceMesh on frame and annotate each FaceState with MAR + speaking flag."""
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return tracked

        # Build global landmark sets for the whole frame (one per detected face)
        all_pts = [self._landmarks_to_array(fl, w, h) for fl in results.multi_face_landmarks]

        updated_faces: list[FaceState] = []
        for fs in tracked.faces:
            # Find the face mesh closest to the tracked bbox center
            cx = (fs.bbox[0] + fs.bbox[2]) / 2
            cy = (fs.bbox[1] + fs.bbox[3]) / 2
            best_pts, best_dist = None, float("inf")
            for pts in all_pts:
                # Nose tip (landmark 1) as face center approximation
                nose = pts[1]
                dist = float(np.hypot(nose[0] - cx, nose[1] - cy))
                if dist < best_dist:
                    best_dist = dist
                    best_pts = pts

            if best_pts is not None and best_dist < 100:
                mar = self.compute_mar(best_pts)
                speaking = self.is_speaking(fs.face_id, mar)
                updated_faces.append(
                    FaceState(
                        face_id=fs.face_id,
                        bbox=fs.bbox,
                        face_embedding=fs.face_embedding,
                        mar_score=mar,
                        is_speaking=speaking,
                    )
                )
            else:
                updated_faces.append(fs)

        return TrackedFrame(
            timestamp=tracked.timestamp,
            faces=updated_faces,
            raw_frame=tracked.raw_frame,
        )
