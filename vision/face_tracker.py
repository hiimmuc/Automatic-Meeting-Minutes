"""Face detection (InsightFace) + tracking (DeepSORT) with persistent face IDs."""

import logging

import numpy as np

from utils.sync import (
    FaceState,
    TrackedFrame,
    raw_video_queue,
    shutdown_event,
    tracked_frames_queue,
)

logger = logging.getLogger(__name__)


class FaceTracker:
    """Detects faces via InsightFace and maintains persistent IDs via DeepSORT."""

    def __init__(self, config):
        import insightface
        from deep_sort_realtime.deepsort_tracker import DeepSort

        logger.info(f"Loading InsightFace model '{config.local.insightface_model}'...")
        self._app = insightface.app.FaceAnalysis(
            name=config.local.insightface_model,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self._app.prepare(ctx_id=0, det_size=(640, 640))
        logger.info("InsightFace loaded.")

        self._tracker = DeepSort(
            max_age=config.video.deepsort_max_age,
            n_init=config.video.deepsort_min_hits,
        )

    def process_frame(self, frame: np.ndarray, timestamp: float) -> TrackedFrame:
        """Detect + track faces and return a TrackedFrame with FaceState objects."""
        faces = self._app.get(frame)

        # Build detection list for DeepSORT: ([x,y,w,h], confidence, embedding)
        detections = []
        face_embeds: list[np.ndarray] = []
        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)
            w, h = max(x2 - x1, 1), max(y2 - y1, 1)
            embed = face.embedding if face.embedding is not None else np.zeros(512)
            detections.append(([x1, y1, w, h], float(face.det_score), embed))
            face_embeds.append(embed)

        tracks = self._tracker.update_tracks(detections, frame=frame)

        face_states: list[FaceState] = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            ltrb = track.to_ltrb()
            bbox = np.array(ltrb, dtype=float)
            # Best-effort: retrieve the face embedding stored in the track
            embed = self._get_track_embedding(track)
            face_states.append(
                FaceState(
                    face_id=int(track.track_id),
                    bbox=bbox,
                    face_embedding=embed,
                )
            )

        return TrackedFrame(
            timestamp=timestamp,
            faces=face_states,
            raw_frame=frame,
        )

    def _get_track_embedding(self, track) -> np.ndarray | None:
        """Extract the most recent feature embedding from a DeepSORT track."""
        try:
            feat = track.get_feature()
            if feat is not None:
                return np.array(feat, dtype=np.float32)
        except Exception:
            pass
        return None

    def run(self) -> None:
        """Process frames from raw_video_queue and push TrackedFrames downstream."""
        logger.info("FaceTracker started.")
        while not shutdown_event.is_set():
            try:
                video_frame = raw_video_queue.get(timeout=0.5)
            except Exception:
                continue

            tracked = self.process_frame(video_frame.frame, video_frame.timestamp)
            if not tracked_frames_queue.full():
                tracked_frames_queue.put_nowait(tracked)

        logger.info("FaceTracker stopped.")
