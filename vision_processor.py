from __future__ import annotations

import asyncio
import base64
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import aiortc
import av
import cv2
import numpy as np
from vision_agents.core.processors.base_processor import VideoProcessorPublisher
from vision_agents.core.utils.video_forwarder import VideoForwarder
from vision_agents.core.utils.video_track import QueuedVideoTrack

logger = logging.getLogger(__name__)

try:
    import face_recognition  # type: ignore

    _HAS_FACE_RECOGNITION = True
except Exception:
    face_recognition = None
    _HAS_FACE_RECOGNITION = False


@dataclass
class FaceSeen:
    face_id: str
    encoding: np.ndarray
    last_seen: float
    first_seen: float
    name: Optional[str] = None


class VisionAssistProcessor(VideoProcessorPublisher):
    """Lightweight real-time processor for obstacle and familiar-face support."""

    name = "vision_assist"

    def __init__(
        self,
        yolo_model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.4,
        fps: int = 5,
        device: str = "cpu",
        face_match_tolerance: float = 0.6,
        face_interval: float = 1.0,
        obstacle_ttl_seconds: float = 5.0,
    ) -> None:
        self.fps = fps
        self.conf_threshold = conf_threshold
        self.device = device
        self.face_match_tolerance = face_match_tolerance
        self.face_interval = face_interval
        self.obstacle_ttl_seconds = obstacle_ttl_seconds

        self._video_track = QueuedVideoTrack()
        self._video_forwarder: Optional[VideoForwarder] = None
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="vision_assist")
        self._shutdown = False

        self._yolo_model_path = yolo_model_path
        self._yolo: Optional[Any] = None
        self._yolo_load_attempted = False
        self._yolo_disabled = False

        self._known_faces: Dict[str, List[np.ndarray]] = {}
        self._seen_faces: Dict[str, FaceSeen] = {}
        self._last_detected_face_id: Optional[str] = None
        self._last_face_detection_time = 0.0

        self._recent_obstacles: Dict[str, Dict[str, Any]] = {}
        self._latest_detections: List[Dict[str, Any]] = []
        self._suspicious_events: List[Dict[str, Any]] = []
        self._max_suspicious_events = 100
        self._last_frame_rgb: Optional[np.ndarray] = None

        self._obstacle_classes = {
            "person", "bicycle", "motorcycle", "car", "bus", "truck", "chair", "bench", "stairs",
            "potted plant", "dog", "cat", "suitcase", "backpack", "bottle", "table"
        }

        self._fallback_similarity_threshold = 0.88
        self._fallback_track_similarity_threshold = 0.90
        self._face_detector: Optional[cv2.CascadeClassifier] = None
        if not _HAS_FACE_RECOGNITION:
            self._face_detector = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            if self._face_detector.empty():
                raise RuntimeError("OpenCV face detector could not be loaded.")
            logger.warning(
                "face_recognition is unavailable; using OpenCV fallback face matcher."
            )

    def _ensure_yolo_loaded(self) -> None:
        if self._yolo is not None or self._yolo_disabled:
            return
        if self._yolo_load_attempted:
            return

        self._yolo_load_attempted = True
        try:
            from ultralytics import YOLO

            self._yolo = YOLO(self._yolo_model_path)
            self._yolo.to(self.device)
            logger.info("YOLO loaded: %s", self._yolo_model_path)
        except Exception as exc:
            self._yolo_disabled = True
            logger.warning(
                "YOLO unavailable (%s). Object detection disabled until restart.",
                exc,
            )

    async def process_video(
        self,
        incoming_track: aiortc.VideoStreamTrack,
        participant_id: Optional[str],
        shared_forwarder: Optional[VideoForwarder] = None,
    ) -> None:
        if self._video_forwarder is not None:
            await self._video_forwarder.remove_frame_handler(self._process_frame)

        self._video_forwarder = (
            shared_forwarder
            if shared_forwarder
            else VideoForwarder(incoming_track, max_buffer=self.fps, fps=self.fps, name="vision_assist_forwarder")
        )
        self._video_forwarder.add_frame_handler(self._process_frame, fps=float(self.fps), name="vision_assist")

    async def _process_frame(self, frame: av.VideoFrame) -> None:
        if self._shutdown:
            return

        try:
            rgb = frame.to_ndarray(format="rgb24")
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            self._last_frame_rgb = rgb

            loop = asyncio.get_running_loop()
            detections = await loop.run_in_executor(self._executor, self._detect_objects_sync, bgr)
            self._latest_detections = detections
            self._update_obstacles(detections)

            now = time.time()
            if now - self._last_face_detection_time >= self.face_interval:
                await loop.run_in_executor(self._executor, self._detect_faces_sync, rgb)
                self._last_face_detection_time = now

            annotated = self._annotate_frame(bgr, detections)
            out_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            await self._video_track.add_frame(av.VideoFrame.from_ndarray(out_rgb, format="rgb24"))
        except Exception:
            logger.exception("vision frame processing failed")
            await self._video_track.add_frame(frame)

    def _detect_objects_sync(self, bgr: np.ndarray) -> List[Dict[str, Any]]:
        self._ensure_yolo_loaded()
        if self._yolo is None:
            return []

        res = self._yolo(bgr, conf=self.conf_threshold, device=self.device, verbose=False)
        detections: List[Dict[str, Any]] = []
        if not res:
            return detections

        names = res[0].names
        if res[0].boxes is None:
            return detections

        for box in res[0].boxes:
            xyxy = box.xyxy[0].tolist()
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            label = names.get(cls_id, str(cls_id))
            detections.append(
                {
                    "label": label,
                    "confidence": round(conf, 3),
                    "bbox": [int(v) for v in xyxy],
                }
            )
        return detections

    def _detect_faces_sync(self, rgb: np.ndarray) -> None:
        observations = self._extract_face_observations(rgb)
        now = time.time()
        for observation in observations:
            encoding = observation["encoding"]
            matched_name = self._match_known_face_name(encoding)

            matched_face_id = self._find_matching_seen_face(encoding)
            if matched_face_id is None:
                matched_face_id = str(uuid.uuid4())
                self._seen_faces[matched_face_id] = FaceSeen(
                    face_id=matched_face_id,
                    encoding=encoding,
                    first_seen=now,
                    last_seen=now,
                    name=matched_name,
                )
            else:
                seen = self._seen_faces[matched_face_id]
                seen.last_seen = now
                if matched_name:
                    seen.name = matched_name

            self._last_detected_face_id = matched_face_id

    def _extract_face_observations(
        self, rgb: np.ndarray
    ) -> List[Dict[str, Any]]:
        if _HAS_FACE_RECOGNITION and face_recognition is not None:
            locations = face_recognition.face_locations(rgb, model="hog")
            encodings = face_recognition.face_encodings(rgb, locations)
            observations: List[Dict[str, Any]] = []
            for location, encoding in zip(locations, encodings):
                top, right, bottom, left = location
                observations.append(
                    {
                        "encoding": encoding,
                        "bbox": (left, top, right, bottom),
                    }
                )
            return observations

        if self._face_detector is None:
            return []

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        boxes = self._face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )
        observations: List[Dict[str, Any]] = []
        for (x, y, w, h) in boxes:
            crop = gray[y : y + h, x : x + w]
            if crop.size == 0:
                continue
            observations.append(
                {
                    "encoding": self._encode_face_fallback(crop),
                    "bbox": (x, y, x + w, y + h),
                }
            )
        return observations

    def _extract_face_encodings(self, rgb: np.ndarray) -> List[np.ndarray]:
        observations = self._extract_face_observations(rgb)
        return [obs["encoding"] for obs in observations]

    def _encode_face_fallback(self, face_gray: np.ndarray) -> np.ndarray:
        resized = cv2.resize(face_gray, (64, 64), interpolation=cv2.INTER_AREA)
        equalized = cv2.equalizeHist(resized).astype(np.float32).reshape(-1)
        norm = np.linalg.norm(equalized)
        if norm <= 0:
            return equalized
        return equalized / norm

    def _match_known_face_name(self, encoding: np.ndarray) -> Optional[str]:
        if not self._known_faces:
            return None

        flat_encodings: List[np.ndarray] = []
        owners: List[str] = []
        for name, samples in self._known_faces.items():
            for sample in samples:
                flat_encodings.append(sample)
                owners.append(name)
        if not flat_encodings:
            return None

        if _HAS_FACE_RECOGNITION and face_recognition is not None:
            matches = face_recognition.compare_faces(
                flat_encodings,
                encoding,
                tolerance=self.face_match_tolerance,
            )
            distances = face_recognition.face_distance(flat_encodings, encoding)
            best_idx: Optional[int] = None
            best_distance = float("inf")
            for idx, is_match in enumerate(matches):
                if not is_match:
                    continue
                d = float(distances[idx])
                if d < best_distance:
                    best_distance = d
                    best_idx = idx
            if best_idx is not None:
                return owners[best_idx]
            return None

        best_name: Optional[str] = None
        best_score = -1.0
        for name, known_encoding in zip(owners, flat_encodings):
            score = float(np.dot(encoding, known_encoding))
            if score > best_score:
                best_score = score
                best_name = name

        if best_score >= self._fallback_similarity_threshold:
            return best_name
        return None

    def _find_matching_seen_face(self, encoding: np.ndarray) -> Optional[str]:
        if not self._seen_faces:
            return None
        ids = list(self._seen_faces.keys())
        encs = [self._seen_faces[i].encoding for i in ids]

        if _HAS_FACE_RECOGNITION and face_recognition is not None:
            matches = face_recognition.compare_faces(
                encs,
                encoding,
                tolerance=self.face_match_tolerance,
            )
            for idx, ok in enumerate(matches):
                if ok:
                    return ids[idx]
            return None

        best_id: Optional[str] = None
        best_score = -1.0
        for face_id, known_encoding in zip(ids, encs):
            score = float(np.dot(encoding, known_encoding))
            if score > best_score:
                best_score = score
                best_id = face_id
        if best_score >= self._fallback_track_similarity_threshold:
            return best_id
        return None

    def _update_obstacles(self, detections: List[Dict[str, Any]]) -> None:
        now = time.time()
        for det in detections:
            label = det["label"]
            if label in self._obstacle_classes:
                self._recent_obstacles[label] = {
                    "label": label,
                    "confidence": det["confidence"],
                    "bbox": det["bbox"],
                    "seen_at": now,
                }

        self._recent_obstacles = {
            k: v for k, v in self._recent_obstacles.items() if now - float(v["seen_at"]) <= self.obstacle_ttl_seconds
        }

    def _annotate_frame(self, bgr: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        frame = bgr.copy()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = f"{det['label']} {det['confidence']:.2f}"
            color = (0, 0, 255) if det["label"] in self._obstacle_classes else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

        cv2.putText(frame, "Vision Assist", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return frame

    def publish_video_track(self) -> QueuedVideoTrack:
        return self._video_track

    async def stop_processing(self) -> None:
        if self._video_forwarder is not None:
            await self._video_forwarder.remove_frame_handler(self._process_frame)
            self._video_forwarder = None

    async def close(self) -> None:
        self._shutdown = True
        await self.stop_processing()
        self._executor.shutdown(wait=False)

    def register_current_face_as(self, name: str) -> Dict[str, Any]:
        cleaned_name = " ".join((name or "").strip().split())
        if not cleaned_name:
            return {"success": False, "message": "Please provide a valid name."}

        face = None
        if self._last_detected_face_id is not None:
            face = self._seen_faces.get(self._last_detected_face_id)

        # Fallback: detect from current frame on-demand so registration works
        # even if face tracker did not update recently.
        if face is None and self._last_frame_rgb is not None:
            observations = self._extract_face_observations(self._last_frame_rgb)
            selected = self._select_best_observation(observations)
            if selected is not None:
                encoding = selected["encoding"]
                matched_face_id = self._find_matching_seen_face(encoding)
                now = time.time()
                if matched_face_id is None:
                    matched_face_id = str(uuid.uuid4())
                    face = FaceSeen(
                        face_id=matched_face_id,
                        encoding=encoding,
                        first_seen=now,
                        last_seen=now,
                    )
                    self._seen_faces[matched_face_id] = face
                else:
                    face = self._seen_faces[matched_face_id]
                    face.encoding = encoding
                    face.last_seen = now
                self._last_detected_face_id = matched_face_id

        if face is None:
            return {
                "success": False,
                "message": "No clear face is visible right now. Please face the camera and try again.",
            }

        samples = self._known_faces.setdefault(cleaned_name, [])
        samples.append(face.encoding)
        # Keep only recent samples per person to stay lightweight.
        if len(samples) > 5:
            self._known_faces[cleaned_name] = samples[-5:]

        face.name = cleaned_name
        return {
            "success": True,
            "message": f"I will remember this face as {cleaned_name}.",
            "face_id": face.face_id[:8],
            "samples_for_name": len(self._known_faces[cleaned_name]),
        }

    def get_known_faces(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": name,
                "samples": len(samples),
            }
            for name, samples in sorted(self._known_faces.items(), key=lambda x: x[0])
        ]

    def _select_best_observation(
        self, observations: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        if not observations:
            return None
        if self._last_frame_rgb is None:
            return observations[0]

        height, width = self._last_frame_rgb.shape[:2]
        frame_cx = width / 2.0
        frame_cy = height / 2.0

        def score(obs: Dict[str, Any]) -> float:
            x1, y1, x2, y2 = obs["bbox"]
            area = max(0, x2 - x1) * max(0, y2 - y1)
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            # Prefer bigger and closer-to-center faces.
            center_dist = ((cx - frame_cx) ** 2 + (cy - frame_cy) ** 2) ** 0.5
            center_penalty = center_dist / max(1.0, (width + height) / 2.0)
            return float(area) - 2000.0 * center_penalty

        return max(observations, key=score)

    def get_recent_faces(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for face in sorted(self._seen_faces.values(), key=lambda f: f.last_seen, reverse=True):
            rows.append(
                {
                    "face_id": face.face_id[:8],
                    "name": face.name,
                    "first_seen": face.first_seen,
                    "last_seen": face.last_seen,
                }
            )
        return rows

    def get_obstacles(self) -> List[Dict[str, Any]]:
        return sorted(self._recent_obstacles.values(), key=lambda x: x["seen_at"], reverse=True)

    def get_latest_detections(self) -> List[Dict[str, Any]]:
        return list(self._latest_detections)

    def locate_object(self, object_name: str) -> Dict[str, Any]:
        query = object_name.strip().lower()
        if not query:
            return {"success": False, "message": "Object name is empty."}

        matches = []
        for det in self._latest_detections:
            label = str(det.get("label", "")).lower()
            if query in label or label in query:
                enriched = dict(det)
                enriched["direction"] = self._bbox_direction(det["bbox"])
                enriched["distance_hint"] = self._bbox_distance_hint(det["bbox"])
                matches.append(enriched)

        if not matches:
            return {"success": False, "object_name": object_name, "matches": []}

        matches = sorted(
            matches,
            key=lambda d: (
                self._bbox_area_ratio(d["bbox"]),
                float(d.get("confidence", 0.0)),
            ),
            reverse=True,
        )
        return {
            "success": True,
            "object_name": object_name,
            "match_count": len(matches),
            "best_match": matches[0],
            "matches": matches,
        }

    def get_navigation_safety_brief(self) -> Dict[str, Any]:
        if self._last_frame_rgb is None or not self._latest_detections:
            return {"risk_level": "unknown", "message": "No camera detections available yet."}

        obstacle_detections = [
            d for d in self._latest_detections if str(d.get("label", "")) in self._obstacle_classes
        ]
        if not obstacle_detections:
            return {"risk_level": "low", "message": "Path appears clear in current frame."}

        vehicle_like = {"car", "bus", "truck", "motorcycle", "bicycle"}
        scored = []
        for det in obstacle_detections:
            confidence = float(det.get("confidence", 0.0))
            area_ratio = self._bbox_area_ratio(det["bbox"])
            direction = self._bbox_direction(det["bbox"])
            center_bonus = 1.25 if direction == "center" else 1.0
            type_bonus = 1.25 if str(det["label"]) in vehicle_like else 1.0
            score = confidence * (1.0 + area_ratio * 3.0) * center_bonus * type_bonus
            scored.append((score, det))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_score, top_detection = scored[0]

        if top_score >= 1.7:
            risk_level = "high"
        elif top_score >= 1.2:
            risk_level = "medium"
        else:
            risk_level = "low"

        return {
            "risk_level": risk_level,
            "top_obstacle": {
                **top_detection,
                "direction": self._bbox_direction(top_detection["bbox"]),
                "distance_hint": self._bbox_distance_hint(top_detection["bbox"]),
                "risk_score": round(top_score, 3),
            },
            "obstacle_count": len(obstacle_detections),
        }

    def capture_suspicious_activity(self, reason: str) -> Dict[str, Any]:
        snapshot = self.snapshot_jpeg()
        snapshot_b64: Optional[str] = None
        if snapshot is not None:
            snapshot_b64 = base64.b64encode(snapshot).decode("ascii")

        event = {
            "event_id": str(uuid.uuid4()),
            "timestamp": time.time(),
            "reason": reason.strip() or "unspecified",
            "detections": list(self._latest_detections),
            "recent_faces": self.get_recent_faces()[:5],
            "snapshot_base64_jpeg": snapshot_b64,
        }
        self._suspicious_events.append(event)
        if len(self._suspicious_events) > self._max_suspicious_events:
            self._suspicious_events = self._suspicious_events[-self._max_suspicious_events :]

        return {
            "success": True,
            "event_id": event["event_id"],
            "timestamp": event["timestamp"],
            "reason": event["reason"],
            "has_snapshot": snapshot_b64 is not None,
            "detection_count": len(event["detections"]),
        }

    def get_suspicious_activity(self, limit: int = 10) -> Dict[str, Any]:
        safe_limit = max(1, min(int(limit), 50))
        items = self._suspicious_events[-safe_limit:]
        brief = []
        for item in reversed(items):
            brief.append(
                {
                    "event_id": item["event_id"],
                    "timestamp": item["timestamp"],
                    "reason": item["reason"],
                    "detection_count": len(item["detections"]),
                    "has_snapshot": item["snapshot_base64_jpeg"] is not None,
                }
            )
        return {"events": brief, "count": len(brief)}

    def _bbox_area_ratio(self, bbox: List[int]) -> float:
        if self._last_frame_rgb is None:
            return 0.0
        height, width = self._last_frame_rgb.shape[:2]
        if width <= 0 or height <= 0:
            return 0.0
        x1, y1, x2, y2 = bbox
        area = max(0, x2 - x1) * max(0, y2 - y1)
        return float(area) / float(width * height)

    def _bbox_direction(self, bbox: List[int]) -> str:
        if self._last_frame_rgb is None:
            return "unknown"
        height, width = self._last_frame_rgb.shape[:2]
        if width <= 0:
            return "unknown"
        x1, _, x2, _ = bbox
        center_x = (x1 + x2) / 2.0
        if center_x < width / 3:
            return "left"
        if center_x > 2 * width / 3:
            return "right"
        return "center"

    def _bbox_distance_hint(self, bbox: List[int]) -> str:
        area_ratio = self._bbox_area_ratio(bbox)
        if area_ratio >= 0.20:
            return "very_close"
        if area_ratio >= 0.07:
            return "near"
        return "far"

    def snapshot_jpeg(self) -> Optional[bytes]:
        if self._last_frame_rgb is None:
            return None

        bgr = cv2.cvtColor(self._last_frame_rgb, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None
        return encoded.tobytes()
