"""
MODULE 4: Detection and Classification
"""

import time
from collections import deque
import numpy as np
from typing import Optional, List

from modules.feature_extraction import VisionFeatures, AudioFeatures, N_MFCC


STATE_ALERT  = "ALERT"
STATE_DROWSY = "DROWSY"

CTX_SILENT       = "SILENT"
CTX_CONVERSATION = "CONVERSATION"
CTX_MUSIC        = "NORMAL_MUSIC"
AUDIO_LABELS     = [CTX_SILENT, CTX_CONVERSATION, CTX_MUSIC]

SMOOTH_FRAMES = 10

EAR_THRESHOLD      = 0.21
MAR_THRESHOLD      = 0.38
EYE_CLOSED_SECONDS = 3.0
YAWN_OPEN_SECONDS  = 2.0

FATIGUE_WINDOW_SECONDS = 120.0
FATIGUE_CLOSED_RATIO   = 0.65

DROWSY_HOLD_SECONDS  = 2.0
NO_FACE_HOLD_SECONDS = 3.0

SILENCE_RMS_THRESHOLD = 0.05
VOICE_ZCR_LOW         = 0.02
VOICE_ZCR_HIGH        = 0.15
VOICE_CENTROID_MIN    = 200.0
VOICE_CENTROID_MAX    = 4000.0


class DrowsinessDetector:

    def __init__(self):
        self._ear_buf = deque([0.30] * SMOOTH_FRAMES, maxlen=SMOOTH_FRAMES)
        self._mar_buf = deque([0.05] * SMOOTH_FRAMES, maxlen=SMOOTH_FRAMES)

        self._eyes_closed_since: Optional[float] = None
        self._mouth_open_since:  Optional[float] = None
        self._fatigue_history:   List             = []

        self._last_drowsy_time: float = 0.0
        self._last_face_seen:   float = 0.0
        self._last_state:       str   = STATE_ALERT

    def update(self, features: VisionFeatures) -> str:
        now = time.time()

        if not features.landmarks_detected:
            if (now - self._last_face_seen) < NO_FACE_HOLD_SECONDS:
                return self._last_state
            self._reset_timers()
            self._last_state = STATE_ALERT
            return STATE_ALERT

        self._last_face_seen = now

        self._ear_buf.append(features.ear)
        self._mar_buf.append(features.mar)
        smoothed_ear = float(np.mean(self._ear_buf))
        smoothed_mar = float(np.mean(self._mar_buf))

        eye_closed = smoothed_ear < EAR_THRESHOLD
        yawning    = smoothed_mar > MAR_THRESHOLD

        if eye_closed:
            if self._eyes_closed_since is None:
                self._eyes_closed_since = now
        else:
            self._eyes_closed_since = None

        if yawning:
            if self._mouth_open_since is None:
                self._mouth_open_since = now
        else:
            self._mouth_open_since = None

        self._fatigue_history.append((now, eye_closed))
        cutoff = now - FATIGUE_WINDOW_SECONDS
        self._fatigue_history = [(t, c) for (t, c) in self._fatigue_history if t >= cutoff]
        fatigue_ratio = (
            sum(c for (_, c) in self._fatigue_history) / len(self._fatigue_history)
            if self._fatigue_history else 0.0
        )

        prolonged_closure = (self._eyes_closed_since is not None
                             and (now - self._eyes_closed_since) >= EYE_CLOSED_SECONDS)
        prolonged_yawn    = (self._mouth_open_since is not None
                             and (now - self._mouth_open_since) >= YAWN_OPEN_SECONDS)
        high_fatigue      = fatigue_ratio >= FATIGUE_CLOSED_RATIO

        if prolonged_closure or prolonged_yawn or high_fatigue:
            self._last_drowsy_time = now
            self._reset_timers()
            self._last_state = STATE_DROWSY
            return STATE_DROWSY

        if (now - self._last_drowsy_time) < DROWSY_HOLD_SECONDS:
            self._last_state = STATE_DROWSY
            return STATE_DROWSY

        self._last_state = STATE_ALERT
        return STATE_ALERT

    def eye_closed_duration(self) -> float:
        if self._eyes_closed_since is None:
            return 0.0
        return time.time() - self._eyes_closed_since

    def yawn_duration(self) -> float:
        if self._mouth_open_since is None:
            return 0.0
        return time.time() - self._mouth_open_since

    def get_smoothed_ear(self) -> float:
        return float(np.mean(self._ear_buf))

    def get_smoothed_mar(self) -> float:
        return float(np.mean(self._mar_buf))

    def reset(self):
        self._ear_buf = deque([0.30] * SMOOTH_FRAMES, maxlen=SMOOTH_FRAMES)
        self._mar_buf = deque([0.05] * SMOOTH_FRAMES, maxlen=SMOOTH_FRAMES)
        self._reset_timers()
        self._fatigue_history  = []
        self._last_drowsy_time = 0.0
        self._last_face_seen   = 0.0
        self._last_state       = STATE_ALERT

    def _reset_timers(self):
        self._eyes_closed_since = None
        self._mouth_open_since  = None


class AudioContextClassifier:

    def classify(self, features: AudioFeatures) -> str:
        rms      = features.rms_energy
        zcr      = features.zero_crossing_rate
        centroid = features.spectral_centroid

        if rms < SILENCE_RMS_THRESHOLD:
            return CTX_SILENT

        voice_zcr      = VOICE_ZCR_LOW <= zcr <= VOICE_ZCR_HIGH
        voice_centroid = VOICE_CENTROID_MIN <= centroid <= VOICE_CENTROID_MAX
        if voice_zcr and voice_centroid:
            return CTX_CONVERSATION

        return CTX_MUSIC

    def save_model(self, path):
        pass


class DetectionClassification:

    def __init__(self, audio_model_path=None):
        self.drowsiness = DrowsinessDetector()
        self.audio_clf  = AudioContextClassifier()

    def get_driver_state(self, features: VisionFeatures) -> str:
        return self.drowsiness.update(features)

    def get_audio_context(self, features: AudioFeatures) -> str:
        return self.audio_clf.classify(features)

    def reset_drowsiness(self):
        self.drowsiness.reset()