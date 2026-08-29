"""
MODULE 3: Feature Extraction
"""

import numpy as np
import cv2
import librosa
import mediapipe as mp
from dataclasses import dataclass, field
from typing import List, Optional

from utils.vision_utils import compute_ear, compute_mar, euclidean_distance
from utils.audio_utils import compute_rms_energy, compute_zero_crossing_rate


N_MFCC     = 40
N_MELS     = 128
HOP_LENGTH = 512
N_FFT      = 2048

LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33,  160, 158, 133, 153, 144]
MOUTH_IDX     = [78, 13, 14, 308]


@dataclass
class VisionFeatures:
    ear: float = 0.0
    mar: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    landmarks_detected: bool = False
    landmarks: List = field(default_factory=list)


@dataclass
class AudioFeatures:
    mfccs: np.ndarray = field(default_factory=lambda: np.zeros(N_MFCC))
    mfcc_delta: np.ndarray = field(default_factory=lambda: np.zeros(N_MFCC))
    mel_spectrogram: Optional[np.ndarray] = None
    rms_energy: float = 0.0
    zero_crossing_rate: float = 0.0
    spectral_centroid: float = 0.0


class VisionFeatureExtractor:

    def __init__(self, frame_width=224, frame_height=224):
        self.frame_width  = frame_width
        self.frame_height = frame_height
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def _head_pose(self, px):
        try:
            nose  = np.array(px[4],   dtype=float)
            r_eye = np.array(px[33],  dtype=float)
            l_eye = np.array(px[263], dtype=float)
            chin  = np.array(px[152], dtype=float)

            d    = l_eye - r_eye
            roll = float(np.degrees(np.arctan2(d[1], d[0])))

            eye_cx   = (r_eye[0] + l_eye[0]) / 2.0
            eye_span = abs(l_eye[0] - r_eye[0])
            yaw = float(((nose[0] - eye_cx) / eye_span) * 90.0) if eye_span > 0 else 0.0

            eye_cy = (r_eye[1] + l_eye[1]) / 2.0
            face_h = abs(chin[1] - eye_cy)
            pitch  = float(((nose[1] - eye_cy) / face_h - 0.40) * 90.0) if face_h > 0 else 0.0

            return yaw, pitch, roll
        except Exception:
            return 0.0, 0.0, 0.0

    def extract(self, frame):
        features = VisionFeatures()
        if frame is None:
            return features

        h, w   = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._face_mesh.process(rgb)

        if not result.multi_face_landmarks:
            return features

        face_lms = result.multi_face_landmarks[0].landmark
        features.landmarks          = face_lms
        features.landmarks_detected = True

        px = [(int(lm.x * w), int(lm.y * h)) for lm in face_lms]

        features.ear = (
            compute_ear([px[i] for i in LEFT_EYE_IDX]) +
            compute_ear([px[i] for i in RIGHT_EYE_IDX])
        ) / 2.0

        features.mar = compute_mar([px[i] for i in MOUTH_IDX])

        features.yaw, features.pitch, features.roll = self._head_pose(px)

        return features

    def close(self):
        self._face_mesh.close()


class AudioFeatureExtractor:

    def __init__(self, sample_rate=22050):
        self.sample_rate = sample_rate

    def extract(self, signal):
        features = AudioFeatures()
        if signal is None or len(signal) < N_FFT:
            return features

        mfcc_mat            = librosa.feature.mfcc(
            y=signal, sr=self.sample_rate,
            n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH,
        )
        features.mfccs      = np.mean(mfcc_mat, axis=1)
        features.mfcc_delta = np.mean(librosa.feature.delta(mfcc_mat), axis=1)

        mel_spec = librosa.feature.melspectrogram(
            y=signal, sr=self.sample_rate,
            n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH,
        )
        features.mel_spectrogram    = librosa.power_to_db(mel_spec, ref=np.max)
        features.rms_energy         = compute_rms_energy(signal)
        features.zero_crossing_rate = compute_zero_crossing_rate(signal)
        features.spectral_centroid  = float(np.mean(
            librosa.feature.spectral_centroid(
                y=signal, sr=self.sample_rate,
                n_fft=N_FFT, hop_length=HOP_LENGTH,
            )
        ))
        return features


class FeatureExtractor:

    def __init__(self, sample_rate=22050, frame_width=224, frame_height=224):
        self.vision = VisionFeatureExtractor(frame_width, frame_height)
        self.audio  = AudioFeatureExtractor(sample_rate)

    def extract_vision(self, frame):
        return self.vision.extract(frame)

    def extract_audio(self, signal):
        return self.audio.extract(signal)

    def close(self):
        self.vision.close()