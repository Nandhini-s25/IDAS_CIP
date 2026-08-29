"""
MODULE 2: Preprocessing
=======================
Prepares raw sensor data for feature extraction.

Vision pipeline:
  1. Resize frames to 224 × 224
  2. Detect faces using OpenCV Haar cascade
  3. Normalise pixel values to [0, 1]

Audio pipeline:
  1. Reduce background noise (noisereduce)
  2. Normalise signal amplitude to [-1, 1]
  3. Apply framing and Hamming windowing

Inputs:
  - Raw BGR frame from Module 1
  - Raw 1-D audio signal from Module 1

Outputs:
  - Preprocessed BGR frame (uint8 224×224) + face bounding boxes
  - Preprocessed audio signal (float32) + list of windowed frames
"""

import numpy as np
import cv2
import noisereduce as nr

from utils.vision_utils import (
    resize_frame,
    normalize_frame,
    detect_faces_haar,
)
from utils.audio_utils import (
    normalize_signal,
    frame_signal,
    apply_hamming_window,
    seconds_to_samples,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TARGET_WIDTH   = 224
TARGET_HEIGHT  = 224

FRAME_DURATION_SEC  = 0.025   # 25 ms frames for audio
HOP_DURATION_SEC    = 0.010   # 10 ms hop


# ---------------------------------------------------------------------------
# Vision preprocessing
# ---------------------------------------------------------------------------

class VisionPreprocessor:
    """Preprocesses a raw BGR frame for landmark extraction.

    Steps:
        1. Resize to TARGET_WIDTH × TARGET_HEIGHT.
        2. Detect faces using a Haar cascade.
        3. Normalise pixel values.
    """

    def __init__(
        self,
        target_width: int = TARGET_WIDTH,
        target_height: int = TARGET_HEIGHT,
    ) -> None:
        self.target_width = target_width
        self.target_height = target_height

    def process(self, frame: np.ndarray):
        """Run the full vision preprocessing pipeline on one frame.

        Args:
            frame: Raw BGR numpy array (any resolution).

        Returns:
            Tuple of:
                - resized_frame (np.ndarray uint8, 224×224×3)
                - normalised_frame (np.ndarray float32, 224×224×3)
                - face_bboxes (list of (x, y, w, h) tuples)
        """
        if frame is None:
            return None, None, []

        # Step 1 — Resize
        resized = resize_frame(frame, self.target_width, self.target_height)

        # Step 2 — Face detection (run on resized frame for speed)
        face_bboxes = detect_faces_haar(resized)

        # Step 3 — Normalise
        normalised = normalize_frame(resized)

        return resized, normalised, face_bboxes


# ---------------------------------------------------------------------------
# Audio preprocessing
# ---------------------------------------------------------------------------

class AudioPreprocessor:
    """Preprocesses a raw audio chunk for feature extraction.

    Steps:
        1. Noise reduction via spectral gating (noisereduce).
        2. Amplitude normalisation to [-1, 1].
        3. Framing and Hamming windowing.
    """

    def __init__(self, sample_rate: int = 22050) -> None:
        self.sample_rate = sample_rate
        self.frame_length = seconds_to_samples(FRAME_DURATION_SEC, sample_rate)
        self.hop_length   = seconds_to_samples(HOP_DURATION_SEC, sample_rate)

    def process(self, signal: np.ndarray):
        """Run the full audio preprocessing pipeline on one chunk.

        Args:
            signal: 1-D float32 numpy array of raw audio samples.

        Returns:
            Tuple of:
                - clean_signal (np.ndarray float32) — denoised & normalised
                - frames       (np.ndarray, shape num_frames×frame_length)
                                windowed frames ready for feature extraction
        """
        if signal is None or len(signal) == 0:
            return None, None

        # Step 1 — Noise reduction
        # noisereduce uses a small portion of the signal as the noise profile
        try:
            denoised = nr.reduce_noise(
                y=signal.astype(np.float32),
                sr=self.sample_rate,
                stationary=True,
                prop_decrease=0.75,
            )
        except Exception:
            # Fall back to raw signal if noise reduction fails
            denoised = signal.astype(np.float32)

        # Step 2 — Amplitude normalisation
        normalised = normalize_signal(denoised)

        # Step 3 — Framing & windowing
        if len(normalised) >= self.frame_length:
            frames = frame_signal(normalised, self.frame_length, self.hop_length)
            windowed_frames = apply_hamming_window(frames)
        else:
            # Signal too short to frame — return it as a single "frame"
            padded = np.zeros(self.frame_length, dtype=np.float32)
            padded[: len(normalised)] = normalised
            windowed_frames = (padded * np.hamming(self.frame_length)).reshape(1, -1)

        return normalised, windowed_frames


# ---------------------------------------------------------------------------
# Combined preprocessor
# ---------------------------------------------------------------------------

class Preprocessor:
    """Orchestrates vision and audio preprocessing in one object.

    Usage:
        prep = Preprocessor(sample_rate=22050)
        resized, normalised, bboxes = prep.process_frame(raw_frame)
        clean_audio, frames = prep.process_audio(raw_audio)
    """

    def __init__(self, sample_rate: int = 22050) -> None:
        self.vision = VisionPreprocessor()
        self.audio  = AudioPreprocessor(sample_rate=sample_rate)

    def process_frame(self, frame: np.ndarray):
        """Preprocess a raw video frame.

        Returns:
            (resized_frame, normalised_frame, face_bboxes)
        """
        return self.vision.process(frame)

    def process_audio(self, signal: np.ndarray):
        """Preprocess a raw audio chunk.

        Returns:
            (clean_signal, windowed_frames)
        """
        return self.audio.process(signal)
