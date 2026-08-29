"""
MODULE 1: Input Acquisition
===========================
Responsible for capturing raw sensor data from:
  - A driver-facing webcam (video frames via OpenCV)
  - An in-cabin microphone (audio samples via sounddevice)

Outputs:
  - Raw BGR video frames  (numpy ndarray, shape H×W×3)
  - Raw audio signal      (numpy ndarray, 1-D float32)
"""

import threading
import queue
import numpy as np
import cv2
import sounddevice as sd


# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

DEFAULT_CAMERA_INDEX = 0        # Webcam device index
DEFAULT_SAMPLE_RATE  = 22050    # Audio sample rate in Hz (matches Librosa default)
DEFAULT_AUDIO_CHUNK  = 2048     # Samples per audio callback invocation
DEFAULT_AUDIO_CHANNELS = 1      # Mono capture
FRAME_WIDTH  = 640
FRAME_HEIGHT = 480


# ---------------------------------------------------------------------------
# Video capture
# ---------------------------------------------------------------------------

class VideoCapture:
    """Continuously captures frames from a webcam in a background thread.

    Frames are placed on an internal queue so the consumer can retrieve the
    latest frame without blocking the capture loop.
    """

    def __init__(
        self,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
    ) -> None:
        """Initialise the video capture device.

        Args:
            camera_index: Index of the webcam device (0 = default).
            width:        Capture resolution width in pixels.
            height:       Capture resolution height in pixels.
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self._cap: cv2.VideoCapture = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=2)
        self._running = False
        self._thread: threading.Thread = None

    def start(self) -> None:
        """Open the camera and start the background capture thread."""
        self._cap = cv2.VideoCapture(self.camera_index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        if not self._cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera at index {self.camera_index}."
            )

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        print(f"[VideoCapture] Started (device={self.camera_index}, "
              f"{self.width}×{self.height})")

    def _capture_loop(self) -> None:
        """Internal loop — runs in the background thread."""
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                print("[VideoCapture] Warning: failed to read frame.")
                continue
            # Keep only the freshest frame — discard stale entries
            if self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self._frame_queue.put(frame)

    def read_frame(self, timeout: float = 0.1) -> np.ndarray:
        """Retrieve the latest captured frame.

        Args:
            timeout: Maximum seconds to wait for a frame.

        Returns:
            BGR numpy array of shape (H, W, 3), or None on timeout.
        """
        try:
            return self._frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        """Stop the capture thread and release the camera device."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
        print("[VideoCapture] Stopped.")

    def is_running(self) -> bool:
        """Return True while the capture thread is active."""
        return self._running


# ---------------------------------------------------------------------------
# Audio capture
# ---------------------------------------------------------------------------

class AudioCapture:
    """Continuously captures audio chunks from the default microphone.

    Samples are stored in an internal queue for downstream processing.
    """

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        chunk_size: int = DEFAULT_AUDIO_CHUNK,
        channels: int = DEFAULT_AUDIO_CHANNELS,
    ) -> None:
        """Initialise the audio capture.

        Args:
            sample_rate: Sampling rate in Hz.
            chunk_size:  Number of samples per captured chunk.
            channels:    Number of audio channels (1 = mono).
        """
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.channels = channels
        self._audio_queue: queue.Queue = queue.Queue(maxsize=10)
        self._stream: sd.InputStream = None
        self._running = False

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info,
        status,
    ) -> None:
        """Called by sounddevice for each captured audio chunk.

        Args:
            indata:    Captured samples as a numpy array (frames × channels).
            frames:    Number of frames in this chunk.
            time_info: Timing metadata (unused).
            status:    Stream status flags.
        """
        if status:
            print(f"[AudioCapture] Stream status: {status}")
        # Flatten to mono 1-D float32 array
        mono = indata[:, 0].astype(np.float32)
        if self._audio_queue.full():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
        self._audio_queue.put(mono.copy())

    def start(self) -> None:
        """Open the audio input stream and begin capturing."""
        self._running = True
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            blocksize=self.chunk_size,
            dtype=np.float32,
            callback=self._audio_callback,
        )
        self._stream.start()
        print(f"[AudioCapture] Started (sr={self.sample_rate} Hz, "
              f"chunk={self.chunk_size})")

    def read_chunk(self, timeout: float = 0.5) -> np.ndarray:
        """Retrieve the latest audio chunk.

        Args:
            timeout: Maximum seconds to wait for a chunk.

        Returns:
            1-D float32 numpy array of length chunk_size, or None on timeout.
        """
        try:
            return self._audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        """Stop and close the audio input stream."""
        self._running = False
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
        print("[AudioCapture] Stopped.")

    def is_running(self) -> bool:
        """Return True while the audio stream is active."""
        return self._running


# ---------------------------------------------------------------------------
# Combined input manager
# ---------------------------------------------------------------------------

class InputAcquisition:
    """Facade that manages both video and audio capture together.

    Usage:
        acq = InputAcquisition()
        acq.start()
        frame = acq.get_frame()
        audio = acq.get_audio_chunk()
        acq.stop()
    """

    def __init__(
        self,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        chunk_size: int = DEFAULT_AUDIO_CHUNK,
    ) -> None:
        self.video = VideoCapture(camera_index=camera_index)
        self.audio = AudioCapture(
            sample_rate=sample_rate,
            chunk_size=chunk_size,
        )

    def start(self) -> None:
        """Start both video and audio capture."""
        self.video.start()
        self.audio.start()

    def get_frame(self) -> np.ndarray:
        """Return the latest raw BGR video frame."""
        return self.video.read_frame()

    def get_audio_chunk(self) -> np.ndarray:
        """Return the latest raw audio chunk as a 1-D float32 array."""
        return self.audio.read_chunk()

    def stop(self) -> None:
        """Stop and release all capture resources."""
        self.video.stop()
        self.audio.stop()
