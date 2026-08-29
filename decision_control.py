"""
MODULE 5: Decision and Adaptive Control
=========================================
Implements the high-level decision logic and adaptive vehicle response.

Decision logic:
  - DROWSY driver                → trigger alert + reduce music volume sharply
  - ALERT + CONVERSATION context → slightly reduce volume
  - ALERT + NORMAL_MUSIC context → maintain normal volume
  - ALERT + SILENT context       → maintain normal volume

Outputs:
  - Alert activation (bool + message)
  - Volume adjustment command (0–100 integer)
  - Event logging to console and an on-disk log file

Inputs:
  - driver_state  (str) — "ALERT" or "DROWSY"
  - audio_context (str) — "SILENT", "CONVERSATION", or "NORMAL_MUSIC"
"""

import os
import time
import logging
from dataclasses import dataclass
from typing import Optional

from modules.detection_classification import (
    STATE_ALERT,
    STATE_DROWSY,
    CTX_SILENT,
    CTX_CONVERSATION,
    CTX_MUSIC,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

LOG_FILE_PATH     = "idas_events.log"

# Volume levels (0–100)
VOLUME_NORMAL      = 70
VOLUME_CONVERSATION = 50   # Slightly lower for conversation
VOLUME_DROWSY       = 20   # Low to let the alert be heard

# Alert messages
ALERT_DROWSY_MSG = "⚠  DROWSINESS DETECTED — Please pull over and rest!"
ALERT_YAWN_MSG   = "⚠  YAWN DETECTED — You may be fatigued."

# Minimum seconds between repeated alerts to avoid annoyance
ALERT_COOLDOWN_SECONDS = 10.0


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class ControlCommand:
    """Encapsulates all outputs produced by one decision cycle."""
    alert_active:   bool  = False
    alert_message:  str   = ""
    volume_level:   int   = VOLUME_NORMAL
    driver_state:   str   = STATE_ALERT
    audio_context:  str   = CTX_SILENT
    timestamp:      float = 0.0


# ---------------------------------------------------------------------------
# Logger setup
# ---------------------------------------------------------------------------

def _setup_logger(log_path: str) -> logging.Logger:
    """Configure a logger that writes to both console and a file.

    Args:
        log_path: Path to the log file.

    Returns:
        Configured Logger instance.
    """
    logger = logging.getLogger("IDAS")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        fmt="%(asctime)s  [%(levelname)s]  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


# ---------------------------------------------------------------------------
# Decision and control engine
# ---------------------------------------------------------------------------

class DecisionController:
    """Translates driver state and audio context into control commands.

    Responsibilities:
      1. Evaluate the incoming state combination.
      2. Determine whether an alert must be triggered.
      3. Compute the appropriate volume level.
      4. Log every event with a timestamp.
    """

    def __init__(self, log_path: str = LOG_FILE_PATH) -> None:
        self._logger           = _setup_logger(log_path)
        self._last_alert_time: float = 0.0
        self._prev_driver_state: str  = STATE_ALERT
        self._prev_audio_context: str = CTX_SILENT

        self._logger.info("IDAS Decision Controller initialised.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def decide(self, driver_state: str, audio_context: str) -> ControlCommand:
        """Compute the control command for the current system state.

        Args:
            driver_state:  Current driver state from Module 4 Branch A.
            audio_context: Current audio context from Module 4 Branch B.

        Returns:
            ControlCommand with all output fields populated.
        """
        now = time.time()
        cmd = ControlCommand(
            driver_state  = driver_state,
            audio_context = audio_context,
            timestamp     = now,
        )

        # --- Core decision logic ---
        if driver_state == STATE_DROWSY:
            cmd.alert_active  = self._should_alert(now)
            cmd.alert_message = ALERT_DROWSY_MSG
            cmd.volume_level  = VOLUME_DROWSY

        elif audio_context == CTX_CONVERSATION:
            # Driver is alert but conversation detected — reduce volume slightly
            cmd.alert_active  = False
            cmd.alert_message = ""
            cmd.volume_level  = VOLUME_CONVERSATION

        else:
            # Alert driver, music or silence — maintain normal volume
            cmd.alert_active  = False
            cmd.alert_message = ""
            cmd.volume_level  = VOLUME_NORMAL

        # --- Log state changes and active alerts ---
        self._log_command(cmd)

        # Update previous state tracking
        self._prev_driver_state  = driver_state
        self._prev_audio_context = audio_context

        return cmd

    def reset(self) -> None:
        """Reset cooldown timers and state history."""
        self._last_alert_time    = 0.0
        self._prev_driver_state  = STATE_ALERT
        self._prev_audio_context = CTX_SILENT
        self._logger.info("Decision Controller reset.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _should_alert(self, now: float) -> bool:
        """Determine whether a new alert should fire (respects cooldown).

        Args:
            now: Current UNIX timestamp.

        Returns:
            True if the alert should fire, False if still in cooldown.
        """
        if now - self._last_alert_time >= ALERT_COOLDOWN_SECONDS:
            self._last_alert_time = now
            return True
        return False

    def _log_command(self, cmd: ControlCommand) -> None:
        """Write the current command to the log.

        Args:
            cmd: The ControlCommand produced this cycle.
        """
        state_changed = (
            cmd.driver_state  != self._prev_driver_state or
            cmd.audio_context != self._prev_audio_context
        )

        if cmd.alert_active:
            self._logger.warning(
                "ALERT | driver=%s | audio=%s | volume=%d | msg=%s",
                cmd.driver_state,
                cmd.audio_context,
                cmd.volume_level,
                cmd.alert_message,
            )
        elif state_changed:
            self._logger.info(
                "STATE_CHANGE | driver=%s | audio=%s | volume=%d",
                cmd.driver_state,
                cmd.audio_context,
                cmd.volume_level,
            )
        else:
            self._logger.debug(
                "NORMAL | driver=%s | audio=%s | volume=%d",
                cmd.driver_state,
                cmd.audio_context,
                cmd.volume_level,
            )


# ---------------------------------------------------------------------------
# Alert dispatcher (console + visual)
# ---------------------------------------------------------------------------

class AlertDispatcher:
    """Renders alerts to the console and optionally to an OpenCV window.

    Visual alert: overlays a red warning banner on the video frame when
    the driver is drowsy.
    """

    @staticmethod
    def display_alert(
        frame,           # np.ndarray BGR frame
        command: ControlCommand,
    ):
        """Overlay alert information on a video frame.

        Args:
            frame:   BGR numpy array to annotate in place.
            command: The current ControlCommand.

        Returns:
            Annotated frame.
        """
        import cv2
        import numpy as np

        if frame is None:
            return frame

        h, w = frame.shape[:2]

        # Status bar at the top
        bar_colour = (0, 0, 200) if command.alert_active else (0, 180, 0)
        cv2.rectangle(frame, (0, 0), (w, 40), bar_colour, -1)

        status_text = (
            f"Driver: {command.driver_state}  |  "
            f"Audio: {command.audio_context}  |  "
            f"Volume: {command.volume_level}%"
        )
        cv2.putText(
            frame, status_text, (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
        )

        # Full-frame red tint + warning text when drowsy
        if command.alert_active:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

            cv2.putText(
                frame,
                "DROWSY! PULL OVER",
                (w // 2 - 160, h // 2),
                cv2.FONT_HERSHEY_DUPLEX,
                1.2,
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )

        return frame
