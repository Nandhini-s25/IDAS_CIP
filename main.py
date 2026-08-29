"""
main.py - Intelligent Driver Assistance System (IDAS)
Press 'q' to quit.
"""

import time
import signal
import numpy as np
import cv2
import winsound

from modules.input_acquisition import InputAcquisition
from modules.preprocessing import Preprocessor
from modules.feature_extraction import FeatureExtractor
from modules.detection_classification import (
    DetectionClassification,
    STATE_ALERT,
    STATE_DROWSY,
)
from modules.decision_control import DecisionController, ControlCommand
from utils.volume_control import SystemVolumeController

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CAMERA_INDEX     = 0
SAMPLE_RATE      = 22050
AUDIO_CHUNK      = 4096
AUDIO_MODEL_PATH = None
DISPLAY_WIDTH    = 900
DISPLAY_HEIGHT   = 600
WINDOW_TITLE     = "IDAS - Intelligent Driver Assistance System"
FPS_LIMIT        = 30

EAR_DISPLAY_THRESHOLD = 0.21
MAR_DISPLAY_THRESHOLD = 0.38
EYE_CLOSED_SECONDS    = 3.0
YAWN_SECONDS          = 2.0

# Volume control
VOLUME_NORMAL_PCT       = 100   # % to restore to when no speech
VOLUME_CONVERSATION_PCT = 30    # % to lower to when speech detected
VOLUME_HOLD_SECONDS     = 3.0   # keep lowered for N seconds after speech stops

# Colours (BGR)
GREEN  = (0,   220,  0  )
RED    = (0,   0,    220)
YELLOW = (0,   220,  220)
WHITE  = (255, 255,  255)
BLACK  = (0,   0,    0  )
CYAN   = (220, 220,  0  )
ORANGE = (0,   140,  255)

# ---------------------------------------------------------------------------
# Signal handling
# ---------------------------------------------------------------------------
_running = True

def _signal_handler(signum, frame):
    global _running
    print("\n[IDAS] Shutdown signal received. Stopping...")
    _running = False

signal.signal(signal.SIGINT,  _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)

# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def draw_top_bar(frame, driver_state, yawn_sec):
    h, w = frame.shape[:2]
    overlay = frame.copy()

    if driver_state == STATE_DROWSY:
        bar_col = (0, 0, 180)
    elif yawn_sec > 0:
        bar_col = (0, 80, 180)
    else:
        bar_col = (0, 130, 0)

    cv2.rectangle(overlay, (0, 0), (w, 48), bar_col, -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    if driver_state == STATE_DROWSY:
        cv2.putText(frame, "  DROWSINESS DETECTED - PLEASE PULL OVER AND REST!",
                    (20, 33), cv2.FONT_HERSHEY_DUPLEX, 0.70, WHITE, 2, cv2.LINE_AA)
        winsound.Beep(1000, 500)
    elif yawn_sec > 0:
        cv2.putText(frame, f"  YAWNING DETECTED - Stay Alert!  ({yawn_sec:.1f}s)",
                    (20, 33), cv2.FONT_HERSHEY_DUPLEX, 0.70, (0, 200, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "IDAS - Intelligent Driver Assistance System",
                    (20, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.70, WHITE, 1, cv2.LINE_AA)


def draw_drowsy_overlay(frame):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), -1)
    cv2.addWeighted(overlay, 0.20, frame, 0.80, 0, frame)


def draw_yawn_overlay(frame):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 100, 255), -1)
    cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)


def draw_landmarks_on_frame(frame, landmarks, colour=(0, 200, 150)):
    h, w = frame.shape[:2]
    for lm in landmarks:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 1, colour, -1)


def draw_eye_contour(frame, landmarks, indices, colour=(0, 255, 255)):
    h, w = frame.shape[:2]
    pts = np.array(
        [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices],
        dtype=np.int32,
    )
    cv2.polylines(frame, [pts], isClosed=True, color=colour, thickness=1)


def draw_mouth_contour(frame, landmarks, indices, colour=(0, 200, 255)):
    h, w = frame.shape[:2]
    pts = np.array(
        [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices],
        dtype=np.int32,
    )
    cv2.polylines(frame, [pts], isClosed=False, color=colour, thickness=1)


def draw_status_panel(frame, command, vision_feats, audio_context, fps,
                      eye_closed_sec=0.0, yawn_sec=0.0,
                      real_volume_pct=-1, volume_lowered=False):
    h, w = frame.shape[:2]
    panel_h = 130
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - panel_h), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    # Row 1 — Driver state + Audio
    state_colour = RED if command.driver_state == STATE_DROWSY else (
        ORANGE if yawn_sec > 0 else GREEN)
    state_label  = command.driver_state if command.driver_state == STATE_DROWSY else (
        "YAWNING" if yawn_sec > 0 else "NORMAL")
    cv2.putText(frame, f"Driver State: {state_label}",
                (20, h - panel_h + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, state_colour, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Audio: {audio_context}",
                (w // 2, h - panel_h + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.70, CYAN, 2, cv2.LINE_AA)

    # Row 2 — EAR / MAR / Head pose
    if vision_feats.landmarks_detected:
        ear_col = RED if vision_feats.ear < EAR_DISPLAY_THRESHOLD else GREEN
        mar_col = ORANGE if vision_feats.mar > MAR_DISPLAY_THRESHOLD else WHITE
        cv2.putText(frame, f"EAR: {vision_feats.ear:.3f}",
                    (20, h - panel_h + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ear_col, 2, cv2.LINE_AA)
        cv2.putText(frame, f"MAR: {vision_feats.mar:.3f}",
                    (200, h - panel_h + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.65, mar_col, 2, cv2.LINE_AA)
        cv2.putText(frame,
                    f"Yaw:{vision_feats.yaw:+.1f}  Pitch:{vision_feats.pitch:+.1f}  Roll:{vision_feats.roll:+.1f}",
                    (20, h - panel_h + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, YELLOW, 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "No face detected - please face the camera",
                    (20, h - panel_h + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 100, 255), 2, cv2.LINE_AA)

    # Row 3 — Eye-closed progress bar
    bar_x, bar_y, bar_w, bar_h2 = 20, h - panel_h + 92, 280, 14
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h2), (60, 60, 60), -1)
    fill   = min(eye_closed_sec / EYE_CLOSED_SECONDS, 1.0)
    fill_w = int(bar_w * fill)
    if fill_w > 0:
        bar_colour = RED if fill >= 1.0 else (0, int(220 * (1 - fill)), int(220 * fill))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h2), bar_colour, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h2), (120, 120, 120), 1)
    cv2.putText(frame, f"Eyes closed: {eye_closed_sec:.1f}s / {EYE_CLOSED_SECONDS:.1f}s",
                (bar_x + bar_w + 8, bar_y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)

    # Yawn progress bar
    if yawn_sec > 0:
        ybar_x, ybar_y = bar_x + bar_w + 130, bar_y
        ybar_w = 180
        cv2.rectangle(frame, (ybar_x, ybar_y), (ybar_x + ybar_w, ybar_y + bar_h2), (60, 60, 60), -1)
        yfill   = min(yawn_sec / YAWN_SECONDS, 1.0)
        yfill_w = int(ybar_w * yfill)
        if yfill_w > 0:
            cv2.rectangle(frame, (ybar_x, ybar_y),
                          (ybar_x + yfill_w, ybar_y + bar_h2), ORANGE, -1)
        cv2.rectangle(frame, (ybar_x, ybar_y), (ybar_x + ybar_w, ybar_y + bar_h2), (120, 120, 120), 1)
        cv2.putText(frame, f"Yawn: {yawn_sec:.1f}s",
                    (ybar_x, ybar_y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.40, ORANGE, 1, cv2.LINE_AA)

    # Volume display
    vol_display = real_volume_pct if real_volume_pct >= 0 else command.volume_level
    vol_col     = ORANGE if volume_lowered else GREEN
    vol_label   = f"Vol: {vol_display}%  [LOWERED]" if volume_lowered else f"Vol: {vol_display}%"
    cv2.putText(frame, vol_label,
                (w // 2, h - panel_h + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, vol_col, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}",
                (w - 110, h - panel_h + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run():
    global _running

    print("[IDAS] Initialising...")
    acq = InputAcquisition(camera_index=CAMERA_INDEX,
                           sample_rate=SAMPLE_RATE,
                           chunk_size=AUDIO_CHUNK)
    acq.start()

    prep       = Preprocessor(sample_rate=SAMPLE_RATE)
    extractor  = FeatureExtractor(sample_rate=SAMPLE_RATE)
    detector   = DetectionClassification(audio_model_path=AUDIO_MODEL_PATH)
    controller = DecisionController(log_path="idas_events.log")
    vol_ctrl   = SystemVolumeController(
        normal_pct       = VOLUME_NORMAL_PCT,
        conversation_pct = VOLUME_CONVERSATION_PCT,
        hold_seconds     = VOLUME_HOLD_SECONDS,
    )

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, DISPLAY_WIDTH, DISPLAY_HEIGHT)
    print("[IDAS] System ready. Press 'q' to quit.\n")

    frame_interval  = 1.0 / FPS_LIMIT
    last_audio_time = 0.0
    audio_context   = "SILENT"
    fps             = 0.0
    fps_timer       = time.perf_counter()
    fps_counter     = 0

    LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE_IDX = [33,  160, 158, 133, 153, 144]
    MOUTH_IDX     = [78, 13, 14, 308]

    try:
        while _running:
            loop_start = time.perf_counter()

            raw_frame = acq.get_frame()
            if raw_frame is None:
                time.sleep(0.005)
                continue

            resized_frame, _, _ = prep.process_frame(raw_frame)
            if resized_frame is None:
                continue

            vision_feats = extractor.extract_vision(resized_frame)
            driver_state = detector.get_driver_state(vision_feats)
            yawn_sec     = detector.drowsiness.yawn_duration()
            eye_sec      = detector.drowsiness.eye_closed_duration()

            now = time.time()
            if now - last_audio_time >= 0.5:
                raw_audio = acq.get_audio_chunk()
                if raw_audio is not None:
                    clean_audio, _ = prep.process_audio(raw_audio)
                    if clean_audio is not None:
                        audio_feats   = extractor.extract_audio(clean_audio)
                        audio_context = detector.get_audio_context(audio_feats)
                last_audio_time = now

            # Adjust system volume based on conversation detection
            vol_ctrl.update(audio_context)

            command       = controller.decide(driver_state, audio_context)
            display_frame = cv2.resize(raw_frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

            # Face landmarks
            if vision_feats.landmarks_detected:
                lms = vision_feats.landmarks
                draw_landmarks_on_frame(display_frame, lms)
                draw_eye_contour(display_frame, lms, LEFT_EYE_IDX)
                draw_eye_contour(display_frame, lms, RIGHT_EYE_IDX)
                draw_mouth_contour(display_frame, lms, MOUTH_IDX)

                dh, dw = display_frame.shape[:2]
                bar_max = 80

                ear_bar = int(min(vision_feats.ear / 0.4, 1.0) * bar_max)
                ear_col = RED if vision_feats.ear < EAR_DISPLAY_THRESHOLD else GREEN
                cv2.rectangle(display_frame, (dw - 30, 60), (dw - 20, 60 + bar_max), (50, 50, 50), -1)
                cv2.rectangle(display_frame,
                              (dw - 30, 60 + (bar_max - ear_bar)),
                              (dw - 20, 60 + bar_max), ear_col, -1)
                cv2.putText(display_frame, "EAR", (dw - 38, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1)

                mar_bar = int(min(vision_feats.mar / 0.6, 1.0) * bar_max)
                mar_col = ORANGE if vision_feats.mar > MAR_DISPLAY_THRESHOLD else GREEN
                cv2.rectangle(display_frame, (dw - 55, 60), (dw - 45, 60 + bar_max), (50, 50, 50), -1)
                cv2.rectangle(display_frame,
                              (dw - 55, 60 + (bar_max - mar_bar)),
                              (dw - 45, 60 + bar_max), mar_col, -1)
                cv2.putText(display_frame, "MAR", (dw - 63, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1)

            # Coloured overlays
            if driver_state == STATE_DROWSY:
                draw_drowsy_overlay(display_frame)
            elif yawn_sec > 0:
                draw_yawn_overlay(display_frame)

            # Top bar
            draw_top_bar(display_frame, driver_state, yawn_sec)

            # Bottom status panel
            draw_status_panel(
                display_frame, command, vision_feats, audio_context, fps,
                eye_closed_sec=eye_sec,
                yawn_sec=yawn_sec,
                real_volume_pct=vol_ctrl.current_pct,
                volume_lowered=vol_ctrl.is_lowered,
            )

            cv2.imshow(WINDOW_TITLE, display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                _running = False

            fps_counter += 1
            elapsed_fps = time.perf_counter() - fps_timer
            if elapsed_fps >= 1.0:
                fps         = fps_counter / elapsed_fps
                fps_counter = 0
                fps_timer   = time.perf_counter()

            elapsed = time.perf_counter() - loop_start
            if frame_interval - elapsed > 0:
                time.sleep(frame_interval - elapsed)

    except Exception as exc:
        print(f"[IDAS] Fatal error: {exc}")
        raise
    finally:
        print("[IDAS] Shutting down...")
        vol_ctrl.restore_and_close()
        acq.stop()
        extractor.close()
        cv2.destroyAllWindows()
        print("[IDAS] Shutdown complete.")


if __name__ == "__main__":
    run()