import numpy as np
import sounddevice as sd
import time
from ctypes import POINTER, cast
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# -----------------------------
# PARAMETERS
# -----------------------------
SAMPLE_RATE = 22050        # Microphone sample rate
DURATION = 1.0             # Seconds per audio chunk

ENERGY_THRESHOLD = 0.02    # Adjust based on mic sensitivity
LOW_VOLUME = 0.25          # 25% volume when external sound detected
NORMAL_VOLUME = 0.70       # 70% volume when quiet

# -----------------------------
# MICROPHONE SETUP
# -----------------------------
# Optional: set mic explicitly if needed
# Replace 1 with your mic index from sd.query_devices()
sd.default.device = (1, None)

# -----------------------------
# GET SYSTEM VOLUME CONTROL
# -----------------------------
devices = AudioUtilities.GetSpeakers()

# FIX for your Pycaw version: use EndpointVolume directly
volume = cast(devices.EndpointVolume, POINTER(IAudioEndpointVolume))

def set_volume(level: float):
    """Set master volume (scalar 0.0 - 1.0)."""
    level = max(0.0, min(1.0, level))
    volume.SetMasterVolumeLevelScalar(level, None)

def get_volume() -> float:
    """Read current master volume (scalar 0.0 - 1.0)."""
    return float(volume.GetMasterVolumeLevelScalar())

# -----------------------------
# AUDIO FEATURE
# -----------------------------
def rms_energy(audio: np.ndarray) -> float:
    """Root-mean-square energy of the signal."""
    return float(np.sqrt(np.mean(audio ** 2)))

# -----------------------------
# MAIN LOOP
# -----------------------------
print("\n🎧 Auto Music Volume Control Running")
print("🗣 External sound → volume reduces")
print("🔇 Silence → volume restores")
print("Press CTRL + C to stop\n")

# Initialize volume to normal
set_volume(NORMAL_VOLUME)
print(f"Initial system volume: {get_volume():.2f}\n")

try:
    while True:
        # Record short audio chunk
        audio = sd.rec(
            int(SAMPLE_RATE * DURATION),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype='float32'
        )
        sd.wait()

        audio = audio.flatten()
        energy = rms_energy(audio)

        print(f"Energy: {energy:.4f}")

        if energy > ENERGY_THRESHOLD:
            print("External sound detected → 🔉 Reducing volume\n")
            set_volume(LOW_VOLUME)
        else:
            print("Silence → 🔊 Restoring normal volume\n")
            set_volume(NORMAL_VOLUME)

        time.sleep(0.2)

except KeyboardInterrupt:
    set_volume(NORMAL_VOLUME)
    print("\n🛑 Program stopped. Volume restored.")