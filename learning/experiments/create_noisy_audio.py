
import wave
from pathlib import Path

import numpy as np


input_path = Path("speech_test.wav")
output_path = Path("speech_test_noisy.wav")
target_snr_db = 0
rng = np.random.default_rng(42)

# Read the original WAV file.
with wave.open(str(input_path), "rb") as wav:
    sample_rate = wav.getframerate()
    channels = wav.getnchannels()
    sample_width = wav.getsampwidth()
    frames = wav.readframes(wav.getnframes())

if channels != 1 or sample_width != 2 or sample_rate != 16000:
    raise ValueError("Expected 16 kHz, mono, 16-bit PCM WAV")

# Convert PCM audio to floating-point samples.
speech = np.frombuffer(frames, dtype="<i2").astype(np.float32)
speech = speech / 32768.0

# Generate white noise.
noise = rng.normal(0, 1, len(speech)).astype(np.float32)

# Calculate signal and noise power.
speech_power = np.mean(speech ** 2)
noise_power = np.mean(noise ** 2)

# Scale noise to achieve the target SNR.
target_noise_power = speech_power / (10 ** (target_snr_db / 10))
noise = noise * np.sqrt(target_noise_power / noise_power)
actual_noise_power = np.mean(noise ** 2)

actual_snr_db = 10 * np.log10(
    speech_power / actual_noise_power
)

print(f"Target SNR: {target_snr_db} dB")
print(f"Measured SNR: {actual_snr_db:.2f} dB")
print(f"Speech RMS: {np.sqrt(speech_power):.4f}")
print(f"Noise RMS: {np.sqrt(actual_noise_power):.4f}")


# Mix speech and noise.
noisy_audio = speech + noise

# Prevent clipping.
peak = np.max(np.abs(noisy_audio))
if peak > 1.0:
    noisy_audio = noisy_audio / peak

# Convert back to 16-bit PCM.
pcm_audio = (noisy_audio * 32767).astype("<i2")

# Save the noisy WAV file.
with wave.open(str(output_path), "wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(sample_rate)
    wav.writeframes(pcm_audio.tobytes())

print(f"Input file: {input_path}")
print(f"Output file: {output_path}")
print(f"Sample rate: {sample_rate} Hz")
print(f"Target SNR: {target_snr_db} dB")
print(f"Duration: {len(speech) / sample_rate:.2f}s")
