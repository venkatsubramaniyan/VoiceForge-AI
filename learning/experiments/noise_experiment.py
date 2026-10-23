
import numpy as np
import torch
from silero_vad import load_silero_vad


sample_rate = 16000
chunk_size = 512
duration_seconds = 3
speech_threshold = 0.5

# Generate reproducible random noise.
rng = np.random.default_rng(42)

audio = rng.normal(
    loc=0.0,
    scale=0.1,
    size=sample_rate * duration_seconds,
).astype(np.float32)

audio = np.clip(audio, -1.0, 1.0)

# Load Silero VAD model.
model = load_silero_vad()
model.reset_states()

speech_frames = 0
max_probability = 0.0

# Process audio in 512-sample frames.
for start in range(0, len(audio), chunk_size):
    chunk = audio[start : start + chunk_size]

    # Pad the final chunk if it contains fewer than 512 samples.
    if len(chunk) < chunk_size:
        chunk = np.pad(
            chunk,
            (0, chunk_size - len(chunk)),
            mode="constant",
        )

    probability = model(
        torch.from_numpy(chunk),
        sample_rate,
    ).item()

    max_probability = max(max_probability, probability)

    if probability >= speech_threshold:
        speech_frames += 1

# Display results.
print(f"Noise duration: {duration_seconds}s")
print(f"Maximum speech probability: {max_probability:.4f}")
print(f"Speech-positive frames: {speech_frames}")
