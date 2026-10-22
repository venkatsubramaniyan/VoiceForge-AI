
import wave

with wave.open("test_305.wav", "rb") as wav:
    sample_rate = wav.getframerate()
    chunk_frames = sample_rate // 10  # 100 ms

    chunk_number = 0
    total_frames = 0

    while True:
        audio_chunk = wav.readframes(chunk_frames)

        if not audio_chunk:
            break

        chunk_number += 1

        frames = len(audio_chunk) // (
            wav.getsampwidth() * wav.getnchannels()
        )
        total_frames += frames

        print(f"Chunk {chunk_number}: {frames} frames")

    print("Total chunks:", chunk_number)
    print("Frames processed:", total_frames)
    print("Original frames:", wav.getnframes())

    assert total_frames == wav.getnframes()
    print("PASS: No audio frames lost!")
