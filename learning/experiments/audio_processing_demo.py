import struct
import wave
import time

with wave.open("test.wav", "rb") as audio:
    print("Channels:", audio.getnchannels())
    print("Sample rate:", audio.getframerate())
    print("Sample width:", audio.getsampwidth(), "bytes")
    print("Total frames:", audio.getnframes())
    duration = audio.getnframes() / audio.getframerate()
    print("Duration:", duration, "seconds")
    audio_data = audio.readframes(10)
    print("Bytes read:", len(audio_data))
    samples = struct.unpack("<10h", audio_data)
    print("PCM samples:", samples)
    audio.rewind()
    chunk_size = 1600
    chunk = audio.readframes(chunk_size)
    print("Chunk size in bytes:", len(chunk))
    audio.rewind()

    chunk_count = 0

    while True:
       chunk = audio.readframes(1600)
       if not chunk:
            break
       chunk_count += 1
       print(f"Processed chunk {chunk_count}: {len(chunk)} bytes")
       time.sleep(0.1)
    print("Total chunks:", chunk_count)
