export const PROTOCOL_VERSION = 1;
const MAGIC = [0x56, 0x46, 0x31, 0x32];
export const INPUT_SAMPLE_RATE = 16_000;
export const INPUT_FRAME_SAMPLES = 320;
export const MAX_FRAME_BYTES = 8192;

export function encodeAudioFrame(sequence: number, pcm: ArrayBuffer, channels = 1): ArrayBuffer {
  if (!Number.isInteger(sequence) || sequence < 0 || sequence > 0xffffffff
      || !Number.isInteger(channels) || channels < 1 || channels > 2
      || pcm.byteLength === 0 || pcm.byteLength % (channels * 2) !== 0
      || pcm.byteLength + 13 > MAX_FRAME_BYTES) {
    throw new Error("Audio frame must be nonempty, 16-bit aligned and within the message limit.");
  }
  const buffer = new ArrayBuffer(13 + pcm.byteLength);
  const view = new DataView(buffer);
  MAGIC.forEach((byte, index) => view.setUint8(index, byte));
  view.setUint8(4, PROTOCOL_VERSION);
  view.setUint32(5, sequence, false);
  view.setUint32(9, pcm.byteLength / (channels * 2), false);
  new Uint8Array(buffer, 13).set(new Uint8Array(pcm));
  return buffer;
}

export function decodeAudioFrame(
  buffer: ArrayBuffer,
  expectedSequence: number,
  channels = 1,
): Int16Array {
  if (buffer.byteLength < 15 || buffer.byteLength > MAX_FRAME_BYTES) {
    throw new Error("Invalid audio message size.");
  }
  if (!Number.isInteger(channels) || channels < 1 || channels > 2) {
    throw new Error("Unsupported audio channel count.");
  }
  const view = new DataView(buffer);
  if (MAGIC.some((byte, index) => view.getUint8(index) !== byte)
      || view.getUint8(4) !== PROTOCOL_VERSION
      || view.getUint32(5, false) !== expectedSequence) {
    throw new Error("Invalid audio header or sequence.");
  }
  const frames = view.getUint32(9, false);
  if (frames === 0 || 13 + frames * channels * 2 !== buffer.byteLength) {
    throw new Error("Invalid PCM frame count.");
  }
  const samples = new Int16Array(frames * channels);
  for (let index = 0; index < samples.length; index++) {
    samples[index] = view.getInt16(13 + index * 2, true);
  }
  return samples;
}

export function control<T extends Record<string, unknown>>(type: string, value: T): string {
  return JSON.stringify({ v: PROTOCOL_VERSION, type, ...value });
}
