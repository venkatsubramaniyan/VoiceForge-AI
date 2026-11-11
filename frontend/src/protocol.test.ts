import { describe, expect, it } from "vitest";
import { control, decodeAudioFrame, encodeAudioFrame } from "./protocol";

describe("versioned WebSocket audio protocol", () => {
  it("encodes little-endian PCM with ordered big-endian metadata", () => {
    const pcm = new Uint8Array([0x34, 0x12, 0xcc, 0xed]).buffer;
    const frame = encodeAudioFrame(7, pcm);
    const view = new DataView(frame);
    expect(view.getUint32(5, false)).toBe(7);
    expect(view.getUint32(9, false)).toBe(2);
    expect([...decodeAudioFrame(frame, 7)]).toEqual([0x1234, -4660]);
  });

  it("rejects sequence gaps and malformed samples", () => {
    const frame = encodeAudioFrame(2, new Uint8Array([0, 0]).buffer);
    expect(() => decodeAudioFrame(frame, 0)).toThrow(/sequence/);
    expect(() => encodeAudioFrame(0, new Uint8Array([1]).buffer)).toThrow(/aligned/);
  });

  it("decodes interleaved stereo PCM using per-channel frame counts", () => {
    const pcm = new Uint8Array([1, 0, 2, 0, 3, 0, 4, 0]).buffer;
    const frame = encodeAudioFrame(0, pcm, 2);
    expect([...decodeAudioFrame(frame, 0, 2)]).toEqual([1, 2, 3, 4]);
    expect(() => decodeAudioFrame(frame, 0)).toThrow(/frame count/);
  });

  it("adds the version discriminator to controls", () => {
    expect(JSON.parse(control("heartbeat", { nonce: "n" }))).toEqual({
      v: 1, type: "heartbeat", nonce: "n",
    });
  });
});
