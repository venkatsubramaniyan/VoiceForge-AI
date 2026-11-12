import { afterEach, describe, expect, it, vi } from "vitest";
import { SequentialPcmPlayer } from "./audio";
import { encodeAudioFrame } from "./protocol";

class FakeAudioContext {
  static instances: FakeAudioContext[] = [];
  state = "running";
  currentTime = 1;
  destination = {};
  gains: { gain: { value: number }; connect: ReturnType<typeof vi.fn> }[] = [];
  sources: {
    connect: ReturnType<typeof vi.fn>;
    disconnect: ReturnType<typeof vi.fn>;
    start: ReturnType<typeof vi.fn>;
    stop: ReturnType<typeof vi.fn>;
    buffer: unknown;
    onended: (() => void) | null;
  }[] = [];
  buffers: { channels: number; frames: number; copies: Float32Array[] }[] = [];

  constructor() {
    FakeAudioContext.instances.push(this);
  }

  async resume() {}
  async close() {}

  createGain() {
    const node = { gain: { value: 1 }, connect: vi.fn() };
    this.gains.push(node);
    return node;
  }

  createBuffer(channels: number, frames: number) {
    const buffer = {
      channels,
      frames,
      copies: [] as Float32Array[],
      copyToChannel(samples: Float32Array, channel: number) {
        this.copies[channel] = samples;
      },
    };
    this.buffers.push(buffer);
    return buffer;
  }

  createBufferSource() {
    const source = {
      connect: vi.fn(),
      disconnect: vi.fn(),
      start: vi.fn(),
      stop: vi.fn(),
      buffer: null as unknown,
      onended: null as (() => void) | null,
    };
    this.sources.push(source);
    return source;
  }
}

afterEach(() => {
  FakeAudioContext.instances = [];
  vi.unstubAllGlobals();
});

describe("sequential PCM playback", () => {
  it("reports drained only after end-of-stream and every buffer has completed", async () => {
    vi.stubGlobal("AudioContext", FakeAudioContext);
    const drained = vi.fn();
    const player = new SequentialPcmPlayer(undefined, undefined, drained);
    player.begin("turn-a");
    for (const sequence of [0, 1]) {
      await player.push(
        encodeAudioFrame(sequence, new Uint8Array([0x00, 0x40]).buffer),
        "turn-a", 24_000,
      );
    }
    player.end("obsolete");
    expect(drained).not.toHaveBeenCalled();
    player.end("turn-a");
    const context = FakeAudioContext.instances[0];
    context.sources[0].onended?.();
    expect(drained).not.toHaveBeenCalled();
    context.sources[1].onended?.();
    expect(drained).toHaveBeenCalledExactlyOnceWith("turn-a");
    player.dispose();
  });

  it("does not report interrupted playback as drained", async () => {
    vi.stubGlobal("AudioContext", FakeAudioContext);
    const drained = vi.fn();
    const player = new SequentialPcmPlayer(undefined, undefined, drained);
    player.begin("turn-a");
    await player.push(
      encodeAudioFrame(0, new Uint8Array([0x00, 0x40]).buffer),
      "turn-a", 24_000,
    );
    player.end("turn-a");
    const source = FakeAudioContext.instances[0].sources[0];
    player.clear();
    source.onended?.();
    expect(drained).not.toHaveBeenCalled();
    player.dispose();
  });

  it("keeps sequences aligned while muted and supports stereo frames", async () => {
    vi.stubGlobal("AudioContext", FakeAudioContext);
    const player = new SequentialPcmPlayer();
    player.setMuted(true);
    player.begin("turn-a");

    const stereo = new Uint8Array([0x00, 0x40, 0x00, 0xc0]);
    await player.push(encodeAudioFrame(0, stereo.buffer, 2), "turn-a", 16_000, 2);
    await player.push(
      encodeAudioFrame(1, new Uint8Array([0x00, 0x20, 0x00, 0xe0]).buffer, 2),
      "turn-a",
      16_000,
      2,
    );

    const context = FakeAudioContext.instances[0];
    expect(context.gains[0].gain.value).toBe(0);
    expect(context.buffers[0].channels).toBe(2);
    expect([...context.buffers[0].copies[0]]).toEqual([0.5]);
    expect([...context.buffers[0].copies[1]]).toEqual([-0.5]);
    expect(context.sources).toHaveLength(2);
    expect(context.sources[0].start).toHaveBeenCalledOnce();
    player.dispose();
  });

  it("acknowledges only completed audio and suppresses acknowledgements after interruption", async () => {
    vi.stubGlobal("AudioContext", FakeAudioContext);
    const onPlayed = vi.fn();
    const player = new SequentialPcmPlayer(undefined, onPlayed);
    player.begin("turn-a");

    await player.push(
      encodeAudioFrame(0, new Uint8Array([0x00, 0x40]).buffer),
      "turn-a",
      24_000,
    );
    const context = FakeAudioContext.instances[0];
    expect(onPlayed).not.toHaveBeenCalled();
    context.sources[0].onended?.();
    expect(onPlayed).toHaveBeenCalledWith("turn-a", 0);

    await player.push(
      encodeAudioFrame(1, new Uint8Array([0x00, 0x20]).buffer),
      "turn-a",
      24_000,
    );
    const interruptedSource = context.sources[1];
    player.clear();
    interruptedSource.onended?.();
    expect(onPlayed).toHaveBeenCalledTimes(1);
    player.dispose();
  });
});
