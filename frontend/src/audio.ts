import { decodeAudioFrame, encodeAudioFrame, MAX_FRAME_BYTES } from "./protocol";

export class SequentialPcmPlayer {
  private context: AudioContext | undefined;
  private output: GainNode | undefined;
  private muted = false;
  private nextTime = 0;
  private activeTurn: string | undefined;
  private scheduled: AudioBufferSourceNode[] = [];
  private expectedSequence = 0;
  private queuedSeconds = 0;
  private readonly maxQueuedSeconds = 8;
  private playbackGeneration = 0;
  private endedTurn: string | undefined;
  private readonly onUnderrun: () => void;
  private readonly onPlayed: (turnId: string, sequence: number) => void;
  private readonly onDrained: (turnId: string) => void;

  constructor(
    onUnderrun: () => void = () => undefined,
    onPlayed: (turnId: string, sequence: number) => void = () => undefined,
    onDrained: (turnId: string) => void = () => undefined,
  ) {
    this.onUnderrun = onUnderrun;
    this.onPlayed = onPlayed;
    this.onDrained = onDrained;
  }

  async resume(): Promise<void> {
    if (!this.context) {
      this.context = new AudioContext();
      this.output = this.context.createGain();
      this.output.gain.value = this.muted ? 0 : 1;
      this.output.connect(this.context.destination);
    }
    if (this.context.state === "suspended") await this.context.resume();
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.output) this.output.gain.value = muted ? 0 : 1;
  }

  begin(turnId: string): void {
    if (this.activeTurn === turnId) return;
    this.clear();
    this.activeTurn = turnId;
    this.expectedSequence = 0;
  }

  async push(
    frame: ArrayBuffer,
    turnId: string,
    sampleRate: number,
    channels = 1,
  ): Promise<void> {
    await this.resume();
    if (turnId !== this.activeTurn) return;
    const sequence = this.expectedSequence++;
    const samples = decodeAudioFrame(frame, sequence, channels);
    const frameCount = samples.length / channels;
    const duration = frameCount / sampleRate;
    if (this.queuedSeconds + duration > this.maxQueuedSeconds) {
      this.clear();
      throw new Error("Playback buffer limit reached; response audio was stopped.");
    }
    const context = this.context!;
    if (this.nextTime < context.currentTime) {
      if (this.nextTime !== 0) this.onUnderrun();
      this.nextTime = context.currentTime + 0.03;
    }
    const audio = context.createBuffer(channels, frameCount, sampleRate);
    for (let channel = 0; channel < channels; channel++) {
      const channelSamples = new Float32Array(frameCount);
      for (let frameIndex = 0; frameIndex < frameCount; frameIndex++) {
        channelSamples[frameIndex] = samples[frameIndex * channels + channel] / 32768;
      }
      audio.copyToChannel(channelSamples, channel);
    }
    const source = context.createBufferSource();
    source.buffer = audio;
    source.connect(this.output!);
    const playbackGeneration = this.playbackGeneration;
    source.onended = () => {
      if (playbackGeneration !== this.playbackGeneration) return;
      this.queuedSeconds = Math.max(0, this.queuedSeconds - duration);
      this.scheduled = this.scheduled.filter((item) => item !== source);
      if (this.activeTurn === turnId) this.onPlayed(turnId, sequence);
      this.notifyDrained(turnId);
    };
    source.start(this.nextTime);
    this.nextTime += duration;
    this.queuedSeconds += duration;
    this.scheduled.push(source);
  }

  end(turnId: string): void {
    if (this.activeTurn !== turnId) return;
    this.endedTurn = turnId;
    this.notifyDrained(turnId);
  }

  private notifyDrained(turnId: string): void {
    if (this.endedTurn !== turnId || this.queuedSeconds > 0) return;
    this.endedTurn = undefined;
    this.onDrained(turnId);
  }

  clear(): void {
    this.playbackGeneration++;
    this.scheduled.forEach((source) => {
      try { source.stop(); } catch { /* Already ended. */ }
      source.disconnect();
    });
    this.scheduled = [];
    this.nextTime = 0;
    this.queuedSeconds = 0;
    this.endedTurn = undefined;
    this.activeTurn = undefined;
    this.expectedSequence = 0;
  }

  dispose(): void {
    this.clear();
    void this.context?.close();
    this.context = undefined;
  }
}

export async function beginCapture(
  socket: WebSocket,
  onState: (active: boolean) => void,
  onError: (message: string) => void,
): Promise<() => void> {
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
    throw new Error("This browser does not support microphone capture.");
  }
  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
  } catch (error) {
    throw new Error(error instanceof DOMException && error.name === "NotAllowedError"
      ? "Microphone permission was denied. You can continue by typing."
      : "Microphone is unavailable. You can continue by typing.");
  }
  const context = new AudioContext();
  const source = context.createMediaStreamSource(stream);
  try {
    await context.audioWorklet.addModule("/pcm-capture.worklet.js");
    const worklet = new AudioWorkletNode(context, "voiceforge-pcm-capture");
    const mute = context.createGain();
    mute.gain.value = 0;
    let sequence = 0;
    worklet.port.onmessage = (event: MessageEvent<ArrayBuffer>) => {
      if (socket.readyState !== WebSocket.OPEN) return;
      try {
        socket.send(encodeAudioFrame(sequence++, event.data));
      } catch (error) {
        onError(error instanceof Error ? error.message : "Audio send failed.");
      }
    };
    source.connect(worklet);
    worklet.connect(mute);
    mute.connect(context.destination);
    onState(true);
    return () => {
      onState(false);
      worklet.port.close();
      worklet.disconnect();
      mute.disconnect();
      source.disconnect();
      stream.getTracks().forEach((track) => track.stop());
      void context.close();
    };
  } catch (error) {
    stream.getTracks().forEach((track) => track.stop());
    await context.close();
    throw error;
  }
}

export function isAudioMessage(data: unknown): data is ArrayBuffer {
  return data instanceof ArrayBuffer && data.byteLength <= MAX_FRAME_BYTES;
}
