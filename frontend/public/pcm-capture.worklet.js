class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.capacity = 32768;
    this.ring = new Float32Array(this.capacity);
    this.writeIndex = 0;
    this.nextPosition = 15;
    this.step = sampleRate / 16000;
    this.samples = [];
    this.frameSamples = 320;
  }

  process(inputs) {
    const channels = inputs[0];
    if (!channels || channels.length === 0 || channels[0].length === 0) return true;
    const length = channels[0].length;
    for (let i = 0; i < length; i++) {
      let sum = 0;
      for (let channel = 0; channel < channels.length; channel++) sum += channels[channel][i] || 0;
      this.ring[this.writeIndex % this.capacity] = sum / channels.length;
      this.writeIndex++;
    }

    while (this.nextPosition + 16 < this.writeIndex) {
      let value = 0;
      let weights = 0;
      for (let tap = -15; tap <= 15; tap++) {
        const distance = this.nextPosition - (Math.floor(this.nextPosition) + tap);
        const cutoff = Math.min(1, 16000 / sampleRate) * 0.45;
        const x = 2 * Math.PI * distance * cutoff;
        const sinc = x === 0 ? 1 : Math.sin(x) / x;
        const window = 0.5 + 0.5 * Math.cos(Math.PI * tap / 16);
        const weight = 2 * cutoff * sinc * window;
        const index = Math.floor(this.nextPosition) + tap;
        if (index >= 0 && this.writeIndex - index < this.capacity) {
          value += this.ring[index % this.capacity] * weight;
          weights += weight;
        }
      }
      const sample = Math.max(-1, Math.min(1, weights ? value / weights : 0));
      this.samples.push(Math.round(sample < 0 ? sample * 32768 : sample * 32767));
      this.nextPosition += this.step;

      if (this.samples.length === this.frameSamples) {
        const buffer = new ArrayBuffer(this.frameSamples * 2);
        const view = new DataView(buffer);
        this.samples.forEach((value, index) => view.setInt16(index * 2, value, true));
        this.port.postMessage(buffer, [buffer]);
        this.samples = [];
      }
    }
    return true;
  }
}

registerProcessor("voiceforge-pcm-capture", PcmCaptureProcessor);
