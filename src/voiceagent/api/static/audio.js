// Runs on the browser's audio thread. The browser calls process() for every 128 samples.

// Microphone: collects 512 samples, the size that the speech detector on the server expects.
class Recorder extends AudioWorkletProcessor {
  constructor() {
    super();
    this.frame = new Int16Array(512);
    this.filled = 0;
  }
  process(inputs) {
    const input = inputs[0][0];
    if (!input) return true;
    for (const sample of input) {
      this.frame[this.filled++] = Math.max(-1, Math.min(1, sample)) * 32767;
      if (this.filled === this.frame.length) {
        this.port.postMessage(this.frame.slice().buffer);
        this.filled = 0;
      }
    }
    return true;
  }
}

// Speaker: plays queued sentences, can drop them at once, and reports what was really played.
class Player extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.offset = 0; // samples of queue[0] already played
    this.stops = 0;
    this.played = 0; // since the last stop
    this.reported = 0;
    this.port.onmessage = ({ data }) => {
      if (data === "stop") {
        this.queue = [];
        this.offset = this.played = this.reported = 0;
        this.stops++;
      } else {
        this.queue.push(new Int16Array(data));
      }
    };
  }
  process(_, outputs) {
    const output = outputs[0][0];
    for (let i = 0; i < output.length && this.queue.length; i++) {
      output[i] = this.queue[0][this.offset++] / 32768;
      this.played++;
      if (this.offset === this.queue[0].length) {
        this.queue.shift();
        this.offset = 0;
      }
    }
    // About every 50 ms, and at once when there is nothing left to play.
    const news = this.played - this.reported;
    if (news >= sampleRate / 20 || (news && !this.queue.length)) {
      this.reported = this.played;
      this.port.postMessage({ type: "played", stops: this.stops, samples: this.played });
    }
    return true;
  }
}

registerProcessor("recorder", Recorder);
registerProcessor("player", Player);
