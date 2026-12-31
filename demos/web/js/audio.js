/** PCM conversion and playback receipts tied to the current conversation. */
export function resample(input, sourceRate, targetRate = 16000) {
  if (sourceRate === targetRate) return input;
  const ratio = sourceRate / targetRate,
    output = new Float32Array(Math.floor(input.length / ratio));
  for (let i = 0; i < output.length; i++) {
    const start = i * ratio,
      end = Math.min(input.length, (i + 1) * ratio);
    let total = 0;
    for (let j = Math.floor(start); j < Math.ceil(end); j++)
      total += input[j] * (Math.min(end, j + 1) - Math.max(start, j));
    output[i] = total / (end - start);
  }
  return output;
}
export function pcm16(samples) {
  const bytes = new Uint8Array(samples.length * 2),
    view = new DataView(bytes.buffer);
  samples.forEach((value, i) => {
    const v = Math.max(-1, Math.min(1, value));
    view.setInt16(i * 2, v < 0 ? v * 32768 : v * 32767, true);
  });
  return bytes;
}
export function encode(bytes) {
  let result = "";
  for (let i = 0; i < bytes.length; i += 32768)
    result += String.fromCharCode(...bytes.subarray(i, i + 32768));
  return btoa(result);
}
export function decode(value) {
  const text = atob(value),
    bytes = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
  return bytes;
}
export class AudioPlayer {
  constructor({
    ack,
    onText,
    onActivity,
    onError,
    onPlaybackStart = null,
    onPlaybackStats = null,
    bufferSeconds = 0,
    maxWaitMs = 0,
    maxQueuedSeconds = 60,
  }) {
    if (
      !Number.isFinite(bufferSeconds) ||
      bufferSeconds < 0 ||
      !Number.isFinite(maxWaitMs) ||
      maxWaitMs < 0 ||
      !Number.isFinite(maxQueuedSeconds) ||
      maxQueuedSeconds <= bufferSeconds
    )
      throw Error("Invalid playback buffer settings");
    this.ack = ack;
    this.onText = onText;
    this.onActivity = onActivity;
    this.onError = onError;
    this.onPlaybackStart = onPlaybackStart;
    this.onPlaybackStats = onPlaybackStats;
    this.context = null;
    this.sources = new Set();
    this.audibleSources = new Set();
    this.cursor = 0;
    this.epoch = 0;
    this.muted = false;
    this.chain = Promise.resolve();
    this.level = 0;
    this.bufferSeconds = bufferSeconds;
    this.maxWaitMs = maxWaitMs;
    this.maxQueuedSeconds = maxQueuedSeconds;
    this.pending = [];
    this.pendingSeconds = 0;
    this.bufferTimer = null;
    this.waitStartedAt = null;
    this.lastUtterance = null;
    this.recovery = null;
    this.startupMs = 0;
  }
  get active() {
    return this.audibleSources.size > 0;
  }
  setPlaybackBuffer({ startup_ms = 0, rebuffer_ms = 0, rebuffer_max_wait_ms = 0 } = {}) {
    if (
      !Number.isFinite(startup_ms) || startup_ms < 0 || startup_ms > 2400 ||
      !Number.isFinite(rebuffer_ms) || rebuffer_ms < 0 ||
      rebuffer_ms >= this.maxQueuedSeconds * 1000 ||
      !Number.isFinite(rebuffer_max_wait_ms) || rebuffer_max_wait_ms < 0 ||
      rebuffer_max_wait_ms > 2147483647
    )
      throw Error("Invalid playback recovery settings");
    this.startupMs = startup_ms;
    this.recovery = {
      seconds: rebuffer_ms / 1000,
      maxWaitMs: rebuffer_max_wait_ms,
    };
  }
  async prime() {
    if (this.context?.state === "closed") this.releaseContext();
    if (!this.context) {
      const Context = window.AudioContext || window.webkitAudioContext;
      this.context = new Context();
      this.gain = this.context.createGain();
      this.gain.gain.value = this.muted ? 0 : 1;
      this.analyser = this.context.createAnalyser();
      this.analyser.fftSize = 256;
      this.gain.connect(this.analyser).connect(this.context.destination);
      this.samples = new Uint8Array(this.analyser.fftSize);
    }
    if (this.context.state !== "running") await this.context.resume();
  }
  releaseContext() {
    const context = this.context;
    this.context = this.gain = this.analyser = this.samples = null;
    if (context && context.state !== "closed") void context.close().catch(() => {});
  }
  setMuted(value) {
    this.muted = value;
    if (this.gain) this.gain.gain.value = value ? 0 : 1;
  }
  clear() {
    for (const source of this.sources) source.traceBeforeStop?.();
    this.epoch++;
    this.cancelBufferTimer();
    this.pending = [];
    this.pendingSeconds = 0;
    for (const source of this.sources) {
      clearTimeout(source.traceTimer);
      source.onended = null;
      try {
        source.stop();
        source.disconnect();
      } catch {}
    }
    this.sources.clear();
    this.audibleSources.clear();
    this.cursor = 0;
    this.lastUtterance = null;
    this.level = 0;
    this.chain = Promise.resolve();
    this.onActivity(false);
  }
  enqueue(message) {
    const epoch = this.epoch;
    // Count scheduled lead at arrival, before waiting on the decode chain.
    const lead = Math.max(0, this.cursor - (this.context?.currentTime ?? 0));
    this.chain = this.chain
      .then(() => this.play(message, epoch, lead))
      .catch((error) => {
        if (epoch === this.epoch) this.onError(error);
      });
  }
  finish(utteranceId) {
    // End markers share the decode lane, including asynchronous WAV decoding.
    // A short final answer must not wait for another chunk or another turn.
    const epoch = this.epoch;
    this.chain = this.chain
      .then(() => {
        if (epoch !== this.epoch) return;
        if (this.pending.some(({ message }) => message.utterance_id === utteranceId))
          this.drain(true);
        if (this.lastUtterance === utteranceId) this.lastUtterance = null;
      })
      .catch((error) => {
        if (epoch === this.epoch) this.onError(error);
      });
  }
  async play(message, epoch, lead = 0) {
    if (epoch !== this.epoch) return;
    await this.prime();
    if (epoch !== this.epoch) return;
    const bytes = decode(message.data);
    let buffer;
    if (message.format === "wav") {
      buffer = await this.context.decodeAudioData(bytes.buffer.slice(0));
    } else if (message.format === "pcm_s16le") {
      const channels = message.channels,
        frames = bytes.length / (2 * channels);
      if (
        !Number.isFinite(message.sample_rate) ||
        message.sample_rate <= 0 ||
        !Number.isInteger(channels) ||
        channels < 1 ||
        channels > 2 ||
        !Number.isInteger(frames) ||
        frames < 1
      )
        throw Error("Invalid audio chunk");
      buffer = this.context.createBuffer(channels, frames, message.sample_rate);
      const view = new DataView(bytes.buffer);
      for (let ch = 0; ch < channels; ch++) {
        const samples = buffer.getChannelData(ch);
        for (let i = 0; i < frames; i++)
          samples[i] = view.getInt16((i * channels + ch) * 2, true) / 32768;
      }
    } else throw Error("Unsupported audio format");
    if (epoch !== this.epoch) return;
    if (this.pending.length && this.pending[0].message.utterance_id !== message.utterance_id)
      this.drain(true);
    const roomNeeded = () =>
      Math.max(0, this.cursor - this.context.currentTime) +
      this.pendingSeconds + buffer.duration - this.maxQueuedSeconds;
    while (roomNeeded() > 0) {
      if (
        buffer.duration > this.maxQueuedSeconds ||
        (message.decode_mode !== "reference" && message.decode_mode !== "streaming")
      )
        throw Error("Playback buffer is full");
      // A fast streaming tail can also outrun the audio clock. Only pause the
      // scheduling chain. clear() invalidates this epoch and can start a new one.
      await new Promise((resolve) => setTimeout(resolve, Math.min(250, Math.ceil(roomNeeded() * 1000))));
      if (epoch !== this.epoch) return;
    }
    if (message.text) this.onText(message.text, message.utterance_id);
    this.pending.push({ message, buffer, epoch, lead });
    this.pendingSeconds += buffer.duration;
    this.drain();
  }
  cancelBufferTimer() {
    if (this.bufferTimer !== null) clearTimeout(this.bufferTimer);
    this.bufferTimer = null;
    this.waitStartedAt = null;
  }
  drain(force = false) {
    if (!this.pending.length) return;
    const now = this.context.currentTime;
    const continuous = this.cursor > 0 && this.cursor + 1e-9 >= now;
    const id = this.pending[0].message.utterance_id;
    const underrun = !continuous && id != null && id === this.lastUtterance;
    // Optional start delay applies once per reply. A final drain bypasses it.
    const startup = !underrun && this.startupMs > 0;
    const recovery = underrun && this.recovery;
    const target = recovery ? recovery.seconds : this.bufferSeconds;
    const wait = startup ? this.startupMs : recovery ? recovery.maxWaitMs : this.maxWaitMs;
    if (!continuous && !force && wait > 0 && (startup || this.pendingSeconds + 1e-9 < target)) {
      if (this.bufferTimer === null) {
        const epoch = this.epoch;
        this.waitStartedAt = performance.now();
        const timer = setTimeout(() => {
          if (epoch !== this.epoch || timer !== this.bufferTimer) return;
          this.bufferTimer = null;
          try {
            this.drain(true);
          } catch (error) {
            this.onError(error);
          }
        }, wait);
        this.bufferTimer = timer;
      }
      return;
    }
    const holdMs = underrun && this.waitStartedAt !== null
      ? performance.now() - this.waitStartedAt : 0;
    this.cancelBufferTimer();
    // Only a fresh start needs lead time. All subsequent buffers share one
    // sample clock, independent of network arrival times and chunk lengths.
    const previousEnd = this.cursor;
    if (!continuous) this.cursor = now + 0.02;
    const gap = underrun ? this.cursor - previousEnd : 0;
    this.lastUtterance = id;
    const ready = this.pending;
    this.pending = [];
    this.pendingSeconds = 0;
    for (const item of ready) {
      this.schedule(item);
      if (this.onPlaybackStats) {
        // One gap and one hold per restart, even when draining many packets.
        try {
          this.onPlaybackStats({
            type: "playback_stats",
            utterance_id: id,
            chunk_index: item.message.chunk_index,
            lead_ms: Math.round(item.lead * 1000),
            gap_ms: item === ready[0] ? Math.round(gap * 1000) : 0,
            rebuffer_ms: item === ready[0] ? Math.round(holdMs) : 0,
          });
        } catch (error) { console.warn("Playback stats failed", error); }
      }
    }
    this.onActivity(this.audibleSources.size > 0);
  }
  schedule({ message, buffer, epoch }) {
    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.gain);
    const start = this.cursor;
    let traced = false;
    let timing = null;
    if (this.onPlaybackStart) {
      const now = performance.now();
      const stamp = this.context.getOutputTimestamp?.();
      const mapped = stamp?.performanceTime > 0 && Number.isFinite(stamp.contextTime);
      const estimated = mapped
        ? stamp.performanceTime + (start - stamp.contextTime) * 1000
        : now + (start - this.context.currentTime + (this.context.outputLatency || this.context.baseLatency || 0)) * 1000;
      timing = {
        scheduled_context_time_s: start,
        estimated_output_start_perf_ms: estimated,
        output_clock_method: mapped ? "getOutputTimestamp" : "context_time_plus_reported_latency",
        output_latency_ms: (this.context.outputLatency || 0) * 1000,
        base_latency_ms: (this.context.baseLatency || 0) * 1000,
        duration_ms: buffer.duration * 1000,
      };
    }
    const trace = () => {
      if (traced || !timing || epoch !== this.epoch) return;
      traced = true;
      clearTimeout(source.traceTimer);
      try {
        this.onPlaybackStart(message, {...timing,
          callback_perf_ms: performance.now(), context_state: this.context.state,
          muted: this.muted,
        });
      } catch (error) { console.warn("Playback timing callback failed", error); }
    };
    source.traceBeforeStop = () => { if (this.context.currentTime >= start) trace(); };
    source.onended = () => {
      trace();
      clearTimeout(source.traceTimer);
      this.sources.delete(source);
      this.audibleSources.delete(source);
      source.disconnect();
      if (epoch !== this.epoch) return;
      this.ack({
        type: "playback_ack",
        utterance_id: message.utterance_id,
        chunks: message.chunk_seq,
      });
      if (!this.audibleSources.size) this.onActivity(false);
    };
    this.sources.add(source);
    if (message.silent !== true) this.audibleSources.add(source);
    source.start(this.cursor);
    if (timing) source.traceTimer = setTimeout(trace, Math.max(0, timing.estimated_output_start_perf_ms - performance.now()));
    this.cursor += buffer.duration;
  }
  amplitude() {
    if (!this.analyser || !this.sources.size) return 0;
    this.analyser.getByteTimeDomainData(this.samples);
    let energy = 0;
    for (const value of this.samples) energy += (value - 128) ** 2;
    return Math.min(1, Math.sqrt(energy / this.samples.length) / 34);
  }
}
