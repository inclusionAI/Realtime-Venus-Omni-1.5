/** Native-rate float audio; benchmark conversion runs on the backend. */
export class MediaCapture {
  constructor(video, { onChunk, onFrame, onLevel, onEnded }) {
    Object.assign(this, { video, onChunk, onFrame, onLevel, onEnded });
    this.canvas = document.createElement("canvas");
    this.generation = 0;
    this.stream = null;
    this.context = null;
    this.node = null;
    this.analyser = null;
    this.waveform = null;
    this.muted = false;
    this.active = false;
  }
  async prepare() {
    if (!navigator.mediaDevices?.getUserMedia)
      throw Object.assign(Error("Secure context required"), {
        name: "InsecureContextError",
      });
    this.generation++;
    // Load the worklet before requesting media. There must be no network
    // round trip between opening the device and connecting the audio graph.
    const Context = window.AudioContext || window.webkitAudioContext;
    const context = new Context();
    this.context = context;
    await context.resume();
    if (this.context !== context) return;
    await context.audioWorklet.addModule("/static/js/capture-worklet.js?v=1.5.0-tools.2");
  }
  async start(mode, devices) {
    const generation = this.generation;
    const context = this.context;
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        ...(devices.microphone
          ? { deviceId: { exact: devices.microphone } }
          : {}),
      },
      video: mode === "camera" ? {
        width: {ideal: 960}, height: {ideal: 540},
        ...(devices.camera ? {deviceId: {exact: devices.camera}} : {}),
      } : false,
    });
    if (generation !== this.generation) {
      stream.getTracks().forEach((track) => track.stop());
      return false;
    }
    this.stream = stream;
    this.muted = false;
    for (const track of stream.getTracks())
      track.onended = () => {
        if (this.stream === stream) this.onEnded();
      };
    if (mode === "camera") {
      this.video.muted = true;
      this.video.srcObject = stream;
      // A slow camera must not block the microphone's first audio packet.
      void this.video.play().catch(() => {
        if (generation === this.generation) this.onEnded();
      });
    }
    const source = context.createMediaStreamSource(stream),
      analyser = context.createAnalyser(),
      node = new AudioWorkletNode(context, "venus-capture"),
      gain = context.createGain();
    analyser.fftSize = 2048;
    this.analyser = analyser;
    this.waveform = new Float32Array(analyser.fftSize);
    gain.gain.value = 0;
    source.connect(analyser).connect(node).connect(gain).connect(context.destination);
    this.node = node;
    // One frame per 500 ms unit. Keep the next frame behind the previous
    // unit's resampling guard, including exact sample boundaries.
    const samplesPerUnit = context.sampleRate / 2;
    const guard = Math.ceil(context.sampleRate * 0.002);
    let sentSamples = 0, nextFrame = 0;
    node.port.onmessage = ({ data }) => {
      if (generation !== this.generation || !(data instanceof Float32Array))
        return;
      let energy = 0;
      for (const value of data) energy += value * value;
      this.onLevel(this.muted ? 0 : Math.min(1, Math.sqrt(energy / data.length) * 7));
      if (!this.active) return;
      // Count microphone samples rather than wall-clock video callbacks.
      // Skip only the image if the device is not ready or JPEG encoding fails.
      if (mode === "camera" && sentSamples >= nextFrame && this.video.readyState >= 2) {
        nextFrame = (Math.floor(sentSamples / samplesPerUnit) + 1) * samplesPerUnit + guard;
        try {
          const {videoWidth: w, videoHeight: h} = this.video;
          const scale = Math.min(1, 640 / Math.max(w, h));
          this.canvas.width = Math.max(2, Math.round(w * scale));
          this.canvas.height = Math.max(2, Math.round(h * scale));
          this.canvas.getContext("2d").drawImage(this.video, 0, 0, this.canvas.width, this.canvas.height);
          const image = this.canvas.toDataURL("image/jpeg", 0.82);
          if (image.startsWith("data:image/jpeg;base64,") && image.length < 220000)
            this.onFrame(image.split(",")[1]);
        } catch { /* Continue streaming the microphone. */ }
      }
      // Send native-rate float samples; the backend applies benchmark DSP.
      const bytes = new Uint8Array(data.length * 4);
      // A worklet message queued before mute can still contain speech.
      // Keep the sample clock running but send silence while muted.
      if (!this.muted) {
        const view = new DataView(bytes.buffer);
        data.forEach((value, i) => view.setFloat32(i * 4, value, true));
      }
      if (this.onChunk(bytes, "f32le", context.sampleRate) !== false) sentSamples += data.length;
    };
    return true;
  }
  setMuted(value) {
    this.muted = value;
    this.stream?.getAudioTracks().forEach((track) => (track.enabled = !value));
    if (value) this.onLevel(0);
  }
  readWaveform() {
    if (!this.analyser || !this.context || this.muted) return null;
    this.analyser.getFloatTimeDomainData(this.waveform);
    return { samples: this.waveform, sampleRate: this.context.sampleRate };
  }
  async stop() {
    this.generation++;
    this.active = false;
    this.node?.disconnect();
    this.node = null;
    this.analyser?.disconnect();
    this.analyser = null;
    this.waveform = null;
    this.stream?.getTracks().forEach((track) => {
      track.onended = null;
      track.stop();
    });
    this.stream = null;
    this.video.srcObject = null;
    const context = this.context;
    this.context = null;
    if (context) void context.close().catch(() => {});
    this.onLevel(0);
  }
}
