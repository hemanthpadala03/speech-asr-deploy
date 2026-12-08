/* Live transcription: microphone -> 16 kHz 16-bit PCM -> WebSocket /ws/stream. */
(function () {
  const $ = (id) => document.getElementById(id);
  let ws = null, ctx = null, stream = null, node = null, src = null, committed = "", running = false;

  // AudioWorklet that downsamples to 16 kHz and posts Int16 frames of 100 ms.
  const WORKLET = `
  class Down extends AudioWorkletProcessor {
    constructor() { super(); this.ratio = sampleRate / 16000; this.acc = []; this.pos = 0; }
    process(inputs) {
      const ch = inputs[0][0];
      if (!ch) return true;
      let level = 0;
      for (let i = 0; i < ch.length; i++) level = Math.max(level, Math.abs(ch[i]));
      while (this.pos < ch.length) { this.acc.push(ch[Math.floor(this.pos)]); this.pos += this.ratio; }
      this.pos -= ch.length;
      if (this.acc.length >= 1600) {
        const out = new Int16Array(this.acc.length);
        for (let i = 0; i < this.acc.length; i++) out[i] = Math.max(-1, Math.min(1, this.acc[i])) * 32767;
        this.port.postMessage({ pcm: out.buffer, level }, [out.buffer]);
        this.acc = [];
      }
      return true;
    }
  }
  registerProcessor("down16k", Down);`;

  function render(partial) {
    const box = $("liveText");
    box.textContent = "";
    const fixed = document.createElement("span");
    fixed.textContent = committed;
    const guess = document.createElement("span");
    guess.className = "partial";
    guess.textContent = partial ? (committed ? " " : "") + partial : "";
    box.append(fixed, guess);
  }
  function status(text, on) {
    $("liveStatus").textContent = text;
    $("liveStatus").classList.toggle("on", !!on);
  }

  async function start() {
    if (running) return;
    committed = "";
    render("");
    $("liveStats").hidden = false;
    $("lsAudio").textContent = "0 s"; $("lsDecode").textContent = "-"; $("lsCalls").textContent = "0";
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
    } catch (e) {
      status("Microphone blocked. Allow access in the browser and try again.");
      return;
    }
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/stream`);
    ws.binaryType = "arraybuffer";
    let calls = 0;
    ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.type === "ready") { status(`Listening, up to ${m.max_seconds} s`, true); }
      else if (m.type === "update") {
        if (m.committed) committed = (committed + " " + m.committed).trim();
        render(m.partial);
        calls += 1;
        $("lsAudio").textContent = `${m.audio_sec.toFixed(1)} s`;
        $("lsDecode").textContent = `${m.decode_ms} ms`;
        $("lsCalls").textContent = String(calls);
      } else if (m.type === "final") {
        committed = m.text || committed;
        render("");
        status(m.limit_reached ? "Stopped at the time limit. Final transcript below." : "Done. Final transcript below.");
        cleanup();
      } else if (m.type === "error") { status(m.detail); cleanup(); }
    };
    ws.onclose = () => { if (running) { status("Connection closed."); cleanup(); } };
    ws.onopen = async () => {
      ctx = new AudioContext();
      const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
      await ctx.audioWorklet.addModule(url);
      src = ctx.createMediaStreamSource(stream);
      node = new AudioWorkletNode(ctx, "down16k");
      node.port.onmessage = (e) => {
        $("liveLevel").style.width = `${Math.min(100, e.data.level * 140)}%`;
        if (ws && ws.readyState === 1) ws.send(e.data.pcm);
      };
      src.connect(node);
      running = true;
      $("liveBtn").textContent = "Stop";
    };
  }

  function stop() {
    if (!running) return;
    status("Finishing the transcript...");
    if (ws && ws.readyState === 1) ws.send("end");
    stopAudio();
  }
  function stopAudio() {
    try { src && src.disconnect(); node && node.disconnect(); } catch (e) {}
    if (ctx) ctx.close();
    if (stream) stream.getTracks().forEach((t) => t.stop());
    ctx = stream = node = src = null;
    $("liveLevel").style.width = "0";
    running = false;
    $("liveBtn").textContent = "Start speaking";
  }
  function cleanup() {
    stopAudio();
    if (ws && ws.readyState <= 1) ws.close();
    ws = null;
  }

  document.addEventListener("DOMContentLoaded", () => {
    $("liveBtn")?.addEventListener("click", () => (running ? stop() : start()));
  });
  window.asrLive = { stop: () => { if (running) stop(); } };
})();
