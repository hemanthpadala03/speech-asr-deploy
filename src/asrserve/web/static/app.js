/* asrserve web UI: plain JavaScript, no build step. Talks to /api/*.
   Views: #/ (library), #/how, #/new, #/m/<id>[?t=seconds] (a meeting). */
(() => {
  "use strict";

  // ------------------------------------------------------------ helpers
  const $ = (id) => document.getElementById(id);
  const el = (tag, attrs = {}, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else if (k === "html") n.innerHTML = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else if (v !== false && v != null) n.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) if (kid != null && kid !== false) n.append(kid);
    return n;
  };
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const clock = (sec) => {
    const t = Math.max(0, Math.floor(sec || 0));
    const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
    const mm = String(m).padStart(2, "0"), ss = String(s).padStart(2, "0");
    return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
  };
  const parseClock = (c) => c.split(":").map(Number).reduce((acc, v) => acc * 60 + v, 0);
  const fmt = (n, d = 1) => (n == null || Number.isNaN(n) ? "n/a" : Number(n).toFixed(d));
  const day = (iso) => {
    try { return new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" }); }
    catch { return iso?.slice(0, 10) || ""; }
  };
  const reduceMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const last = (a) => a[a.length - 1];

  const state = {
    info: null,
    meetings: [],          // library rows (with refs)
    meeting: null,         // open meeting
    audio: {},             // meeting id -> object URL (this browser session only)
    history: [],
    cited: new Set(),
    activeSeg: null,
    loaded: {},
    busy: false,
  };

  // Each browser gets its own workspace, so visitors of a public demo only see their own meetings.
  // On your own machine (localhost) everything stays in the default workspace.
  const isLocal = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
  const workspace = isLocal ? "default" : (() => {
    let id = null;
    try { id = localStorage.getItem("asrserve.workspace"); } catch { /* storage blocked */ }
    if (!id || !/^[a-z0-9][a-z0-9-]{7,63}$/.test(id)) {
      id = (crypto.randomUUID ? crypto.randomUUID() : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`).toLowerCase();
      try { localStorage.setItem("asrserve.workspace", id); } catch { /* falls back to a per-tab workspace */ }
    }
    return id;
  })();
  const withWs = (url) => `${url}${url.includes("?") ? "&" : "?"}ws=${encodeURIComponent(workspace)}`;

  // MCP link for this browser's workspace (see src/asrserve/mcp_server.py).
  (() => {
    const input = document.getElementById("mcpUrl"), btn = document.getElementById("mcpCopy");
    if (!input || !btn) return;
    const url = `${location.origin}/mcp${workspace === "default" ? "" : `?ws=${encodeURIComponent(workspace)}`}`;
    input.value = url;
    btn.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(url); } catch { input.select(); document.execCommand?.("copy"); }
      btn.textContent = "Copied";
      setTimeout(() => { btn.textContent = "Copy link"; }, 1600);
    });
  })();

  async function api(path, opts = {}) {
    const res = await fetch(path, { ...opts, headers: { "X-Workspace": workspace, ...(opts.headers || {}) } });
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try { detail = (await res.json()).detail || detail; } catch { /* not JSON */ }
      throw new Error(detail);
    }
    return res.json();
  }

  // ------------------------------------------------------------ routing
  function route() {
    const h = location.hash || "#/";
    const m = h.match(/^#\/m\/([\w-]+)(?:\?t=([\d.]+))?/);
    if (m) return openMeetingById(m[1], m[2] ? Number(m[2]) : null);
    $("viewLive").hidden = true;
    if (h !== "#/live") window.asrLive?.stop();
    if (h === "#/live") {
      $("viewLibrary").hidden = true;
      $("viewMeeting").hidden = true;
      $("viewBench").hidden = true;
      $("viewLive").hidden = false;
      $("audio").pause();
      setNav("#/live");
      document.title = "Live transcription: asrserve";
      window.scrollTo(0, 0);
      return;
    }
    if (h === "#/benchmarks") {
      $("viewLibrary").hidden = true;
      $("viewMeeting").hidden = true;
      $("viewBench").hidden = false;
      $("audio").pause();
      setNav("#/benchmarks");
      document.title = "Benchmarks: asrserve";
      window.scrollTo(0, 0);
      window.asrBench?.show(api);
      return;
    }
    showLibrary();
    if (h === "#/how") $("how").scrollIntoView({ behavior: reduceMotion() ? "auto" : "smooth" });
    else window.scrollTo(0, 0);
    if (h === "#/new") $("pickBtn").focus();
  }
  function setNav(which) {
    document.querySelectorAll(".nav-link").forEach((a) => a.removeAttribute("aria-current"));
    if (which) document.querySelector(`.nav-link[href="${which}"]`)?.setAttribute("aria-current", "page");
  }

  // ------------------------------------------------------------ system info
  async function loadInfo() {
    try {
      const info = await api("/api/info");
      state.info = info;
      $("maxMb").textContent = info.max_upload_mb;
      const lim = info.limits || {};
      if (lim.max_audio_minutes && !$("dropHint").dataset.limit) {
        $("dropHint").dataset.limit = "1";
        $("dropHint").append(` Recordings up to ${lim.max_audio_minutes} minutes on this server.`);
      }
      renderModelPicker(info.asr);
      $("optSpeakersRow").hidden = !info.diarization?.available;
      const loaded = info.asr.models.filter((m) => m.loaded).map((m) => m.name);
      const retrieval = info.retrieval.mode === "hybrid"
        ? `<b>Hybrid retrieval</b>, BM25 + ${esc(info.retrieval.embedding_model.split("/").pop())}`
        : info.retrieval.mode === "loading" ? "Retrieval: loading the embedding model" : "<b>Keyword retrieval</b> (install the rag extra for hybrid)";
      $("stack").replaceChildren(
        el("span", { class: "status", html: `<b>Whisper</b> ${esc(info.asr.compute_type)} on ${esc(info.asr.device.toUpperCase())}${loaded.length ? `, loaded: ${loaded.map(esc).join(", ")}` : ""}` }),
        el("span", { class: "status" + (info.llm.configured ? "" : " warn"), html: info.llm.configured ? `<b>${esc(info.llm.model)}</b> via ${esc(info.llm.provider)}` : `LLM key missing: set ${esc(info.llm.provider.toUpperCase())}_API_KEY` }),
        el("span", { class: "status", html: retrieval }),
      );
      if (info.retrieval.mode === "loading") setTimeout(loadInfo, 5000);
    } catch (e) {
      $("stack").replaceChildren(el("span", { class: "status warn", text: `Server not reachable: ${e.message}` }));
    }
  }

  function renderModelPicker(asr) {
    const sel = $("optModel");
    let keep = sel.value;
    try { keep = keep || localStorage.getItem("asrserve.model"); } catch { /* storage blocked */ }
    sel.replaceChildren(...asr.models.map((m) => el("option", {
      value: m.name,
      text: `${m.name}${m.params ? ` (${m.params})` : ""}${m.name === asr.model ? ", default" : ""}`,
    })));
    sel.value = asr.models.some((m) => m.name === keep) ? keep : asr.model;
    const hint = () => {
      const m = asr.models.find((x) => x.name === sel.value) || {};
      const parts = [m.speed && `Speed: ${m.speed}`, m.accuracy && `Accuracy: ${m.accuracy}`];
      parts.push(m.loaded ? "Already in memory" : m.download_mb ? `First use downloads about ${m.download_mb} MB if it isn't on disk yet` : null);
      $("modelHint").textContent = parts.filter(Boolean).join(". ") + ".";
    };
    sel.onchange = () => { try { localStorage.setItem("asrserve.model", sel.value); } catch { /* storage blocked */ } hint(); };
    hint();
  }

  // ------------------------------------------------------------ library
  async function loadLibrary() {
    try { state.meetings = await api("/api/meetings"); } catch { state.meetings = []; }
    renderLibrary();
    loadUsage();
  }

  async function loadUsage() {
    let st;
    try { st = await api("/api/stats"); } catch { return; }
    const q = st.questions;
    if (!q.total && !st.transcription.uploads) { $("usage").hidden = true; return; }
    const n = (v) => (v == null ? "n/a" : Number(v).toLocaleString());
    const pct = (v) => (v == null ? "n/a" : `${Math.round(v * 100)}%`);
    const secs = (ms) => (ms == null ? "n/a" : `${(ms / 1000).toFixed(1)} s`);
    const saved = st.tokens.saved_by_cache + st.tokens.saved_by_small_talk_estimated;
    const cells = [
      ["Questions", n(q.total), `${n(q.agent)} by the agent, ${n(q.cache)} from cache, ${n(q.small_talk)} small talk`],
      ["Answered without the LLM", pct(st.served_without_llm), `cache hit rate ${pct(st.cache_hit_rate)}`],
      ["Tokens spent", n(st.tokens.used), st.tokens.per_agent_answer ? `about ${n(st.tokens.per_agent_answer)} per agent answer` : ""],
      ["Tokens saved", n(saved), `${n(st.tokens.saved_by_cache)} by the cache, about ${n(st.tokens.saved_by_small_talk_estimated)} by small talk`],
      ["Model calls", n(st.llm_calls.made), `${n(st.llm_calls.saved)} avoided`],
      ["Agent answer time", secs(st.latency_ms.agent_p50), `median; 95th percentile ${secs(st.latency_ms.agent_p95)}`],
      ["Time saved by the cache", secs(st.latency_ms.time_saved_by_cache), "waiting the cache took off users' hands"],
      ["Audio transcribed", `${st.transcription.audio_minutes} min`, st.transcription.avg_rtf ? `real-time factor ${st.transcription.avg_rtf}, ${st.transcription.silence_removed_minutes} min of silence skipped` : ""],
    ];
    $("usageGrid").replaceChildren(...cells.map(([k, v, sub]) => el("div", {}, el("dt", { text: k }), el("dd", {}, v, sub ? el("small", { text: sub }) : null))));
    $("usage").hidden = false;
  }

  function renderLibrary() {
    const list = $("meetingList");
    if (!state.meetings.length) {
      list.replaceChildren(el("li", { class: "empty", text: "No meetings yet. Upload or record one above, or open the sample series to try questions across two meetings." }));
      return;
    }
    list.replaceChildren(...state.meetings.map((m) => {
      const facts = [
        day(m.created_at), clock(m.duration), `${m.segments} segments`,
        m.speakers?.length ? m.speakers.join(", ") : "Speakers not labelled",
        m.model ? `Whisper ${m.model}` : m.source === "sample" ? "Typed sample" : null,
        m.questions ? `${m.questions} question${m.questions === 1 ? "" : "s"} asked` : null,
      ].filter(Boolean);
      const del = el("button", { class: "btn btn-ghost", type: "button", text: "Delete" });
      let armed = null;
      del.onclick = async () => {
        if (!armed) {
          del.textContent = "Click again to delete";
          armed = setTimeout(() => { armed = null; del.textContent = "Delete"; }, 3000);
          return;
        }
        clearTimeout(armed);
        try { await api(`/api/meetings/${m.id}`, { method: "DELETE" }); loadLibrary(); }
        catch (e) { del.textContent = `Couldn't delete: ${e.message}`; }
      };
      return el("li", { class: "meeting-row" },
        el("span", { class: "mref", text: m.ref }),
        el("div", {},
          el("h3", {}, el("a", { href: `#/m/${m.id}`, text: m.title })),
          el("p", { class: "facts" }, facts.map((f) => el("span", { text: f })))),
        el("div", { class: "row-actions" }, el("a", { class: "btn btn-outline", href: `#/m/${m.id}`, text: "Open" }), del));
    }));
    revealOnScroll([...list.children]);
  }

  function showLibrary() {
    $("viewLibrary").hidden = false;
    $("viewMeeting").hidden = true;
    $("viewBench").hidden = true;
    $("audio").pause();
    setNav(location.hash === "#/how" ? "#/how" : "#/");
    document.title = "asrserve: ask your meetings";
    loadLibrary();
  }

  // ------------------------------------------------------------ new meeting
  let timer = null;
  function showWorking(title, detail) {
    $("newPanel").hidden = true;
    $("startError").hidden = true;
    $("working").hidden = false;
    $("workingTitle").textContent = title;
    const t0 = performance.now();
    clearInterval(timer);
    const tick = () => { $("workingDetail").textContent = `${detail} ${Math.round((performance.now() - t0) / 1000)} s so far.`; };
    tick();
    timer = setInterval(tick, 500);
  }
  function stopWorking(error) {
    clearInterval(timer);
    $("working").hidden = true;
    $("newPanel").hidden = false;
    if (error) { $("startError").textContent = error; $("startError").hidden = false; }
  }

  async function transcribe(blob, filename, source) {
    if (location.hash.startsWith("#/m/")) location.hash = "#/";
    const max = (state.info?.max_upload_mb || 25) * 1048576;
    if (blob.size > max) return stopWorking(`That file is ${(blob.size / 1048576).toFixed(1)} MB. The limit is ${state.info.max_upload_mb} MB.`);
    const model = $("optModel").value;
    const info = state.info?.asr.models.find((m) => m.name === model);
    const mode = $("optMode").value === "0" ? "sequential decoding" : "batched decoding";
    const first = info && !info.loaded ? ` Loading ${model} into memory first.` : "";
    window.scrollTo({ top: 0, behavior: reduceMotion() ? "auto" : "smooth" });
    showWorking(`Transcribing ${filename}`, `Whisper ${model} on the CPU with ${mode}.${first}`);
    const form = new FormData();
    form.append("file", blob, filename);
    form.append("source", source);
    form.append("vad", $("optVad").checked);
    form.append("batch_size", $("optMode").value);
    form.append("beam_size", $("optBeam").value);
    if (model) form.append("model", model);
    if (!$("optSpeakersRow").hidden) form.append("speakers", $("optSpeakers").value);
    try {
      const meeting = await api("/api/meetings", { method: "POST", body: form });
      stopWorking();
      state.audio[meeting.id] = URL.createObjectURL(blob);
      state.pending = meeting;
      location.hash = `#/m/${meeting.id}`;
      loadInfo();
    } catch (e) {
      stopWorking(`Transcription failed: ${e.message}`);
    }
  }

  function bindNew() {
    $("pickBtn").onclick = () => $("fileInput").click();
    $("fileInput").onchange = (e) => {
      const f = e.target.files[0];
      if (f) transcribe(f, f.name, "upload");
      e.target.value = "";
    };
    $("sampleBtn").onclick = async () => {
      showWorking("Opening the sample series", "Two typed meetings, a kickoff and a check-in a week later.");
      try {
        const m = await api("/api/meetings/sample", { method: "POST" });
        stopWorking();
        state.pending = m;
        location.hash = `#/m/${m.id}`;
      } catch (e) { stopWorking(e.message); }
    };

    // drop anywhere
    let depth = 0;
    const overlay = $("dropOverlay");
    const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
    window.addEventListener("dragenter", (e) => { if (!hasFiles(e)) return; e.preventDefault(); depth++; overlay.hidden = false; });
    window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
    window.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) overlay.hidden = true; });
    window.addEventListener("drop", (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault(); depth = 0; overlay.hidden = true;
      const f = e.dataTransfer.files[0];
      if (f) transcribe(f, f.name, "upload");
    });

    // microphone
    let rec = null, chunks = [], recStart = 0, recTimer = null;
    $("recBtn").onclick = async () => {
      if (rec && rec.state === "recording") { rec.stop(); return; }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        rec = new MediaRecorder(stream);
        chunks = [];
        rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
        rec.onstop = () => {
          stream.getTracks().forEach((t) => t.stop());
          clearInterval(recTimer);
          $("recBtn").classList.remove("recording");
          $("recLabel").textContent = "Record";
          const type = rec.mimeType || "audio/webm";
          transcribe(new Blob(chunks, { type }), `recording.${type.includes("mp4") ? "mp4" : "webm"}`, "recording");
        };
        rec.start();
        recStart = performance.now();
        $("recBtn").classList.add("recording");
        recTimer = setInterval(() => { $("recLabel").textContent = `Stop (${clock((performance.now() - recStart) / 1000)})`; }, 250);
      } catch (e) {
        stopWorking(`The microphone isn't available: ${e.message}. Allow microphone access in the browser and try again.`);
      }
    };
  }

  // ------------------------------------------------------------ meeting view
  async function openMeetingById(id, seekTo) {
    let m = state.pending?.id === id ? state.pending : null;
    state.pending = null;
    try {
      const [meeting, list] = await Promise.all([m || api(`/api/meetings/${id}`), api("/api/meetings")]);
      m = meeting;
      state.meetings = list; // refs (M1, M2...) and "earlier meetings" depend on the full list
    } catch (e) {
      showLibrary();
      stopWorking(`Couldn't open that meeting: ${e.message}`);
      return;
    }
    openMeeting(m);
    if (seekTo != null) setTimeout(() => seek(seekTo, { play: false }), 50);
  }

  const refOf = (id) => state.meetings.find((x) => x.id === id)?.ref;

  function openMeeting(m) {
    if (!state.audio[m.id] && m.audio) state.audio[m.id] = withWs(`/api/meetings/${m.id}/audio`);
    const audioUrl = state.audio[m.id] || null;
    Object.assign(state, { meeting: m, history: [], cited: new Set(), activeSeg: null, loaded: {} });
    $("viewLibrary").hidden = true;
    $("viewBench").hidden = true;
    $("viewMeeting").hidden = false;
    setNav(null);
    window.scrollTo(0, 0);
    document.title = `${m.title}: asrserve`;

    $("mRef").textContent = refOf(m.id) || "";
    $("mRef").hidden = !refOf(m.id);
    $("mTitle").textContent = m.title;
    const meta = [
      day(m.created_at),
      clock(m.duration || last(m.segments)?.end),
      `${m.segments.length} segments`,
      m.speaker_stats?.length ? `Talk time: ${m.speaker_stats.map((v) => `${v.speaker} ${Math.round(v.share * 100)}%`).join(", ")}`
        : m.speakers?.length ? `Speakers: ${m.speakers.join(", ")}` : "Speakers not labelled",
      m.performance?.model ? `Whisper ${m.performance.model}` : null,
      m.source === "sample" ? "Typed sample, no audio" : !audioUrl ? "No recording stored for this meeting" : null,
    ].filter(Boolean);
    $("mMeta").replaceChildren(...meta.map((t) => el("span", { text: t })));
    $("dlSrt").href = withWs(`/api/meetings/${m.id}/export.srt`);
    $("dlJson").href = withWs(`/api/meetings/${m.id}/export.json`);

    const audio = $("audio");
    audio.pause();
    if (audioUrl) { audio.src = audioUrl; $("playBtn").disabled = false; $("playBtn").title = ""; }
    else { audio.removeAttribute("src"); audio.load(); $("playBtn").disabled = true; $("playBtn").title = "No recording stored for this meeting"; }

    $("filter").value = "";
    renderMap(true);
    renderLines();
    renderPerf();
    renderRaw();
    renderChat();
    renderSuggestions();
    selectTab("ask");
    setPlayhead(0);
  }

  const duration = () => state.meeting.duration || last(state.meeting.segments)?.end || 1;
  const earlierMeetings = () => state.meetings.filter((x) => x.id !== state.meeting.id && x.created_at < state.meeting.created_at);

  // speech map
  function renderMap(animate = false) {
    const m = state.meeting, D = duration();
    const track = $("track");
    const w = track.clientWidth || 1000;
    track.style.setProperty("--track-w", `${w}px`);
    const blocks = $("blocks");
    blocks.classList.toggle("animate", Boolean(animate));
    blocks.replaceChildren(...m.segments.map((s, i) => el("div", {
      class: "block" + (s.avg_logprob != null && s.avg_logprob < -0.8 ? " low" : ""),
      "data-id": s.id,
      style: `left:${(s.start / D) * 100}%;width:${Math.max(((s.end - s.start) / D) * 100, 0.25)}%;--bx:${-(s.start / D) * w}px;--i:${Math.min(i, 60)}`,
    })));
    const steps = [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800];
    const step = steps.find((st) => D / st <= 8) || 3600;
    const ticks = [];
    for (let t = 0; t <= D - step * 0.3; t += step) ticks.push(el("span", { style: `left:${(t / D) * 100}%`, text: clock(t) }));
    $("ticks").replaceChildren(...ticks);
    track.setAttribute("aria-valuemax", Math.round(D));
    renderPins();
  }
  window.addEventListener("resize", () => { if (state.meeting && !$("viewMeeting").hidden) renderMap(); });

  function renderPins() {
    const D = duration();
    $("pins").replaceChildren(...[...state.cited].map((t) => el("div", {
      class: "pin", style: `left:${(t / D) * 100}%`, title: `Cited at ${clock(t)}`,
      onclick: (e) => { e.stopPropagation(); seek(t); },
    })));
    document.querySelectorAll(".line").forEach((li) => {
      const s = state.meeting.segments[+li.dataset.i];
      li.classList.toggle("cited", [...state.cited].some((t) => t >= s.start && t < Math.max(s.end, s.start + 0.5)));
    });
  }

  function timeFromEvent(e) {
    const r = $("track").getBoundingClientRect();
    return Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1) * duration();
  }

  function bindMap() {
    const track = $("track"), tip = $("hoverTip");
    track.addEventListener("click", (e) => seek(timeFromEvent(e)));
    track.addEventListener("mousemove", (e) => {
      const t = timeFromEvent(e), seg = segmentAt(t);
      tip.hidden = false;
      tip.style.left = `${(t / duration()) * 100}%`;
      tip.textContent = seg ? `${clock(seg.start)}  ${seg.speaker ? seg.speaker + ": " : ""}${seg.text.slice(0, 110)}${seg.text.length > 110 ? "…" : ""}` : `${clock(t)}  silence`;
    });
    track.addEventListener("mouseleave", () => { tip.hidden = true; });
    track.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") { seek(currentTime() + 5); e.preventDefault(); }
      if (e.key === "ArrowLeft") { seek(currentTime() - 5); e.preventDefault(); }
      if (e.key === " ") { togglePlay(); e.preventDefault(); }
    });
    const audio = $("audio");
    $("playBtn").onclick = togglePlay;
    audio.addEventListener("timeupdate", () => { setPlayhead(audio.currentTime); highlight(segmentAt(audio.currentTime), false); });
    audio.addEventListener("play", () => $("playBtn").classList.add("playing"));
    audio.addEventListener("pause", () => $("playBtn").classList.remove("playing"));
  }

  let manualTime = 0;
  const hasAudio = () => Boolean(state.audio[state.meeting?.id]);
  const currentTime = () => (hasAudio() ? $("audio").currentTime : manualTime);
  function togglePlay() { if (hasAudio()) { const a = $("audio"); a.paused ? a.play() : a.pause(); } }
  function setPlayhead(t) {
    $("playhead").style.left = `${(t / duration()) * 100}%`;
    $("clock").textContent = `${clock(t)} / ${clock(duration())}`;
    $("track").setAttribute("aria-valuenow", Math.round(t));
  }
  const segmentAt = (t) => state.meeting.segments.find((s) => t >= s.start && t < s.end) || null;
  function nearest(t) {
    let best = null, d = Infinity;
    for (const s of state.meeting.segments) {
      const dd = Math.min(Math.abs(s.start - t), Math.abs(s.end - t));
      if (dd < d) { d = dd; best = s; }
    }
    return best;
  }
  function seek(t, { play = true } = {}) {
    t = Math.min(Math.max(t, 0), duration());
    manualTime = t;
    if (hasAudio()) {
      const a = $("audio");
      a.currentTime = t;
      if (play) a.play().catch(() => {});
    }
    setPlayhead(t);
    highlight(segmentAt(t) || nearest(t), true);
  }
  function highlight(seg, scroll) {
    if (!seg) return;
    if (state.activeSeg !== seg.id) {
      state.activeSeg = seg.id;
      document.querySelectorAll(".line.active, .block.active").forEach((n) => n.classList.remove("active"));
      document.querySelector(`.block[data-id="${seg.id}"]`)?.classList.add("active");
      document.querySelector(`.line[data-i="${seg.id}"]`)?.classList.add("active");
    }
    const li = document.querySelector(`.line[data-i="${seg.id}"]`);
    if (li && (scroll || !isVisible(li))) li.scrollIntoView({ block: "nearest", behavior: reduceMotion() ? "auto" : "smooth" });
  }
  function isVisible(node) {
    const box = $("lines").getBoundingClientRect(), r = node.getBoundingClientRect();
    return r.top >= box.top && r.bottom <= box.bottom;
  }

  // transcript
  function renderLines(filter = "") {
    const q = filter.trim().toLowerCase();
    const items = [];
    for (const s of state.meeting.segments) {
      if (q && !(s.text + " " + (s.speaker || "")).toLowerCase().includes(q)) continue;
      let txt = esc(s.text);
      if (q) txt = txt.replace(new RegExp(esc(q).replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi"), (x) => `<mark>${x}</mark>`);
      const low = s.avg_logprob != null && s.avg_logprob < -0.8;
      items.push(el("li", {
        class: "line" + (low ? " low" : "") + (state.activeSeg === s.id ? " active" : ""),
        "data-i": s.id,
        title: low ? `Whisper was unsure here (avg_logprob ${s.avg_logprob})` : null,
        onclick: () => seek(s.start),
      },
        el("span", { class: "t", text: clock(s.start) }),
        el("span", { html: (s.speaker ? `<span class="who">${esc(s.speaker)}</span>` : "") + `<span class="txt">${txt}</span>` })));
    }
    $("lines").replaceChildren(...(items.length ? items : [el("li", { class: "empty", style: "padding:20px", text: q ? "No lines match this filter." : "Whisper found no speech in this recording." })]));
    renderPins();
  }

  // ------------------------------------------------------------ text rendering
  function inline(s) {
    return s
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/[\[【]([^\[\]【】]{4,60})[\]】]/g, (whole, inner) => {
        const re = /(?:\b(M\d+)\s*[,:]?\s+)?\b(\d{1,2}:\d{2}(?::\d{2})?)\b/g;
        let ref = null, out = "", m;
        while ((m = re.exec(inner))) {
          ref = m[1] || ref;
          out += `<button type="button" class="cite${ref ? " other" : ""}" data-t="${parseClock(m[2])}" data-ref="${ref || ""}">${ref ? ref + " " : ""}${m[2]}</button>`;
        }
        return out || whole;
      });
  }
  function renderMarkdown(text) {
    const lines = esc(text).split(/\r?\n/);
    let html = "", list = null, table = null;
    const closeList = () => { if (list) { html += `</${list}>`; list = null; } };
    const closeTable = () => { if (table) { html += "</tbody></table>"; table = null; } };
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      let m;
      // a blank line inside a table (models sometimes add one) doesn't end it
      if (!line && table && (lines[i + 1] || "").trim().startsWith("|")) continue;
      if (line.startsWith("|") && line.indexOf("|", 1) > 0) {
        closeList();
        // rows may lack the closing pipe, e.g. "| a | b | [03:32]"
        const cells = line.replace(/^\|/, "").replace(/\|\s*$/, "").split("|").map((c) => c.trim());
        if (cells.every((c) => /^:?-{2,}:?$/.test(c))) continue; // separator row
        if (!table) { html += `<table><thead><tr>${cells.map((c) => `<th>${inline(c)}</th>`).join("")}</tr></thead><tbody>`; table = true; }
        else html += `<tr>${cells.map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`;
        continue;
      }
      closeTable();
      if ((m = line.match(/^[-*•]\s+(.*)/))) { if (list !== "ul") { closeList(); html += "<ul>"; list = "ul"; } html += `<li>${inline(m[1])}</li>`; }
      else if ((m = line.match(/^\d+[.)]\s+(.*)/))) { if (list !== "ol") { closeList(); html += "<ol>"; list = "ol"; } html += `<li>${inline(m[1])}</li>`; }
      else if (!line) closeList();
      else if ((m = line.match(/^#{1,4}\s+(.*)/))) { closeList(); html += `<p><strong>${inline(m[1])}</strong></p>`; }
      else { closeList(); html += `<p>${inline(line)}</p>`; }
    }
    closeList(); closeTable();
    return html;
  }
  function wireCitations(root, citations = []) {
    const key = (ref, t) => `${ref || ""}|${t}`;
    const info = new Map(citations.map((c) => [key(c.ref, c.seconds), c]));
    root.querySelectorAll(".cite").forEach((b) => {
      const t = +b.dataset.t, ref = b.dataset.ref || null;
      const c = info.get(key(ref, t));
      if (c && c.valid === false) {
        b.classList.add("bad");
        b.title = "This timestamp doesn't match any line in that transcript";
        return;
      }
      if (ref && c?.meeting_id && c.meeting_id !== state.meeting.id) {
        b.title = `${c.meeting_title || ref}: "${(c.text || "").slice(0, 120)}" Click to open that meeting.`;
        b.onclick = () => { location.hash = `#/m/${c.meeting_id}?t=${t}`; };
        return;
      }
      b.title = c?.text ? `"${c.text.slice(0, 140)}"` : `Jump to ${clock(t)}`;
      b.onclick = () => { seek(t); b.classList.remove("flash"); void b.offsetWidth; b.classList.add("flash"); };
      state.cited.add(t);
    });
    renderPins();
  }

  // ------------------------------------------------------------ ask
  function renderSuggestions() {
    const sample = state.meeting.source === "sample";
    const earlier = earlierMeetings();
    let qs = sample
      ? ["What constraints did the client set?", "What changed in the baseline, and why?", "Draft a follow-up email to James"]
      : ["What was this meeting about?", "List the action items with owners", "What was decided?", "Draft a short follow-up email"];
    if (earlier.length) qs = [sample ? "Did James send the cost data he promised?" : "What changed since the previous meeting?", ...qs];
    $("suggest").replaceChildren(...qs.map((q) => el("button", { type: "button", text: q, onclick: () => ask(q) })));

    const box = $("followup");
    if (earlier.length) {
      const refs = earlier.map((x) => x.ref).reverse().join(", ");
      box.replaceChildren(
        el("span", { text: `${earlier.length === 1 ? "An earlier meeting is" : "Earlier meetings are"} on record (${refs}). The agent can check what got done since.` }),
        el("button", { class: "btn btn-primary", type: "button", text: "Check follow-ups", onclick: () => ask("Go through the action items from the earlier meetings and tell me, for each one, whether it was done, partly done, still open or not mentioned, based on this meeting. Answer as a table with columns: item, owner, status, evidence.") }));
      box.hidden = false;
    } else box.hidden = true;
  }

  function renderChat() {
    const chat = $("chat");
    chat.replaceChildren();
    const qa = state.meeting.qa || [];
    if (!qa.length) {
      chat.append(el("div", { class: "chat-empty" },
        el("h3", { text: "Ask anything about this meeting." }),
        el("p", { text: "The agent searches the transcript, can look at earlier meetings, reads exact time ranges and the action items, and cites timestamps you can click to check." })));
      return;
    }
    for (const turn of qa.slice(-20)) {
      chat.append(el("div", { class: "q", text: turn.question }));
      const box = el("div", { class: "a" });
      const body = el("div", { class: "body", html: renderMarkdown(turn.text || "") });
      box.append(body, el("p", { class: "trace", text: traceSummary(turn) + (turn.asked_at ? `. Asked ${day(turn.asked_at)}` : "") }));
      chat.append(box);
      wireCitations(body, turn.citations || []);
      state.history.push({ role: "user", content: turn.question }, { role: "assistant", content: turn.text || "" });
    }
    chat.scrollTop = chat.scrollHeight;
  }

  function traceSummary(a) {
    if (a.route === "small_talk") return "Instant reply, no model call";
    if (a.route === "cache") {
      return `From the answer cache, no model call${a.saved_tokens ? `, saved ${a.saved_tokens} tokens` : ""}${a.cached_at ? `. First answered ${day(a.cached_at)}` : ""}`;
    }
    const cites = a.citations || [];
    const grounded = cites.length ? `${cites.filter((c) => c.valid).length}/${cites.length} citations match the transcript` : "no citations";
    const parts = [
      `${a.tool_calls ?? 0} tool call${a.tool_calls === 1 ? "" : "s"}`,
      `${a.llm_calls ?? 0} model call${a.llm_calls === 1 ? "" : "s"}`,
      a.latency_ms != null ? `${(a.latency_ms / 1000).toFixed(1)} s` : null,
      grounded,
      a.input_tokens != null ? `${a.input_tokens + a.output_tokens} tokens` : null,
      a.retries ? `${a.retries} malformed tool call${a.retries === 1 ? "" : "s"} retried` : null,
    ];
    return parts.filter(Boolean).join(", ");
  }

  async function ask(question, { fresh = false } = {}) {
    question = question.trim();
    if (!question || state.busy) return;
    state.busy = true;
    $("askBtn").disabled = true;
    $("askInput").value = "";
    selectTab("ask");
    const chat = $("chat");
    chat.querySelector(".chat-empty")?.remove();
    chat.append(el("div", { class: "q", text: question }));
    const steps = el("ol");
    const status = el("div", { class: "live" }, el("span", { class: "eq" }, el("i"), el("i"), el("i"), el("i")), el("span", { text: "Thinking" }));
    const box = el("div", { class: "a" }, status);
    chat.append(box);
    chat.scrollTop = chat.scrollHeight;
    let answer = null, error = null;

    try {
      const res = await fetch(`/api/meetings/${state.meeting.id}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Workspace": workspace },
        body: JSON.stringify({ question, history: state.history.slice(-6), fresh }),
      });
      if (!res.ok) {
        let detail = `${res.status} ${res.statusText}`;
        try { detail = (await res.json()).detail || detail; } catch { /* not JSON */ }
        throw new Error(detail);
      }
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line) continue;
          const ev = JSON.parse(line);
          if (ev.type === "thinking") status.lastChild.textContent = ev.step === 1 ? "Thinking" : `Step ${ev.step}: reading the results`;
          else if (ev.type === "tool_call") {
            status.lastChild.textContent = `${ev.label}…`;
            steps.append(el("li", {}, el("span", { class: "tool", text: ev.label }), " ", el("span", { text: describeArgs(ev.name, ev.args) })));
          } else if (ev.type === "tool_result") {
            const li = [...steps.children].reverse().find((n) => !n.classList.contains("ok") && !n.classList.contains("fail"));
            if (li) {
              li.classList.add(ev.ok ? "ok" : "fail");
              li.append(el("div", { text: `${ev.preview}, ${ev.ms} ms (the model took ${(ev.llm_ms / 1000).toFixed(1)} s to decide)` }),
                el("details", {}, el("summary", { text: "Tool output" }), el("pre", { text: JSON.stringify(ev.result, null, 2) })));
            }
          } else if (ev.type === "answer") answer = ev;
          else if (ev.type === "error") error = ev.message;
          chat.scrollTop = chat.scrollHeight;
        }
      }
    } catch (e) { error = e.message; }

    status.remove();
    if (answer) {
      const body = el("div", { class: "body", html: renderMarkdown(answer.text) });
      box.append(body);
      wireCitations(body, answer.citations);
      if (answer.route === "agent") {
        box.append(el("details", { class: "trace" }, el("summary", { text: traceSummary(answer) }), steps.children.length ? steps : el("p", { text: "Answered without tools." })));
      } else {
        const line = el("p", { class: "trace", text: traceSummary(answer) });
        if (answer.route === "cache") line.append(" ", el("button", { type: "button", class: "btn-link btn", style: "height:auto;padding:0 4px", text: "Ask again", onclick: () => ask(question, { fresh: true }) }));
        box.append(line);
      }
      if (answer.route !== "small_talk") state.history.push({ role: "user", content: question }, { role: "assistant", content: answer.text });
      state.meeting.qa = [...(state.meeting.qa || []), { question, ...answer }];
      if (answer.tool_calls) refreshMeeting();
      if (answer.route !== "agent") state.meeting.qa.pop(); // only agent answers are stored server-side
    } else {
      box.append(el("p", { class: "error", text: error || "The agent didn't return an answer." }));
      if (steps.children.length) box.append(el("details", { class: "trace" }, el("summary", { text: "Steps before it stopped" }), steps));
    }
    chat.scrollTop = chat.scrollHeight;
    state.busy = false;
    $("askBtn").disabled = false;
    $("askInput").focus();
  }

  function describeArgs(name, a) {
    const where = a.meeting && a.meeting !== "current" ? ` in ${a.meeting}` : "";
    if (name === "search_transcript") return `"${a.query}"${where}`;
    if (name === "read_transcript") return `${a.start} to ${a.end}${where}`;
    if (name === "get_action_items" || name === "get_summary") return where ? where.trim() : "";
    if (name === "save_follow_up_draft") return a.subject ? `"${a.subject}"` : "";
    return "";
  }

  async function refreshMeeting() {
    try {
      const m = await api(`/api/meetings/${state.meeting.id}`);
      Object.assign(state.meeting, { drafts: m.drafts, summary: m.summary, action_items: m.action_items });
      if (state.loaded.actions) renderActions();
      if (state.loaded.summary && m.summary) renderSummary(m.summary);
    } catch { /* not critical */ }
  }

  // ------------------------------------------------------------ summary / actions
  async function loadSummary() {
    if (state.meeting.summary) return renderSummary(state.meeting.summary);
    $("summaryBody").replaceChildren(el("p", { class: "loading", text: "Writing the summary with the LLM…" }));
    try {
      const r = await api(`/api/meetings/${state.meeting.id}/summary`, { method: "POST" });
      state.meeting.summary = r.summary;
      renderSummary(r.summary);
    } catch (e) { $("summaryBody").replaceChildren(el("p", { class: "error", text: e.message })); }
  }
  function renderSummary(text) {
    const box = $("summaryBody");
    box.innerHTML = renderMarkdown(text);
    wireCitations(box);
  }

  async function loadActions() {
    if (state.meeting.action_items) return renderActions();
    $("actionsBody").replaceChildren(el("p", { class: "loading", text: "Extracting action items with the LLM…" }));
    try {
      const r = await api(`/api/meetings/${state.meeting.id}/action-items`, { method: "POST" });
      state.meeting.action_items = r.action_items;
      renderActions();
    } catch (e) { $("actionsBody").replaceChildren(el("p", { class: "error", text: e.message })); }
  }
  function renderActions() {
    const items = state.meeting.action_items || [];
    $("actionsBody").replaceChildren(items.length
      ? el("table", { class: "items" },
          el("thead", {}, el("tr", {}, ["Task", "Owner", "Due", "Agreed at", "Confidence"].map((h) => el("th", { text: h })))),
          el("tbody", {}, items.map((it) => {
            const at = it.timestamp ? el("button", { type: "button", class: "cite", text: String(it.timestamp).replace(/[[\]]/g, ""), onclick: () => seek(parseClock(String(it.timestamp).replace(/[[\]]/g, ""))) }) : "Not stated";
            return el("tr", {},
              el("td", { text: it.task }), el("td", { text: it.owner }), el("td", { text: it.due || "Not set" }),
              el("td", {}, at),
              el("td", {}, el("span", { class: "badge" + (it.confidence === "low" ? " low" : ""), text: it.confidence })));
          })))
      : el("p", { class: "muted", text: "No action items were found in this meeting." }));
    const drafts = state.meeting.drafts || [];
    $("draftsBody").replaceChildren(
      el("h3", { class: "section-sub", text: "Follow-up drafts" }),
      drafts.length
        ? el("div", {}, drafts.map((d) => el("div", { class: "draft" },
            el("h4", { text: d.subject }),
            el("p", { class: "muted small", text: `To: ${d.to || "not set"}. Saved by the agent, not sent.` }),
            el("pre", { text: d.body }))))
        : el("p", { class: "muted small", text: "None yet. Ask the agent to draft a follow-up email and it appears here." }));
  }

  // ------------------------------------------------------------ performance / raw
  function renderPerf() {
    const p = state.meeting.performance || {};
    const box = $("perfBody");
    if (p.asr_seconds == null) {
      box.replaceChildren(el("p", { class: "muted", text: p.note || "No timing data for this meeting." }));
      return;
    }
    const D = p.duration || duration();
    const max = Math.max(D, p.asr_seconds);
    const bar = (label, v, cls = "") => el("div", { class: "bar-row" },
      el("span", { text: label }),
      el("span", { class: `bar ${cls}` }, el("i", { style: `width:${(v / max) * 100}%` })),
      el("span", { text: `${fmt(v)} s` }));
    const rows = [
      ["Whisper model", `${p.model}, ${p.compute_type} on ${String(p.device).toUpperCase()}`],
      ["Decoding", p.batch_size > 0 ? `Batched, ${p.batch_size} chunks at a time` : "Sequential, one 30 s window at a time"],
      ["Beam size", p.beam_size],
      ["Silence skipping", p.vad_filter ? "On (voice activity detection, pauses over 0.5 s)" : "Off"],
      ["Audio length", `${fmt(D)} s`],
      ["Speech after skipping silence", `${fmt(p.duration_after_vad)} s (${fmt(p.silence_removed)} s removed)`],
      ["Transcription time", `${fmt(p.asr_seconds, 2)} s`],
      ...(p.model_load_seconds ? [["Model load (first use)", `${fmt(p.model_load_seconds)} s, not counted above`]] : []),
      ["Real-time factor", `${fmt(p.rtf, 3)}, so ${fmt(1 / p.rtf)}× faster than real time`],
      ["Language", `${state.meeting.language} (${Math.round((p.language_probability || 0) * 100)}% sure)`],
      ["Segments", state.meeting.segments.length],
    ];
    if (p.diarization) {
      const d = p.diarization;
      rows.push(["Speaker labels", `${d.speakers_found} speaker${d.speakers_found === 1 ? "" : "s"} ${d.speakers_given ? "(number given)" : "detected"}, ${d.embedding} voice embeddings`]);
      rows.push(["Diarization time", `${fmt(d.seconds, 2)} s, real-time factor ${fmt(d.rtf, 3)}`]);
    }
    if (p.summary_llm) rows.push(["Summary LLM", `${p.summary_llm.model}, ${p.summary_llm.input_tokens} in / ${p.summary_llm.output_tokens} out tokens`]);
    box.replaceChildren(
      el("div", { class: "bars" }, bar("Audio", D), bar("Speech decoded", p.duration_after_vad ?? D), bar("Processing", p.asr_seconds, "asr")),
      el("dl", { class: "perf" }, rows.flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: String(v) })])));
  }

  function renderRaw() {
    const m = state.meeting;
    const raw = {
      language: m.language,
      duration: m.duration,
      segments: m.segments.map(({ start, end, text, avg_logprob, no_speech_prob, speaker }) =>
        speaker ? { start, end, speaker, text } : { start, end, text, avg_logprob, no_speech_prob }),
    };
    $("rawBody").innerHTML = esc(JSON.stringify(raw, null, 2))
      .replace(/(&quot;[^&]*?&quot;)(\s*:)/g, '<span class="k">$1</span>$2')
      .replace(/:\s(&quot;.*?&quot;)/g, ': <span class="s">$1</span>')
      .replace(/:\s(-?\d+\.?\d*)/g, ': <span class="n">$1</span>');
  }

  // ------------------------------------------------------------ tabs + boot
  function selectTab(name) {
    document.querySelectorAll(".tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.tab === name)));
    document.querySelectorAll(".tabpane").forEach((p) => { p.hidden = p.dataset.pane !== name; });
    if (name === "summary" && !state.loaded.summary) { state.loaded.summary = true; loadSummary(); }
    if (name === "actions" && !state.loaded.actions) { state.loaded.actions = true; loadActions(); }
  }

  const observer = "IntersectionObserver" in window
    ? new IntersectionObserver((entries) => entries.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); observer.unobserve(e.target); } }), { threshold: 0.12 })
    : null;
  function revealOnScroll(nodes) {
    nodes.forEach((n, i) => {
      if (!observer) return;
      n.classList.add("reveal-on-scroll");
      n.style.setProperty("--i", i % 8);
      observer.observe(n);
    });
  }

  function boot() {
    revealOnScroll([...document.querySelectorAll(".pillars li, #how .section-title, #libTitle, .section-lede")]);
    bindNew();
    bindMap();
    document.querySelectorAll(".tab").forEach((t) => { t.onclick = () => selectTab(t.dataset.tab); });
    $("filter").addEventListener("input", (e) => renderLines(e.target.value));
    $("askForm").addEventListener("submit", (e) => { e.preventDefault(); ask($("askInput").value); });
    $("askInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask($("askInput").value); }
    });
    window.addEventListener("hashchange", route);
    loadInfo();
    route();
  }
  boot();
})();
