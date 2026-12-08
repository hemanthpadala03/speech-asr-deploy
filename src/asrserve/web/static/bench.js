/* Benchmarks page: reads /static/benchmarks.json (written by scripts/benchmark_suite.py)
   and /api/stats (live usage), and draws the charts with Chart.js. */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  // before / after / third: the same validated colours as the README charts (scripts/benchmark_suite.py)
  const C = { before: "#e8833a", after: "#0b8f6c", third: "#6a4ce2", jade: "#0b7a5f", mint: "#9ad7c2", ink: "#26302c", muted: "#5d6863" };
  const charts = {};
  let chartLib = null;

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const pct = (v, d = 0) => (v == null ? "n/a" : `${(v * 100).toFixed(d)}%`);
  const num = (v, d = 1) => (v == null ? "n/a" : Number(v).toFixed(d));
  const signed = (v) => (v == null ? "n/a" : `${v > 0 ? "+" : ""}${Number(v).toFixed(0)}%`);

  function loadChartLib() {
    if (window.Chart) return Promise.resolve(window.Chart);
    if (chartLib) return chartLib;
    chartLib = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = "https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js";
      s.onload = () => resolve(window.Chart);
      s.onerror = () => reject(new Error("Chart.js didn't load"));
      document.head.append(s);
    });
    return chartLib;
  }

  function draw(id, config) {
    charts[id]?.destroy();
    const Chart = window.Chart;
    Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    Chart.defaults.color = C.muted;
    charts[id] = new Chart($(id), {
      ...config,
      options: {
        responsive: true, maintainAspectRatio: false,
        animation: matchMedia("(prefers-reduced-motion: reduce)").matches ? false : { duration: 600 },
        plugins: { legend: { position: "bottom", labels: { boxWidth: 12 } }, ...(config.options?.plugins || {}) },
        ...config.options,
      },
    });
  }
  const show = (id) => { $(id).hidden = false; };

  // ------------------------------------------------------------ headline table
  function headlineRow(h) {
    let before = "", after = "", change = "";
    const deltaTag = (v, betterWhenLower = true) => {
      if (v == null) return "";
      const good = betterWhenLower ? v < 0 : v > 0;
      return `<span class="delta${good ? "" : " worse"}">${signed(v)}</span>`;
    };
    switch (h.area) {
      case "Quantization (Whisper)":
        before = `float32, WER ${pct(h.wer_before, 1)}`; after = `int8, WER ${pct(h.wer_after, 1)}`;
        change = `${deltaTag(h.speed_change_pct)} time ${h.memory_change_pct != null ? `${deltaTag(h.memory_change_pct)} memory` : ""}`; break;
      case "Model choice":
        before = `base, WER ${pct(h.wer_before, 1)}`; after = `small, WER ${pct(h.wer_after, 1)}`;
        change = `${deltaTag(h.wer_change_pct)} errors ${deltaTag(h.speed_change_pct)} time`; break;
      case "Decoding pipeline":
        before = `RTF ${h.rtf_before}`; after = `RTF ${h.rtf_after}, ${pct(h.agreement_with_baseline)} same words`;
        change = `${deltaTag(h.speed_change_pct)} time`; break;
      case "GPU":
        change = `${deltaTag(h.speed_change_pct)} time`; break;
      case "Retrieval":
        before = `MRR ${num(h.mrr_before, 2)}, recall@1 ${pct(h.recall1_before)}`; after = `MRR ${num(h.mrr_after, 2)}, recall@1 ${pct(h.recall1_after)}`;
        change = `<span class="delta">${h.mrr_after >= h.mrr_before ? "+" : ""}${num(h.mrr_after - h.mrr_before, 2)} MRR</span>`; break;
      case "Agent":
        before = `RAG: ${pct(h.correct_before)} correct, ${pct(h.cross_correct_before)} cross-meeting`;
        after = `Agent: ${pct(h.correct_after)} correct, ${pct(h.cross_correct_after)} cross-meeting`;
        change = `<span class="delta${h.correct_after >= h.correct_before ? "" : " worse"}">${h.correct_after >= h.correct_before ? "+" : ""}${Math.round((h.correct_after - h.correct_before) * 100)} pts</span>`; break;
      case "Quantization (LLM)":
        before = `16-bit, accuracy ${pct(h.accuracy_before)}`; after = `4-bit, accuracy ${pct(h.accuracy_after)}`;
        change = `${deltaTag(h.size_change_pct)} size ${deltaTag(h.tokens_per_s_change_pct, false)} tokens/s`; break;
      default:
    }
    return `<tr><td><strong>${esc(h.area)}</strong><br><span class="muted small">${esc(h.claim)}</span></td><td>${before}</td><td>${after}</td><td>${change}</td><td class="muted small">${esc(h.how)}</td></tr>`;
  }

  // ------------------------------------------------------------ charts
  function speedAccuracy(rows) {
    const ok = rows.filter((r) => r.ok && r.wer != null);
    if (!ok.length) return;
    show("cardSpeedAcc");
    const color = (r) => (r.device === "cuda" ? C.third : r.compute_type === "int8" ? C.after : C.before);
    draw("chSpeedAcc", {
      type: "scatter",
      data: { datasets: ok.map((r) => ({ label: `${r.model} ${r.compute_type}${r.device === "cuda" ? " GPU" : ""}`, data: [{ x: r.rtf, y: +(r.wer * 100).toFixed(2) }], backgroundColor: color(r), borderColor: "#fff", borderWidth: 2, pointRadius: 7, pointHoverRadius: 9, pointStyle: r.device === "cuda" ? "triangle" : r.compute_type === "int8" ? "circle" : "rect" })) },
      options: {
        scales: { x: { type: "logarithmic", ticks: { maxRotation: 0, autoSkip: false, callback: (v) => ([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2].some((t) => Math.abs(t - v) < 1e-9) ? v : "") }, title: { display: true, text: "Real-time factor, log scale (lower = faster)" } }, y: { title: { display: true, text: "Word error rate (%)" }, beginAtZero: true } },
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.dataset.label}: WER ${c.parsed.y}%, RTF ${c.parsed.x}` } } },
      },
    });
  }

  function quant(rows) {
    const models = [...new Set(rows.filter((r) => r.ok && r.device === "cpu").map((r) => r.model))];
    const get = (m, ct, key) => rows.find((r) => r.ok && r.model === m && r.compute_type === ct && r.device === "cpu")?.[key] ?? null;
    if (!models.length || !models.some((m) => get(m, "float32", "rtf") != null)) return;
    show("cardQuant");
    const labels = models.map((m) => `Whisper ${m}`);
    const pair = (key) => [
      { label: "float32", data: models.map((m) => get(m, "float32", key)), backgroundColor: C.before, borderRadius: 4 },
      { label: "int8", data: models.map((m) => get(m, "int8", key)), backgroundColor: C.after, borderRadius: 4 },
    ];
    const change = (key) => (c) => {
      const m = models[c.dataIndex], f = get(m, "float32", key), q = get(m, "int8", key);
      return `${c.dataset.label}: ${c.parsed.y}${c.datasetIndex === 1 && f ? ` (${signed((100 * (q - f)) / f)} vs float32)` : ""}`;
    };
    draw("chQuant", { type: "bar", data: { labels, datasets: pair("rtf") }, options: { plugins: { tooltip: { callbacks: { label: change("rtf") } } }, scales: { y: { beginAtZero: true, title: { display: true, text: "Real-time factor (lower = faster)" } } } } });
    if (models.some((m) => get(m, "int8", "model_memory_mb") != null)) {
      $("chQuantMemBox").hidden = false;
      draw("chQuantMem", { type: "bar", data: { labels, datasets: pair("model_memory_mb") }, options: { plugins: { tooltip: { callbacks: { label: change("model_memory_mb") } } }, scales: { y: { beginAtZero: true, title: { display: true, text: "Memory (MB)" } } } } });
    }
  }

  function decoding(dec) {
    const ok = (dec?.rows || []).filter((r) => r.ok);
    if (!ok.length) return;
    show("cardDecoding");
    $("decNote").textContent = `Whisper ${dec.model} on ${dec.audio} (${num(ok[0].audio_s, 0)} s of audio). Agreement = share of words identical to the baseline transcript.`;
    draw("chDecoding", {
      type: "bar",
      data: { labels: ok.map((r) => r.label), datasets: [{ label: "Processing time (s)", data: ok.map((r) => r.asr_s), backgroundColor: ok.map((r, i) => (i === 0 ? C.before : C.after)), borderRadius: 4 }] },
      options: {
        indexAxis: "y",
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => { const r = ok[c.dataIndex]; return `${r.asr_s} s, ${signed(r.time_change_pct)} vs baseline, ${pct(r.agreement_with_baseline, 1)} agreement`; } } } },
        scales: { x: { beginAtZero: true, title: { display: true, text: "Seconds" } } },
      },
    });
  }

  function retrieval(ret) {
    if (!ret?.keyword) return;
    show("cardRetrieval");
    const ks = ["1", "2", "4"];
    const rec = (r) => ks.map((k) => +(((r.recall[k] ?? r.recall[+k]) || 0) * 100).toFixed(1));
    const datasets = [{ label: `Keyword (MRR ${num(ret.keyword.mrr, 2)})`, data: rec(ret.keyword), backgroundColor: C.before, borderRadius: 4 }];
    if (ret.hybrid) datasets.push({ label: `Hybrid (MRR ${num(ret.hybrid.mrr, 2)})`, data: rec(ret.hybrid), backgroundColor: C.after, borderRadius: 4 });
    draw("chRetrieval", { type: "bar", data: { labels: ks.map((k) => `recall@${k}`), datasets }, options: { scales: { y: { beginAtZero: true, max: 100, title: { display: true, text: "%" } } } } });
  }

  function agent(ag) {
    if (!ag?.agent && !ag?.rag) return;
    show("cardAgent");
    const metrics = [["Correct", (s) => s.all.correct], ["Cross-meeting correct", (s) => s.cross_meeting.correct], ["Cites the right line", (s) => s.all.cited_gold], ["Citations valid", (s) => s.all.grounded]];
    const ds = [];
    if (ag.rag) ds.push({ label: "One-shot RAG", data: metrics.map(([, f]) => +((f(ag.rag.summary) || 0) * 100).toFixed(1)), backgroundColor: C.before, borderRadius: 4 });
    if (ag.agent) ds.push({ label: "Agent", data: metrics.map(([, f]) => +((f(ag.agent.summary) || 0) * 100).toFixed(1)), backgroundColor: C.after, borderRadius: 4 });
    const a = ag.agent?.summary.all, r = ag.rag?.summary.all;
    $("agentNote").textContent = `${ag.model}, ${a?.questions || r?.questions} questions. Median time ${r ? `${r.median_latency_s} s RAG` : ""}${a && r ? " vs " : ""}${a ? `${a.median_latency_s} s agent` : ""}; tokens ${r ? r.mean_tokens : ""}${a && r ? " vs " : ""}${a ? a.mean_tokens : ""} per question.`;
    draw("chAgent", { type: "bar", data: { labels: metrics.map(([l]) => l), datasets: ds }, options: { scales: { y: { beginAtZero: true, max: 100, title: { display: true, text: "%" } } } } });
  }

  function llm(lq) {
    const ok = (lq?.rows || []).filter((r) => r.ok);
    if (!ok.length) return;
    show("cardLlm");
    $("llmNote").textContent = `${lq.model}: ${lq.task}. Files ${ok.map((r) => `${r.quant} ${r.file_gb} GB`).join(", ")}.`;
    const colors = ok.map((r) => (r.quant === "Q4_K_M" ? C.after : r.quant === "Q8_0" ? C.third : C.before));
    const labels = ok.map((r) => r.quant);
    draw("chLlm", { type: "bar", data: { labels, datasets: [{ label: "Tokens per second", data: ok.map((r) => r.tokens_per_s), backgroundColor: colors, borderRadius: 4 }] }, options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, title: { display: true, text: "Tokens per second" } } } } });
    $("chLlmAccBox").hidden = false;
    draw("chLlmAcc", { type: "bar", data: { labels, datasets: [{ label: "Accuracy (%)", data: ok.map((r) => +(r.accuracy * 100).toFixed(1)), backgroundColor: colors, borderRadius: 4 }] }, options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, max: 100, title: { display: true, text: "Accuracy on gold questions (%)" } } } } });
  }

  function usage(st) {
    if (!st || !st.questions.total) return;
    show("cardUsage");
    const q = st.questions;
    $("usageNote").textContent = `${q.total} questions on this server so far. ${pct(st.served_without_llm)} answered without the LLM; ${(st.tokens.saved_by_cache + st.tokens.saved_by_small_talk_estimated).toLocaleString()} tokens saved, ${st.tokens.used.toLocaleString()} spent.`;
    draw("chUsage", {
      type: "doughnut",
      data: { labels: ["Agent (LLM)", "Answer cache", "Small talk"], datasets: [{ data: [q.agent, q.cache, q.small_talk], backgroundColor: [C.ink, C.jade, C.mint], borderWidth: 0 }] },
      options: { cutout: "62%" },
    });
  }

  // ------------------------------------------------------------ tables
  function tables(res) {
    const parts = [];
    const acc = res.asr_accuracy?.rows?.filter((r) => r.ok) || [];
    if (acc.length) {
      parts.push(`<div class="bench-tables-section"><h3>Whisper on ${res.asr_accuracy.clips} LibriSpeech clips</h3><table class="bench-table"><tr><th>Model</th><th>Device</th><th>Compute</th><th>WER</th><th>RTF</th><th>× real time</th><th>Memory (MB)</th></tr>${acc
        .map((r) => `<tr><td>${esc(r.model)}</td><td>${esc(r.device)}</td><td>${esc(r.compute_type)}</td><td>${pct(r.wer, 1)}</td><td>${r.rtf}</td><td>${r.x_realtime}</td><td>${r.model_memory_mb ?? "n/a"}</td></tr>`).join("")}</table></div>`);
    }
    const dec = res.asr_decoding?.rows?.filter((r) => r.ok) || [];
    if (dec.length) {
      parts.push(`<div class="bench-tables-section"><h3>Decoding settings</h3><table class="bench-table"><tr><th>Setting</th><th>Processing (s)</th><th>RTF</th><th>vs baseline</th><th>Silence removed (s)</th><th>Agreement</th></tr>${dec
        .map((r) => `<tr><td>${esc(r.label)}</td><td>${r.asr_s}</td><td>${r.rtf}</td><td>${signed(r.time_change_pct)}</td><td>${r.silence_removed_s}</td><td>${pct(r.agreement_with_baseline, 1)}</td></tr>`).join("")}</table></div>`);
    }
    const errs = Object.entries(res.errors || {});
    if (errs.length) parts.push(`<div class="bench-tables-section"><h3>Sections that didn't run</h3><ul>${errs.map(([k, v]) => `<li><strong>${esc(k)}</strong>: ${esc(v)}</li>`).join("")}</ul></div>`);
    if (parts.length) { $("benchTablesBody").innerHTML = parts.join(""); show("benchTables"); }
  }


  // ------------------------------------------------------------ streaming
  function streaming(sr) {
    const rows = (sr?.results || []).filter((r) => !r.skipped);
    if (!rows.length) return;
    show("cardStream");
    const m = sr.meta || {};
    $("streamNote").textContent = `${m.clips} LibriSpeech clips (${m.audio_minutes} min) replayed in real time on ${m.cpu || "a laptop CPU"}. Word lag = time from the end of a word in the audio until it is final. Dashed lines: offline Whisper, which only answers after the whole clip.`;
    const live = rows.filter((r) => r.chunk_sec != null && r.word_lag?.median != null);
    const color = (r) => (r.name.startsWith("Emformer") ? C.before : r.name.includes("small") ? C.third : C.after);
    const offline = rows.filter((r) => r.chunk_sec == null);
    draw("chStream", {
      type: "scatter",
      data: { datasets: live.map((r) => ({ label: r.name, data: [{ x: r.word_lag.median, y: +(r.wer * 100).toFixed(2) }], backgroundColor: color(r), borderColor: "#fff", borderWidth: 2, pointRadius: 7, pointHoverRadius: 9 }))
        .concat(offline.map((r) => ({ type: "line", label: r.name, data: [{ x: 0, y: +(r.wer * 100).toFixed(2) }, { x: Math.max(...live.map((l) => l.word_lag.median), 1) * 1.1, y: +(r.wer * 100).toFixed(2) }], borderColor: "#94a3b8", borderDash: [5, 4], borderWidth: 1, pointRadius: 0 }))) },
      options: {
        scales: { x: { type: "linear", beginAtZero: true, title: { display: true, text: "Median word lag in seconds (lower = more live)" } }, y: { beginAtZero: true, title: { display: true, text: "Word error rate (%)" } } },
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.dataset.label}: WER ${c.parsed.y}%${c.dataset.type === "line" ? "" : `, lag ${c.parsed.x} s`}` } } },
      },
    });
    $("streamTable").innerHTML = `<tr><th>Configuration</th><th>WER</th><th>Median word lag</th><th>p90 word lag</th><th>Real-time factor</th></tr>` +
      rows.map((r) => `<tr><td>${esc(r.name)}</td><td>${pct(r.wer, 1)}</td><td>${r.word_lag?.median != null ? num(r.word_lag.median, 2) + " s" : "after the clip"}</td><td>${r.word_lag?.p90 != null ? num(r.word_lag.p90, 2) + " s" : ""}</td><td>${num(r.rtf, 2)}</td></tr>`).join("");
  }

  function diarization(dr) {
    const embs = Object.entries(dr?.embeddings || {});
    if (!embs.length) return;
    show("cardDiar");
    const m = dr.meta || {};
    const sel = dr.selected || {};
    $("diarNote").textContent = `${m.test_conversations} synthetic conversations (${m.test_minutes} min, 2-6 speakers) from LibriSpeech speakers never used for tuning. DER with the number of speakers estimated; the clustering threshold was set on separate dev speakers.`;
    const ns = Object.keys(embs[0][1].by_speakers);
    const palette = [C.after, C.before, C.third, C.muted];
    draw("chDiar", {
      type: "line",
      data: { labels: ns, datasets: embs.map(([name, e], i) => ({ label: name, data: ns.map((n) => +(e.by_speakers[n].estimated.der * 100).toFixed(1)), borderColor: palette[i % 4], backgroundColor: palette[i % 4], borderWidth: 2, pointRadius: 4 })) },
      options: {
        scales: { x: { title: { display: true, text: "Speakers in the conversation" } }, y: { beginAtZero: true, title: { display: true, text: "Diarization error rate (%)" } } },
        plugins: { tooltip: { callbacks: { label: (c) => `${c.dataset.label}: DER ${c.parsed.y}%` } } },
      },
    });
    let html = `<tr><th>Test</th><th>DER, speakers given</th><th>DER, speakers estimated</th></tr>`;
    const e = dr.embeddings[sel.embedding];
    if (e) html += `<tr><td>Synthetic, ${esc(sel.embedding)}</td><td>${pct(e.test_oracle.der, 1)}</td><td>${pct(e.test_estimated.der, 1)}</td></tr>`;
    const ami = dr.ami?.by_embedding?.[sel.embedding];
    if (ami) html += `<tr><td>AMI meetings (${dr.ami.meetings.length}, ${num(dr.ami.hours, 1)} h)</td><td>${pct(ami.oracle.der, 1)}</td><td>${pct(ami.estimated.der, 1)}</td></tr>`;
    for (const r of dr.attribution?.rows || []) {
      html += `<tr><td>Who said what, ${pct(r.overlap_share, 0)} overlap (cpWER)</td><td colspan="2">plain WER ${pct(r.plain, 1)}; per segment ${pct(r.system_segment, 1)}; per word ${pct(r.system_word, 1)}</td></tr>`;
    }
    $("diarTable").innerHTML = html;
  }

  async function showBench(api) {
    let res = null, st = null, sr = null;
    try { const r = await fetch("/static/benchmarks.json", { cache: "no-store" }); if (r.ok) res = await r.json(); } catch { /* none yet */ }
    try { const r = await fetch("/static/streaming.json", { cache: "no-store" }); if (r.ok) sr = await r.json(); } catch { /* none yet */ }
    let dr = null;
    try { const r = await fetch("/static/diarization.json", { cache: "no-store" }); if (r.ok) dr = await r.json(); } catch { /* none yet */ }
    try { st = await api("/api/stats"); } catch { /* optional */ }
    $("benchEmpty").hidden = Boolean(res);
    if (res) {
      const m = res.machine || {};
      $("benchMachine").textContent = `Run ${String(res.finished_at || "").slice(0, 10)} on ${m.cpu || "unknown CPU"}, ${m.cores || "?"} cores${m.ram_gb ? `, ${m.ram_gb} GB RAM` : ""}${m.cuda_devices ? `, ${m.cuda_devices} CUDA GPU` : ", no GPU"}.`;
      if (res.headlines?.length) {
        $("benchHeadTable").innerHTML = `<tr><th>Area</th><th>Before</th><th>After</th><th>Change</th><th>How</th></tr>${res.headlines.map(headlineRow).join("")}`;
        show("benchHeadlines");
      }
      tables(res);
    }
    try { await loadChartLib(); } catch (e) { $("benchMachine").textContent += ` Charts unavailable: ${e.message}.`; return; }
    if (res) {
      speedAccuracy(res.asr_accuracy?.rows || []);
      quant(res.asr_accuracy?.rows || []);
      decoding(res.asr_decoding);
      retrieval(res.retrieval);
      agent(res.agent);
      llm(res.llm_quant);
    }
    streaming(sr);
    diarization(dr);
    usage(st);
  }

  window.asrBench = { show: showBench };
})();
