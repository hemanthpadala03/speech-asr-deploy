/* Benchmarks page: reads /static/benchmarks.json (written by scripts/benchmark_suite.py)
   and /api/stats (live usage), and draws the charts with Chart.js. */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const C = { jade: "#0b7a5f", sage: "#45b38f", mint: "#9ad7c2", ink: "#26302c", amber: "#e9a23b", grey: "#cfd5d1", muted: "#5d6863" };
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
    const color = (r) => (r.device === "cuda" ? C.amber : r.compute_type === "int8" ? C.jade : C.ink);
    draw("chSpeedAcc", {
      type: "scatter",
      data: { datasets: ok.map((r) => ({ label: `${r.model} ${r.compute_type}${r.device === "cuda" ? " GPU" : ""}`, data: [{ x: r.rtf, y: +(r.wer * 100).toFixed(2) }], backgroundColor: color(r), pointRadius: 7 })) },
      options: {
        scales: { x: { title: { display: true, text: "Real-time factor (lower = faster)" }, beginAtZero: true }, y: { title: { display: true, text: "Word error rate (%)" }, beginAtZero: true } },
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.dataset.label}: WER ${c.parsed.y}%, RTF ${c.parsed.x}` } } },
      },
    });
  }

  function quant(rows) {
    const models = [...new Set(rows.filter((r) => r.ok && r.device === "cpu").map((r) => r.model))];
    const get = (m, ct, key) => rows.find((r) => r.ok && r.model === m && r.compute_type === ct && r.device === "cpu")?.[key] ?? null;
    if (!models.length || !models.some((m) => get(m, "float32", "asr_s") != null)) return;
    show("cardQuant");
    const hasMem = models.some((m) => get(m, "int8", "model_memory_mb") != null);
    const datasets = [
      { label: "int8 time (s)", data: models.map((m) => get(m, "int8", "asr_s")), backgroundColor: C.jade, yAxisID: "y" },
      { label: "float32 time (s)", data: models.map((m) => get(m, "float32", "asr_s")), backgroundColor: C.grey, yAxisID: "y" },
    ];
    if (hasMem) {
      datasets.push({ label: "int8 memory (MB)", data: models.map((m) => get(m, "int8", "model_memory_mb")), type: "line", borderColor: C.amber, backgroundColor: C.amber, yAxisID: "y1" });
      datasets.push({ label: "float32 memory (MB)", data: models.map((m) => get(m, "float32", "model_memory_mb")), type: "line", borderColor: C.ink, backgroundColor: C.ink, borderDash: [4, 4], yAxisID: "y1" });
    }
    draw("chQuant", {
      type: "bar",
      data: { labels: models.map((m) => `Whisper ${m}`), datasets },
      options: { scales: { y: { beginAtZero: true, title: { display: true, text: "Processing time (s)" } }, ...(hasMem ? { y1: { beginAtZero: true, position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "Memory (MB)" } } } : {}) } },
    });
  }

  function decoding(dec) {
    const ok = (dec?.rows || []).filter((r) => r.ok);
    if (!ok.length) return;
    show("cardDecoding");
    $("decNote").textContent = `Whisper ${dec.model} on ${dec.audio} (${num(ok[0].audio_s, 0)} s of audio). Agreement = share of words identical to the baseline transcript.`;
    draw("chDecoding", {
      type: "bar",
      data: { labels: ok.map((r) => r.label), datasets: [{ label: "Processing time (s)", data: ok.map((r) => r.asr_s), backgroundColor: ok.map((r, i) => (i === 0 ? C.grey : C.jade)) }] },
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
    const datasets = [{ label: `Keyword (MRR ${num(ret.keyword.mrr, 2)})`, data: rec(ret.keyword), backgroundColor: C.grey }];
    if (ret.hybrid) datasets.push({ label: `Hybrid (MRR ${num(ret.hybrid.mrr, 2)})`, data: rec(ret.hybrid), backgroundColor: C.jade });
    draw("chRetrieval", { type: "bar", data: { labels: ks.map((k) => `recall@${k}`), datasets }, options: { scales: { y: { beginAtZero: true, max: 100, title: { display: true, text: "%" } } } } });
  }

  function agent(ag) {
    if (!ag?.agent && !ag?.rag) return;
    show("cardAgent");
    const metrics = [["Correct", (s) => s.all.correct], ["Cross-meeting correct", (s) => s.cross_meeting.correct], ["Cites the right line", (s) => s.all.cited_gold], ["Citations valid", (s) => s.all.grounded]];
    const ds = [];
    if (ag.rag) ds.push({ label: "One-shot RAG", data: metrics.map(([, f]) => +((f(ag.rag.summary) || 0) * 100).toFixed(1)), backgroundColor: C.grey });
    if (ag.agent) ds.push({ label: "Agent", data: metrics.map(([, f]) => +((f(ag.agent.summary) || 0) * 100).toFixed(1)), backgroundColor: C.jade });
    const a = ag.agent?.summary.all, r = ag.rag?.summary.all;
    $("agentNote").textContent = `${ag.model}, ${a?.questions || r?.questions} questions. Median time ${r ? `${r.median_latency_s} s RAG` : ""}${a && r ? " vs " : ""}${a ? `${a.median_latency_s} s agent` : ""}; tokens ${r ? r.mean_tokens : ""}${a && r ? " vs " : ""}${a ? a.mean_tokens : ""} per question.`;
    draw("chAgent", { type: "bar", data: { labels: metrics.map(([l]) => l), datasets: ds }, options: { scales: { y: { beginAtZero: true, max: 100, title: { display: true, text: "%" } } } } });
  }

  function llm(lq) {
    const ok = (lq?.rows || []).filter((r) => r.ok);
    if (!ok.length) return;
    show("cardLlm");
    $("llmNote").textContent = `${lq.model}: ${lq.task}. Files ${ok.map((r) => `${r.quant} ${r.file_gb} GB`).join(", ")}.`;
    draw("chLlm", {
      type: "bar",
      data: {
        labels: ok.map((r) => r.quant),
        datasets: [
          { label: "Tokens per second", data: ok.map((r) => r.tokens_per_s), backgroundColor: C.jade, yAxisID: "y" },
          { label: "Accuracy (%)", data: ok.map((r) => +(r.accuracy * 100).toFixed(1)), type: "line", borderColor: C.amber, backgroundColor: C.amber, yAxisID: "y1" },
        ],
      },
      options: { scales: { y: { beginAtZero: true, title: { display: true, text: "Tokens/s" } }, y1: { beginAtZero: true, max: 100, position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "Accuracy (%)" } } } },
    });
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

  async function showBench(api) {
    let res = null, st = null;
    try { const r = await fetch("/static/benchmarks.json", { cache: "no-store" }); if (r.ok) res = await r.json(); } catch { /* none yet */ }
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
    usage(st);
  }

  window.asrBench = { show: showBench };
})();
