/* Lyrivo align.js — onnx_aligner.py + ctc_viterbi.py ወደ JS የተተረጎመ (ተመሳሳይ ውጤት) */
(function (root) {
  "use strict";

  const SAMPLE_RATE = 16000;
  const NUM_LABELS = 28;
  const LABELS = {
    "-": 0, a: 1, i: 2, e: 3, n: 4, o: 5, u: 6, t: 7, s: 8, r: 9, m: 10, k: 11, l: 12,
    d: 13, g: 14, h: 15, y: 16, b: 17, p: 18, w: 19, c: 20, v: 21, j: 22, z: 23, f: 24,
    "'": 25, q: 26, x: 27
  };

  let fidelTable = null;

  async function loadFidelTable(url) {
    if (fidelTable) return fidelTable;
    const res = await fetch(url || "./fidel_table.json");
    if (!res.ok) throw new Error("fidel_table.json አልተገኘም (make_fidel_table.py አሂድ)");
    fidelTable = await res.json();
    return fidelTable;
  }

  function romanizeWord(word) {
    let out = "";
    for (const ch of word) {
      if (fidelTable && fidelTable[ch] !== undefined) out += fidelTable[ch];
      else out += ch.toLowerCase();
    }
    let clean = "";
    for (const ch of out) if (LABELS[ch] !== undefined && ch !== "-") clean += ch;
    return clean;
  }

  function buildWords(lyricsText) {
    const words = [];
    lyricsText.split(/\r?\n/).forEach((line, idx) => {
      line.trim().split(/\s+/).filter(Boolean).forEach((text, wi) => {
        const romanized = romanizeWord(text);
        words.push({
          line: idx + 1,
          word_index: wi + 1,
          text,
          romanized,
          tokens: Array.from(romanized, (c) => LABELS[c])
        });
      });
    });
    return words;
  }

  // ---- ONNX: ድምጹን በ20 ሰከንድ ቁርጥራጭ እያስኬደ emissions (T x 28) ያጣምራል ----
  async function computeEmissions(session, ort, samples, onProgress) {
    const CHUNK = 20 * SAMPLE_RATE;
    const MIN_TAIL = SAMPLE_RATE; // ከ1 ሰከንድ ያነሰ ጭራ ወደ ቀዳሚው ይጨመራል
    const bounds = [];
    for (let s = 0; s < samples.length; s += CHUNK) bounds.push(s);
    if (bounds.length > 1 && samples.length - bounds[bounds.length - 1] < MIN_TAIL) bounds.pop();

    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];
    const parts = [];
    let totalFrames = 0;

    for (let i = 0; i < bounds.length; i++) {
      const start = bounds[i];
      const end = i + 1 < bounds.length ? bounds[i + 1] : samples.length;
      const chunk = samples.subarray(start, end);
      const input = new ort.Tensor("float32", chunk, [1, chunk.length]);
      const out = await session.run({ [inputName]: input });
      const t = out[outputName];
      const dims = t.dims;
      const frames = dims[dims.length - 2];
      const classes = dims[dims.length - 1];
      if (classes < NUM_LABELS) throw new Error("የሞዴሉ output classes ከ28 ያነሰ ነው: " + classes);
      const data = t.data;
      const compact = new Float32Array(frames * NUM_LABELS);
      for (let f = 0; f < frames; f++) {
        for (let c = 0; c < NUM_LABELS; c++) compact[f * NUM_LABELS + c] = data[f * classes + c];
      }
      for (let k = 0; k < compact.length; k++) {
        if (!Number.isFinite(compact[k])) throw new Error("ሞዴሉ ልክ ያልሆነ emissions መለሰ");
      }
      if (typeof t.dispose === "function") t.dispose();
      parts.push(compact);
      totalFrames += frames;
      if (onProgress) onProgress(i + 1, bounds.length);
    }

    const emissions = new Float32Array(totalFrames * NUM_LABELS);
    let off = 0;
    for (const p of parts) { emissions.set(p, off); off += p.length; }
    return { emissions, frames: totalFrames };
  }

  // ---- ctc_viterbi.py ተመሳሳይ (tie-breaking ጭምር) ----
  function bestPath(logProbs, T, states) {
    const S = states.length;
    const NEG = -Infinity;
    const allowSkip = new Uint8Array(S);
    for (let s = 2; s < S; s++) allowSkip[s] = states[s] !== 0 && states[s] !== states[s - 2] ? 1 : 0;

    const back = new Uint8Array(T * S);
    let prev = new Float32Array(S).fill(NEG);
    let cur = new Float32Array(S);
    prev[0] = logProbs[states[0]];
    prev[1] = logProbs[states[1]];

    for (let t = 1; t < T; t++) {
      const rowLP = t * NUM_LABELS;
      const rowBack = t * S;
      for (let s = 0; s < S; s++) {
        let best = prev[s];
        let choice = 0;
        if (s >= 1 && prev[s - 1] > best) { best = prev[s - 1]; choice = 1; }
        if (allowSkip[s] && prev[s - 2] > best) { best = prev[s - 2]; choice = 2; }
        back[rowBack + s] = choice;
        cur[s] = best + logProbs[rowLP + states[s]];
      }
      const tmp = prev; prev = cur; cur = tmp;
    }

    let last = S - 1;
    if (prev[S - 2] > prev[S - 1]) last = S - 2;
    const path = new Int32Array(T);
    path[T - 1] = last;
    for (let t = T - 1; t > 0; t--) path[t - 1] = path[t] - back[t * S + path[t]];
    return path;
  }

  function alignEmissions(emissions, frames, words, audioSamples) {
    // log-softmax (28 labels)
    const lp = new Float32Array(frames * NUM_LABELS);
    for (let t = 0; t < frames; t++) {
      const o = t * NUM_LABELS;
      let mx = -Infinity;
      for (let c = 0; c < NUM_LABELS; c++) if (emissions[o + c] > mx) mx = emissions[o + c];
      let sum = 0;
      for (let c = 0; c < NUM_LABELS; c++) sum += Math.exp(emissions[o + c] - mx);
      const ls = Math.log(sum);
      for (let c = 0; c < NUM_LABELS; c++) lp[o + c] = emissions[o + c] - mx - ls;
    }

    const alignable = words.filter((w) => w.tokens.length > 0);
    if (alignable.length === 0) throw new Error("ከግጥሙ ምንም ሊጣጣም የሚችል ፊደል አልተገኘም");

    const target = [0];
    const ranges = [];
    for (const w of alignable) {
      const start = target.length;
      for (const tk of w.tokens) target.push(tk);
      ranges.push([start, target.length]);
      target.push(0);
    }
    const states = new Int32Array(2 * target.length + 1);
    for (let i = 0; i < target.length; i++) states[2 * i + 1] = target[i];

    const minFrames = states.length; // ግምታዊ ዝቅተኛ
    if (frames < Math.ceil(target.length / 2)) throw new Error("ድምጹ ለግጥሙ በጣም አጭር ነው");

    const path = bestPath(lp, frames, states);

    const wordOfState = new Int32Array(states.length).fill(-1);
    ranges.forEach(([s, e], idx) => {
      for (let st = 2 * s + 1; st < 2 * e; st += 2) wordOfState[st] = idx;
    });

    const first = new Int32Array(alignable.length).fill(-1);
    const lastF = new Int32Array(alignable.length).fill(-1);
    for (let t = 0; t < frames; t++) {
      const w = wordOfState[path[t]];
      if (w >= 0) { if (first[w] < 0) first[w] = t; lastF[w] = t; }
    }

    const frameDur = audioSamples / SAMPLE_RATE / frames;
    const timed = new Map();
    alignable.forEach((w, idx) => {
      if (first[idx] < 0) throw new Error("ቃሉን ማጣጣም አልተቻለም: " + w.text);
      timed.set(w, {
        start: Math.round(first[idx] * frameDur * 1000) / 1000,
        end: Math.round((lastF[idx] + 1) * frameDur * 1000) / 1000
      });
    });

    // ፊደል የሌላቸው ቃላት (ለምሳሌ "።" ብቻ) ከቀዳሚው ቃል መጨረሻ ላይ ይቀመጣሉ
    let cursor = 0;
    return words.map((w) => {
      const t = timed.get(w);
      if (t) { cursor = t.end; }
      const start = t ? t.start : cursor;
      const end = t ? t.end : cursor;
      return { line: w.line, word_index: w.word_index, text: w.text, romanized: w.romanized, start, end };
    });
  }

  root.LyrivoAlign = { loadFidelTable, romanizeWord, buildWords, computeEmissions, bestPath, alignEmissions, SAMPLE_RATE };
  if (typeof module !== "undefined") module.exports = root.LyrivoAlign;
})(typeof window !== "undefined" ? window : globalThis);
