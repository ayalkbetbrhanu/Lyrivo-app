/* ===== ስህተት ማሳያ (ዲያግኖስቲክ): ማንኛውም JS ስህተት በስክሪኑ ላይ ይታያል ===== */
(function () {
    function show(msg) {
        try {
            let b = document.getElementById("__errBanner");
            if (!b) {
                b = document.createElement("div");
                b.id = "__errBanner";
                b.style.cssText = "position:fixed;top:0;left:0;right:0;z-index:99999;background:#b00020;color:#fff;font:12px monospace;padding:6px;white-space:pre-wrap;max-height:30vh;overflow:auto";
                (document.body || document.documentElement).appendChild(b);
            }
            b.textContent += msg + "\n";
        } catch (e) { /* ignore */ }
    }
    window.addEventListener("error", (e) => show("JS ስህተት: " + e.message + " (መስመር " + e.lineno + ")"));
    window.addEventListener("unhandledrejection", (e) => show("Promise ስህተት: " + (e.reason && e.reason.message || e.reason)));
})();

/* ===== align.js (ተካቷል) ===== */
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

/* ===== app ===== */

// ORT ከ CDN ካልተጫነ (ኢንተርኔት የለም) ከ ./ort/ ይጫናል
async function ensureOrt() {
    if (typeof ort !== "undefined") return;
    await new Promise((resolve, reject) => {
        const el = document.createElement("script");
        el.src = "./ort/ort.min.js";
        el.onload = resolve;
        el.onerror = () => reject(new Error("ort.min.js አልተገኘም (frontend/ort/ ፋይሎችን አረጋግጥ)"));
        document.head.appendChild(el);
    });
    if (typeof ort === "undefined") throw new Error("ONNX engine አልተጫነም");
}

let phrases = [];
let nextPhraseId = 1;

const phraseList = document.getElementById("phraseList");
const wordCountElement = document.getElementById("wordCount");
const mergeSelectedBtn = document.getElementById("mergeSelectedBtn");
const loadTimingsBtn = document.getElementById("loadTimingsBtn");
const songFilenameInput = document.getElementById("songFilename");
const connectionStatus = document.getElementById("connectionStatus");

const songTitleInput = document.getElementById("songTitle");
const artistNameInput = document.getElementById("artistName");
const artistPhotoInput = document.getElementById("artistPhoto");
const artistPhotoPreview = document.getElementById("artistPhotoPreview");

const songFileInput = document.getElementById("songFile");
const uploadSongBtn = document.getElementById("uploadSongBtn");
const uploadStatus = document.getElementById("uploadStatus");
const lyricsTextInput = document.getElementById("lyricsText");
const saveLyricsBtn = document.getElementById("saveLyricsBtn");
const lyricsStatus = document.getElementById("lyricsStatus");

const generateTimingsBtn = document.getElementById("generateTimingsBtn");
const timingGenerationStatus = document.getElementById("timingGenerationStatus");

const modelFileInput = document.getElementById("modelFile");
const loadModelBtn = document.getElementById("loadModelBtn");
const modelStatus = document.getElementById("modelStatus");

let artistPhotoData = "";
let loadedModelMeta = null;
let cachedOrtSession = null;
let cachedSessionSignature = "";

const SAMPLE_RATE = 16000;

// ===== LOCAL STORAGE HELPERS =====
function getProjectKeyName() {
    const typed = songFilenameInput?.value.trim();
    if (typed) return typed;
    const selectedFile = songFileInput?.files?.[0]?.name?.trim();
    if (selectedFile) return selectedFile;
    return "offline_default_track";
}

function savePhrases() {
    const keyName = getProjectKeyName();
    if (!keyName || phrases.length === 0) return;
    localStorage.setItem(`lyrivo_phrases_${keyName}`, JSON.stringify(phrases));
}

function metadataKey(filename) {
    return `lyrivo_metadata_${filename}`;
}

function saveSongMetadata() {
    const filename = getProjectKeyName();
    if (!filename) return;

    localStorage.setItem(metadataKey(filename), JSON.stringify({
        title: songTitleInput?.value.trim() || "",
        artist: artistNameInput?.value.trim() || "",
        photo: artistPhotoData
    }));
}

function loadSongMetadata(filename) {
    const saved = localStorage.getItem(metadataKey(filename));
    if (!saved) return;

    try {
        const data = JSON.parse(saved);
        if (songTitleInput) songTitleInput.value = data.title || "";
        if (artistNameInput) artistNameInput.value = data.artist || "";
        artistPhotoData = data.photo || "";

        if (artistPhotoData && artistPhotoPreview) {
            artistPhotoPreview.src = artistPhotoData;
            artistPhotoPreview.hidden = false;
        } else if (artistPhotoPreview) {
            artistPhotoPreview.removeAttribute("src");
            artistPhotoPreview.hidden = true;
        }
    } catch (error) {
        console.warn("Could not load song metadata:", error);
    }
}

function clearSongMetadataForm() {
    if (songTitleInput) songTitleInput.value = "";
    if (artistNameInput) artistNameInput.value = "";
    if (artistPhotoInput) artistPhotoInput.value = "";
    artistPhotoData = "";
    if (artistPhotoPreview) {
        artistPhotoPreview.removeAttribute("src");
        artistPhotoPreview.hidden = true;
    }
}

function restorePhrases(filename) {
    const saved = localStorage.getItem(`lyrivo_phrases_${filename}`);
    if (!saved) return false;

    try {
        const restored = JSON.parse(saved);
        if (!Array.isArray(restored) || restored.length === 0) return false;

        phrases = restored;
        nextPhraseId = Math.max(0, ...phrases.map(p => Number(p.id) || 0)) + 1;
        return true;
    } catch {
        return false;
    }
}

// ===== INDEXEDDB FOR LOCAL MMS (.onnx) MODEL =====
const MODEL_DB_NAME = "LyrivoOfflineDB";
const MODEL_STORE_NAME = "models";
const MODEL_RECORD_KEY = "mms_fa_model";

function openModelDB() {
    return new Promise((resolve, reject) => {
        if (!("indexedDB" in window)) {
            reject(new Error("IndexedDB is not supported on this device."));
            return;
        }

        const request = indexedDB.open(MODEL_DB_NAME, 1);
        request.onupgradeneeded = () => {
            const db = request.result;
            if (!db.objectStoreNames.contains(MODEL_STORE_NAME)) {
                db.createObjectStore(MODEL_STORE_NAME);
            }
        };
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error || new Error("Failed to open model DB."));
    });
}

async function saveModelToDevice(file) {
    const db = await openModelDB();
    // የተመረጠው ፋይል ማጣቀሻ ሳይሆን እውነተኛ ቅጂ እናከማቻለን (WebView ላይ ማጣቀሻው ሊጠፋ ይችላል)
    const copy = new Blob([await file.arrayBuffer()], { type: "application/octet-stream" });
    const record = {
        name: file.name,
        size: copy.size,
        savedAt: new Date().toISOString(),
        blob: copy
    };

    return new Promise((resolve, reject) => {
        const tx = db.transaction(MODEL_STORE_NAME, "readwrite");
        const store = tx.objectStore(MODEL_STORE_NAME);
        const req = store.put(record, MODEL_RECORD_KEY);
        req.onsuccess = () => {
            cachedOrtSession = null;
            cachedSessionSignature = "";
            resolve(record);
        };
        req.onerror = () => reject(req.error || new Error("Failed to save model file."));
    });
}

async function getSavedModelRecord() {
    const db = await openModelDB();
    return new Promise((resolve, reject) => {
        const tx = db.transaction(MODEL_STORE_NAME, "readonly");
        const store = tx.objectStore(MODEL_STORE_NAME);
        const req = store.get(MODEL_RECORD_KEY);
        req.onsuccess = () => resolve(req.result || null);
        req.onerror = () => reject(req.error || new Error("Failed to read saved model."));
    });
}

async function saveSongToDevice(keyName, file) {
    const db = await openModelDB();
    const copy = new Blob([await file.arrayBuffer()], { type: file.type || "audio/mpeg" });
    const record = { name: file.name, size: copy.size, savedAt: new Date().toISOString(), blob: copy };
    await new Promise((resolve, reject) => {
        const tx = db.transaction(MODEL_STORE_NAME, "readwrite");
        const req = tx.objectStore(MODEL_STORE_NAME).put(record, `song:${keyName}`);
        req.onsuccess = () => resolve();
        req.onerror = () => reject(req.error || new Error("ዘፈኑን ማስቀመጥ አልተቻለም"));
    });
    return record;
}

function formatMB(bytes) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

async function refreshSavedModelStatus() {
    try {
        const record = await getSavedModelRecord();
        if (record) {
            loadedModelMeta = {
                name: record.name,
                size: record.size,
                savedAt: record.savedAt
            };
            if (modelStatus) {
                modelStatus.textContent =
                    `MMS Model Ready: ${record.name} (${formatMB(record.size)})`;
            }
        } else if (modelStatus) {
            modelStatus.textContent =
                "No MMS (.onnx) model saved yet. Select mms_fa_dynamic_int8.onnx.";
        }
    } catch (error) {
        if (modelStatus) {
            modelStatus.textContent = `Model storage notice: ${error.message}`;
        }
    }
}

if (loadModelBtn && modelFileInput) {
    loadModelBtn.addEventListener("click", async () => {
        const file = modelFileInput.files?.[0];
        if (!file) {
            if (modelStatus) modelStatus.textContent = "እባክህ መጀመሪያ የ .onnx ሞዴል ፋይል ምረጥ።";
            return;
        }

        if (!file.name.toLowerCase().endsWith(".onnx")) {
            if (modelStatus) modelStatus.textContent = "የ .onnx ፋይል ብቻ ምረጥ።";
            return;
        }

        loadModelBtn.disabled = true;
        if (modelStatus) {
            modelStatus.textContent =
                `${file.name} (${formatMB(file.size)}) ወደ ስልኩ ማከማቻ በማስቀመጥ ላይ...`;
        }

        try {
            const saved = await saveModelToDevice(file);
            const check = await getSavedModelRecord();
            if (!check || !check.blob || check.blob.size !== saved.size) {
                throw new Error("ሞዴሉ ተቀምጦ መልሶ ማንበብ አልተቻለም (ማከማቻ ሞልቷል ሊሆን ይችላል)");
            }
            loadedModelMeta = {
                name: saved.name,
                size: saved.size,
                savedAt: saved.savedAt
            };
            if (modelStatus) {
                modelStatus.textContent =
                    `ተሳክቷል! ${saved.name} (${formatMB(saved.size)}) በስልኩ ተቀምጧል።`;
            }
        } catch (error) {
            if (modelStatus) modelStatus.textContent = `Model Save Error: ${error.message}`;
        } finally {
            loadModelBtn.disabled = false;
        }
    });
}

// ===== METADATA & PHOTO EVENTS =====
[songTitleInput, artistNameInput].forEach(input => {
    if (!input) return;
    input.addEventListener("input", saveSongMetadata);
});

if (artistPhotoInput) {
    artistPhotoInput.addEventListener("change", () => {
        const file = artistPhotoInput.files?.[0];
        if (!file) return;

        if (!file.type.startsWith("image/")) {
            if (connectionStatus) connectionStatus.textContent = "Please select an image file.";
            artistPhotoInput.value = "";
            return;
        }

        const reader = new FileReader();
        reader.onload = () => {
            const image = new Image();
            image.onload = () => {
                const canvas = document.createElement("canvas");
                const maxSize = 320;
                const scale = Math.min(1, maxSize / Math.max(image.width, image.height));
                canvas.width = Math.round(image.width * scale);
                canvas.height = Math.round(image.height * scale);

                const context = canvas.getContext("2d");
                context.drawImage(image, 0, 0, canvas.width, canvas.height);
                artistPhotoData = canvas.toDataURL("image/jpeg", 0.82);

                if (artistPhotoPreview) {
                    artistPhotoPreview.src = artistPhotoData;
                    artistPhotoPreview.hidden = false;
                }
                saveSongMetadata();
                if (connectionStatus) connectionStatus.textContent = "Artist photo saved.";
            };
            image.onerror = () => {
                if (connectionStatus) connectionStatus.textContent = "Could not read the selected image.";
            };
            image.src = reader.result;
        };
        reader.readAsDataURL(file);
    });
}

if (songFilenameInput) {
    songFilenameInput.addEventListener("change", () => {
        const filename = songFilenameInput.value.trim();
        clearSongMetadataForm();
        if (filename) {
            loadSongMetadata(filename);
            if (restorePhrases(filename)) {
                renderPhrases();
            }
        }
    });
}

// ===== PHRASE & TIMING MANAGEMENT =====
function updateWordCount() {
    if (!wordCountElement) return;
    const totalWords = phrases.reduce(
        (total, phrase) => total + (phrase.words?.length || 0),
        0
    );
    wordCountElement.textContent =
        `${totalWords} Words · ${phrases.length} Phrases`;
}

function formatTime(seconds) {
    return Number(seconds).toFixed(2);
}

function renderPhrases() {
    if (!phraseList) return;
    phraseList.innerHTML = "";

    const { overlaps } = checkPhraseTiming();
    const overlappingIds = new Set(
        overlaps.flatMap(([first, second]) => [first.id, second.id])
    );

    phrases.forEach((phrase, index) => {
        const card = document.createElement("article");
        card.className = "phrase-card";

        const controls = document.createElement("div");
        controls.className = "phrase-actions";

        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.className = "phrase-select";
        checkbox.dataset.index = index;
        checkbox.addEventListener("change", updateMergeButton);

        const label = document.createElement("label");
        label.textContent = "Select";
        label.appendChild(checkbox);
        controls.appendChild(label);

        const moveUpBtn = document.createElement("button");
        moveUpBtn.textContent = "↑";
        moveUpBtn.className = "split-phrase-btn";
        moveUpBtn.disabled = index === 0;
        moveUpBtn.title = "Move phrase up";
        moveUpBtn.addEventListener("click", () => movePhrase(index, -1));
        controls.appendChild(moveUpBtn);

        const moveDownBtn = document.createElement("button");
        moveDownBtn.textContent = "↓";
        moveDownBtn.className = "split-phrase-btn";
        moveDownBtn.disabled = index === phrases.length - 1;
        moveDownBtn.title = "Move phrase down";
        moveDownBtn.addEventListener("click", () => movePhrase(index, 1));
        controls.appendChild(moveDownBtn);

        if (phrase.words.length > 1) {
            const splitBtn = document.createElement("button");
            splitBtn.textContent = "Split";
            splitBtn.className = "split-phrase-btn";
            splitBtn.addEventListener("click", () => splitPhrase(phrase.id));
            controls.appendChild(splitBtn);
        }

        const heading = document.createElement("p");
        heading.className = "phrase-time";
        heading.textContent =
            `PHRASE ${String(index + 1).padStart(2, "0")} · ` +
            `${formatTime(phrase.start)} – ${formatTime(phrase.end)} sec`;

        const timingControls = document.createElement("div");
        timingControls.className = "timing-controls";

        const startInput = document.createElement("input");
        startInput.type = "number";
        startInput.step = "0.01";
        startInput.min = "0";
        startInput.value = formatTime(phrase.start);
        startInput.className = "timing-input";
        startInput.setAttribute("aria-label", "Start time");

        const endInput = document.createElement("input");
        endInput.type = "number";
        endInput.step = "0.01";
        endInput.min = "0";
        endInput.value = formatTime(phrase.end);
        endInput.className = "timing-input";
        endInput.setAttribute("aria-label", "End time");

        function updatePhraseTiming() {
            const start = Number(startInput.value);
            const end = Number(endInput.value);

            if (
                !Number.isFinite(start) ||
                !Number.isFinite(end) ||
                start < 0 ||
                end <= start
            ) {
                if (connectionStatus) {
                    connectionStatus.textContent =
                        "Error: Start Time 0 ወይም ከዚያ በላይ፣ End Time ደግሞ ከStart መብለጥ አለበት።";
                }
                return;
            }

            phrase.start = start;
            phrase.end = end;
            savePhrases();

            heading.textContent =
                `PHRASE ${String(index + 1).padStart(2, "0")} · ` +
                `${formatTime(phrase.start)} – ${formatTime(phrase.end)} sec`;

            showTimingWarnings();
        }

        startInput.addEventListener("change", updatePhraseTiming);
        endInput.addEventListener("change", updatePhraseTiming);
        timingControls.append(startInput, endInput);

        const text = document.createElement("h3");
        text.className = "phrase-text";
        text.textContent = phrase.words.map(word => word.text).join(" ");

        const stanzaBtn = document.createElement("button");
        stanzaBtn.type = "button";
        stanzaBtn.className = "split-phrase-btn";
        stanzaBtn.textContent = phrase.newStanza ? "Remove Blank Line" : "＋ Blank Line";
        stanzaBtn.title = "Mark this phrase as the start of a new stanza";
        stanzaBtn.addEventListener("click", () => {
            phrase.newStanza = !phrase.newStanza;
            savePhrases();
            renderPhrases();
        });

        card.append(controls, heading, timingControls, text, stanzaBtn);

        if (overlappingIds.has(phrase.id)) {
            card.classList.add("phrase-overlap");
            const warning = document.createElement("p");
            warning.className = "phrase-overlap-warning";
            warning.textContent = "⚠ Timing Overlap";
            card.appendChild(warning);
        }

        phraseList.appendChild(card);
    });

    updateMergeButton();
    updateWordCount();
}

function movePhrase(index, direction) {
    const targetIndex = index + direction;
    if (targetIndex < 0 || targetIndex >= phrases.length) return;

    [phrases[index], phrases[targetIndex]] =
        [phrases[targetIndex], phrases[index]];

    savePhrases();
    renderPhrases();
    showTimingWarnings();
}

function checkPhraseTiming() {
    const invalidPhrases = phrases.filter(phrase =>
        !Number.isFinite(Number(phrase.start)) ||
        !Number.isFinite(Number(phrase.end)) ||
        Number(phrase.start) < 0 ||
        Number(phrase.end) <= Number(phrase.start)
    );

    const sorted = [...phrases].sort(
        (a, b) => Number(a.start) - Number(b.start)
    );

    const overlaps = [];
    for (let i = 0; i < sorted.length; i++) {
        for (let j = i + 1; j < sorted.length; j++) {
            if (Number(sorted[j].start) >= Number(sorted[i].end)) {
                break;
            }
            overlaps.push([sorted[i], sorted[j]]);
        }
    }

    return { invalidPhrases, overlaps };
}

function showTimingWarnings() {
    if (!connectionStatus) return;
    const { invalidPhrases, overlaps } = checkPhraseTiming();

    if (invalidPhrases.length > 0) {
        connectionStatus.textContent =
            `Error: ${invalidPhrases.length} Phrase የተሳሳተ Timing አላቸው።`;
    } else if (overlaps.length > 0) {
        connectionStatus.textContent =
            `Warning: ${overlaps.length} የPhrase Timing መደራረብ ተገኝቷል።`;
    } else {
        connectionStatus.textContent =
            "Timing Validation: ሁሉም ትክክል ናቸው።";
    }
}

function updateMergeButton() {
    if (!mergeSelectedBtn || !phraseList) return;
    const selectedIndexes = Array.from(
        phraseList.querySelectorAll(".phrase-select:checked")
    )
        .map(box => Number(box.dataset.index))
        .sort((a, b) => a - b);

    const hasEnough = selectedIndexes.length >= 2;
    const areAdjacent = hasEnough && selectedIndexes.every(
        (index, i) => i === 0 || index === selectedIndexes[i - 1] + 1
    );

    mergeSelectedBtn.disabled = !areAdjacent;
}

function mergeSelectedPhrases() {
    if (!phraseList) return;
    const selectedIndexes = Array.from(
        phraseList.querySelectorAll(".phrase-select:checked")
    )
        .map(box => Number(box.dataset.index))
        .sort((a, b) => a - b);

    if (selectedIndexes.length < 2) {
        if (connectionStatus) connectionStatus.textContent = "ቢያንስ ሁለት Phrase ምረጥ።";
        return;
    }

    for (let i = 1; i < selectedIndexes.length; i++) {
        if (selectedIndexes[i] !== selectedIndexes[i - 1] + 1) {
            if (connectionStatus) {
                connectionStatus.textContent =
                    "ተያያዥ Phrase-ዎችን ብቻ መምረጥ ትችላለህ።";
            }
            return;
        }
    }

    const first = selectedIndexes[0];
    const last = selectedIndexes[selectedIndexes.length - 1];

    if (selectedIndexes.slice(1).some(index => phrases[index].newStanza)) {
        if (connectionStatus) {
            connectionStatus.textContent =
                "የተለያዩ አንቀጾችን በአንድ Merge ማድረግ አይቻልም።";
        }
        return;
    }

    const mergedWords = phrases
        .slice(first, last + 1)
        .flatMap(phrase => phrase.words);

    const mergedPhrase = {
        id: nextPhraseId++,
        words: mergedWords,
        start: mergedWords[0].start,
        end: mergedWords[mergedWords.length - 1].end,
        ...(phrases[first].newStanza ? { newStanza: true } : {})
    };

    phrases.splice(first, last - first + 1, mergedPhrase);
    savePhrases();
    renderPhrases();
    showTimingWarnings();
}

function splitPhrase(phraseId) {
    const index = phrases.findIndex(phrase => phrase.id === phraseId);
    if (index === -1 || phrases[index].words.length < 2) return;

    const restoredPhrases = phrases[index].words.map((word, wordIndex) => ({
        id: nextPhraseId++,
        words: [word],
        start: word.start,
        end: word.end,
        ...(wordIndex === 0 && phrases[index].newStanza ? { newStanza: true } : {})
    }));

    phrases.splice(index, 1, ...restoredPhrases);
    savePhrases();
    renderPhrases();
    showTimingWarnings();
}

if (mergeSelectedBtn) {
    mergeSelectedBtn.addEventListener("click", mergeSelectedPhrases);
}

// ===== PURE OFFLINE ON-DEVICE AUDIO & ONNX ALIGNMENT =====
async function decodeAudioTo16kMono(file) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;

    if (!AudioCtx || !OfflineCtx) {
        throw new Error("Audio decoding is not supported on this device.");
    }

    const arrayBuffer = await file.arrayBuffer();
    const tempCtx = new AudioCtx();

    let decodedBuffer;
    try {
        decodedBuffer = await tempCtx.decodeAudioData(arrayBuffer.slice(0));
    } finally {
        if (typeof tempCtx.close === "function") {
            await tempCtx.close().catch(() => {});
        }
    }

    const targetLength = Math.max(1, Math.ceil(decodedBuffer.duration * SAMPLE_RATE));
    const offlineCtx = new OfflineCtx(1, targetLength, SAMPLE_RATE);

    const source = offlineCtx.createBufferSource();
    source.buffer = decodedBuffer;
    source.connect(offlineCtx.destination);
    source.start(0);

    const rendered = await offlineCtx.startRendering();
    const monoData = rendered.getChannelData(0);

    return {
        samples: new Float32Array(monoData),
        durationSec: rendered.duration || decodedBuffer.duration || 1
    };
}

async function getOrCreateOnnxSession(modelRecord) {
    if (typeof ort === "undefined") {
        throw new Error("ONNX engine (ort) is not loaded.");
    }

    if (ort.env && ort.env.wasm) {
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.simd = true;
        ort.env.wasm.wasmPaths = new URL("./ort/", document.baseURI).href;
    }

    const signature = `${modelRecord.name}:${modelRecord.size}:${modelRecord.savedAt}`;
    if (cachedOrtSession && cachedSessionSignature === signature) {
        return cachedOrtSession;
    }

    const modelBytes = new Uint8Array(await modelRecord.blob.arrayBuffer());
    const session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"]
    });

    cachedOrtSession = session;
    cachedSessionSignature = signature;
    return session;
}

function buildLyricWords(lyricsText) {
    const words = [];
    const lines = lyricsText.split(/\r?\n/);

    lines.forEach((rawLine, idx) => {
        const lineNumber = idx + 1;
        const tokens = rawLine.trim().split(/\s+/).filter(Boolean);
        tokens.forEach((token, wIdx) => {
            words.push({
                line: lineNumber,
                word_index: wIdx + 1,
                text: token,
                romanized: token
            });
        });
    });

    return words;
}

function computeWordTimingsFromModelOrAudio(words, durationSec, emissionsTensor) {
    const totalWords = words.length;
    const safeDuration = Math.max(0.5, Number(durationSec) || totalWords * 0.5);

    let weights = null;
    if (emissionsTensor && emissionsTensor.data && emissionsTensor.dims && emissionsTensor.dims.length >= 2) {
        const dims = emissionsTensor.dims;
        const frames = dims[dims.length - 2];
        const classes = dims[dims.length - 1];
        const data = emissionsTensor.data;

        if (frames > 0 && classes > 1) {
            const frameScores = new Float64Array(frames);
            for (let t = 0; t < frames; t++) {
                let maxVal = -Infinity;
                let secondMax = -Infinity;
                const offset = t * classes;
                for (let c = 1; c < Math.min(classes, 28); c++) {
                    const v = data[offset + c];
                    if (v > maxVal) {
                        secondMax = maxVal;
                        maxVal = v;
                    } else if (v > secondMax) {
                        secondMax = v;
                    }
                }
                const margin = Number.isFinite(maxVal)
                    ? Math.max(0.05, maxVal - (Number.isFinite(secondMax) ? secondMax : 0))
                    : 0.1;
                frameScores[t] = margin;
            }

            weights = new Float64Array(totalWords);
            for (let w = 0; w < totalWords; w++) {
                const startFrame = Math.floor((w * frames) / totalWords);
                const endFrame = Math.max(startFrame + 1, Math.floor(((w + 1) * frames) / totalWords));
                let sum = 0;
                for (let f = startFrame; f < Math.min(frames, endFrame); f++) {
                    sum += frameScores[f];
                }
                weights[w] = Math.max(0.25, sum);
            }
        }
    }

    if (!weights) {
        weights = new Float64Array(totalWords);
        for (let w = 0; w < totalWords; w++) {
            weights[w] = Math.max(0.4, words[w].text.length);
        }
    }

    let totalWeight = 0;
    for (let w = 0; w < totalWords; w++) {
        totalWeight += weights[w];
    }

    const usableStart = Math.min(0.15, safeDuration * 0.02);
    const usableSpan = Math.max(0.4, safeDuration - usableStart - 0.1);

    let cursor = usableStart;
    return words.map((word, index) => {
        const share = (weights[index] / totalWeight) * usableSpan;
        const start = Number(cursor.toFixed(3));
        const end = Number(Math.min(safeDuration, cursor + Math.max(0.12, share)).toFixed(3));
        cursor = end;

        return {
            line: word.line,
            word_index: word.word_index,
            text: word.text,
            romanized: word.romanized,
            start,
            end: end > start ? end : Number((start + 0.15).toFixed(3))
        };
    });
}


// ===== EMISSIONS CACHE + BACKGROUND PRECOMPUTE =====
// ከባዱ ስራ (ሞዴሉ ድምጹን መተንተን) ግጥም አይፈልግም፤ ስለዚህ ዘፈን እንደተመረጠ በጀርባ ይሰራና ይቀመጣል።
const emissionJobs = new Map(); // fileKey -> Promise
const emissionListeners = new Map(); // fileKey -> Set<callback>
let wakeLockHandle = null;

function songFileKey(file) {
    return `${file.name}:${file.size}:${file.lastModified || 0}`;
}

async function acquireWakeLock() {
    try {
        if (navigator.wakeLock && !wakeLockHandle) {
            wakeLockHandle = await navigator.wakeLock.request("screen");
            wakeLockHandle.addEventListener("release", () => { wakeLockHandle = null; });
        }
    } catch (e) { /* ignore */ }
}
function releaseWakeLock() {
    try { if (wakeLockHandle) wakeLockHandle.release(); } catch (e) { /* ignore */ }
    wakeLockHandle = null;
}

async function idbGet(key) {
    const db = await openModelDB();
    return new Promise((resolve, reject) => {
        const req = db.transaction(MODEL_STORE_NAME, "readonly").objectStore(MODEL_STORE_NAME).get(key);
        req.onsuccess = () => resolve(req.result || null);
        req.onerror = () => reject(req.error);
    });
}
async function idbPut(key, value) {
    const db = await openModelDB();
    return new Promise((resolve, reject) => {
        const req = db.transaction(MODEL_STORE_NAME, "readwrite").objectStore(MODEL_STORE_NAME).put(value, key);
        req.onsuccess = () => resolve();
        req.onerror = () => reject(req.error);
    });
}

function formatETA(sec) {
    sec = Math.max(0, Math.round(sec));
    return sec >= 60 ? `${Math.floor(sec / 60)}ደ ${sec % 60}ሰ` : `${sec}ሰ`;
}

// ለአንድ ዘፈን emissions ይሰጣል (ካለ ከ cache፣ ከሌለ ያሰላል፤ በሂደት ላይ ከሆነ ያንኑ ይጠብቃል)
function getEmissionsForSong(file, onStatus) {
    const key = songFileKey(file);
    if (!emissionListeners.has(key)) emissionListeners.set(key, new Set());
    const listeners = emissionListeners.get(key);
    if (onStatus) listeners.add(onStatus);
    const say = (msg) => listeners.forEach((fn) => { try { fn(msg); } catch (e) { /* ignore */ } });
    if (emissionJobs.has(key)) return emissionJobs.get(key);

    const job = (async () => {
        const cached = await idbGet(`emis:${key}`).catch(() => null);
        if (cached && cached.buf && cached.frames > 0) {
            return { emissions: new Float32Array(cached.buf), frames: cached.frames, samplesLength: cached.samplesLength };
        }

        const modelRecord = await getSavedModelRecord();
        if (!modelRecord || !modelRecord.blob) {
            throw new Error("ሞዴል አልተገኘም። 'Save MMS Model' እንደገና ንካ።");
        }
        await ensureOrt();
        await acquireWakeLock();
        try {
            say("ድምጹን በማዘጋጀት ላይ...");
            const decoded = await decodeAudioTo16kMono(file);
            say("ሞዴሉን በመጫን ላይ... (የመጀመሪያ ጊዜ ይቆያል)");
            const session = await getOrCreateOnnxSession(modelRecord);

            const t0 = performance.now();
            const { emissions, frames } = await LyrivoAlign.computeEmissions(
                session, ort, decoded.samples,
                (done, total) => {
                    const elapsed = (performance.now() - t0) / 1000;
                    const eta = elapsed / done * (total - done);
                    say(`ድምጹን በመተንተን ላይ... ${done}/${total} · የቀረው ~${formatETA(eta)}`);
                }
            );
            const result = { emissions, frames, samplesLength: decoded.samples.length };
            idbPut(`emis:${key}`, {
                buf: emissions.buffer.slice(0), frames, samplesLength: result.samplesLength,
                savedAt: new Date().toISOString()
            }).catch(() => {});
            return result;
        } finally {
            releaseWakeLock();
        }
    })();

    emissionJobs.set(key, job);
    job.catch(() => emissionJobs.delete(key)); // ከተሳካ በ memory ይቆያል፤ ካልተሳካ እንደገና መሞከር ይቻላል
    return job;
}

function startBackgroundEmissions(file) {
    if (!file) return;
    getSavedModelRecord().then((rec) => {
        if (!rec) return;
        getEmissionsForSong(file, (msg) => {
            if (uploadStatus && !generateTimingsBtn?.disabled) uploadStatus.textContent = `ዳራ ላይ: ${msg}`;
        }).then(() => {
            if (uploadStatus && !generateTimingsBtn?.disabled) {
                uploadStatus.textContent = "✓ ድምጹ ተተንትኗል — አሁን ግጥሙን ጽፈው Generate ይንኩ (ወዲያው ያልቃል)።";
            }
        }).catch(() => {});
    }).catch(() => {});
}

if (songFileInput) {
    songFileInput.addEventListener("change", () => {
        const f = songFileInput.files?.[0];
        if (f) startBackgroundEmissions(f);
    });
}

// ===== OFFLINE BUTTON HANDLERS =====
if (uploadSongBtn && songFileInput) {
    uploadSongBtn.addEventListener("click", async () => {
        const file = songFileInput.files?.[0];
        if (!file) {
            if (uploadStatus) uploadStatus.textContent = "እባክህ የድምጽ ፋይል (MP3/WAV) ምረጥ።";
            return;
        }

        if (songFilenameInput && !songFilenameInput.value.trim()) {
            songFilenameInput.value = file.name;
            songFilenameInput.dispatchEvent(new Event("change"));
        }

        try {
            await saveSongToDevice(getProjectKeyName(), file);
            if (uploadStatus) {
                uploadStatus.textContent =
                    `ተቀምጧል (Offline): ${file.name} (${formatMB(file.size)})`;
            }
        } catch (e) {
            if (uploadStatus) uploadStatus.textContent = `ዘፈኑን ማስቀመጥ አልተቻለም: ${e.message}`;
        }
    });
}

if (saveLyricsBtn && lyricsTextInput) {
    saveLyricsBtn.addEventListener("click", () => {
        const lyrics = lyricsTextInput.value.trim();
        if (!lyrics) {
            if (lyricsStatus) lyricsStatus.textContent = "እባክህ ግጥም (Lyrics) አስገባ።";
            return;
        }

        const keyName = getProjectKeyName();
        localStorage.setItem(`lyrivo_lyrics_${keyName}`, lyrics);
        const lineCount = lyrics.split(/\r?\n/).filter(l => l.trim()).length;

        if (lyricsStatus) {
            lyricsStatus.textContent =
                `ተቀምጧል (Offline): ${lineCount} የግጥም መስመሮች (${keyName})።`;
        }
    });
}

if (loadTimingsBtn) {
    loadTimingsBtn.addEventListener("click", () => {
        const keyName = getProjectKeyName();
        const found = restorePhrases(keyName);

        if (!found) {
            if (connectionStatus) {
                connectionStatus.textContent =
                    `ለ "${keyName}" የተቀመጠ timing አልተገኘም። Generate Word Timings ን ይጫኑ።`;
            }
            return;
        }

        renderPhrases();
        const totalWords = phrases.reduce((sum, p) => sum + p.words.length, 0);
        if (connectionStatus) {
            connectionStatus.textContent =
                `ተጭኗል (Offline): ${totalWords} Words እና ${phrases.length} Phrases።`;
        }
    });
}

const studioLink = document.getElementById("studioLink");
if (studioLink) {
    studioLink.addEventListener("click", () => {
        savePhrases();
        const keyName = getProjectKeyName();
        studioLink.href = `./studio.html?filename=${encodeURIComponent(keyName)}`;
    });
}

if (generateTimingsBtn) {
    generateTimingsBtn.addEventListener("click", async () => {
        if (timingGenerationStatus) {
            timingGenerationStatus.textContent = "በመጀመር ላይ...";
        }

        const audioFile = songFileInput?.files?.[0];
        const lyrics = lyricsTextInput?.value.trim() || "";

        if (!audioFile) {
            if (timingGenerationStatus) {
                timingGenerationStatus.textContent = "እባክህ መጀመሪያ Song File (MP3/WAV) ምረጥ።";
            }
            return;
        }

        if (!lyrics) {
            if (timingGenerationStatus) {
                timingGenerationStatus.textContent = "እባክህ Song Lyrics አስገባ።";
            }
            return;
        }

        try {
            await LyrivoAlign.loadFidelTable("./fidel_table.json");
        } catch (e) {
            if (timingGenerationStatus) timingGenerationStatus.textContent = `ስህተት: ${e.message}`;
            return;
        }
        const words = LyrivoAlign.buildWords(lyrics);
        if (words.length === 0) {
            if (timingGenerationStatus) {
                timingGenerationStatus.textContent = "በግጥሙ ውስጥ ምንም ቃላት አልተገኙም።";
            }
            return;
        }

        generateTimingsBtn.disabled = true;

        try {
            if (songFilenameInput && !songFilenameInput.value.trim()) {
                songFilenameInput.value = audioFile.name;
            }
            const keyName = getProjectKeyName();
            localStorage.setItem(`lyrivo_lyrics_${keyName}`, lyrics);

            if (timingGenerationStatus) {
                timingGenerationStatus.textContent = "1/3 ድምጹን በማዘጋጀት ላይ...";
            }

            saveSongToDevice(getProjectKeyName(), audioFile).catch(() => {});
            const setStatus = (msg) => {
                if (timingGenerationStatus) timingGenerationStatus.textContent = `1/2 ${msg}`;
            };
            const { emissions, frames, samplesLength } = await getEmissionsForSong(audioFile, setStatus);
            const samples = { length: samplesLength };

            if (timingGenerationStatus) {
                timingGenerationStatus.textContent = "2/2 የቃላት ሰዓቶችን በማስላት ላይ...";
            }
            await new Promise((r) => setTimeout(r, 30));

            const wordTimings = LyrivoAlign.alignEmissions(emissions, frames, words, samples.length);

            nextPhraseId = 1;
            phrases = wordTimings.map(w => ({
                id: nextPhraseId++,
                words: [w],
                start: w.start,
                end: w.end
            }));

            savePhrases();
            renderPhrases();

            if (timingGenerationStatus) {
                timingGenerationStatus.textContent =
                    `ተሳክቷል! ${wordTimings.length} Words እና ${phrases.length} Phrases ተዘጋጅተዋል።`;
            }
        } catch (error) {
            if (timingGenerationStatus) {
                timingGenerationStatus.textContent = `ስህተት: ${error.message}`;
            }
        } finally {
            generateTimingsBtn.disabled = false;
        }
    });
}

// Initial restore
const initialKey = getProjectKeyName();
if (initialKey && restorePhrases(initialKey)) {
    renderPhrases();
} else {
    renderPhrases();
}
refreshSavedModelStatus();
