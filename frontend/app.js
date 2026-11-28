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

// Optional MMS (.onnx) model upload UI elements
const modelFileInput = document.getElementById("modelFile");
const loadModelBtn = document.getElementById("loadModelBtn");
const modelStatus = document.getElementById("modelStatus");

let artistPhotoData = "";
let loadedModelMeta = null;

// ===== LOCAL STORAGE HELPERS =====
function savePhrases() {
    const filename = songFilenameInput.value.trim();
    if (!filename || phrases.length === 0) return;

    const key = `lyrivo_phrases_${filename}`;
    localStorage.setItem(key, JSON.stringify(phrases));
}

function metadataKey(filename) {
    return `lyrivo_metadata_${filename}`;
}

function saveSongMetadata() {
    const filename = songFilenameInput.value.trim();
    if (!filename) return;

    localStorage.setItem(metadataKey(filename), JSON.stringify({
        title: songTitleInput.value.trim(),
        artist: artistNameInput.value.trim(),
        photo: artistPhotoData
    }));
}

function loadSongMetadata(filename) {
    const saved = localStorage.getItem(metadataKey(filename));
    if (!saved) return;

    try {
        const data = JSON.parse(saved);
        songTitleInput.value = data.title || "";
        artistNameInput.value = data.artist || "";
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
    const key = `lyrivo_phrases_${filename}`;
    const saved = localStorage.getItem(key);
    if (!saved) return false;

    try {
        const restored = JSON.parse(saved);
        if (!Array.isArray(restored)) return false;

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
    const record = {
        name: file.name,
        size: file.size,
        savedAt: new Date().toISOString(),
        blob: file
    };

    return new Promise((resolve, reject) => {
        const tx = db.transaction(MODEL_STORE_NAME, "readwrite");
        const store = tx.objectStore(MODEL_STORE_NAME);
        const req = store.put(record, MODEL_RECORD_KEY);
        req.onsuccess = () => resolve(record);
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
                "No MMS (.onnx) model uploaded yet. Select mms_fa_dynamic_int8.onnx.";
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
            if (modelStatus) {
                modelStatus.textContent = "እባክህ መጀመሪያ የ .onnx ሞዴል ፋይል ምረጥ።";
            }
            return;
        }

        if (!file.name.toLowerCase().endsWith(".onnx")) {
            if (modelStatus) {
                modelStatus.textContent = "የ .onnx ፋይል ብቻ ምረጥ (ለምሳሌ mms_fa_dynamic_int8.onnx)።";
            }
            return;
        }

        loadModelBtn.disabled = true;
        if (modelStatus) {
            modelStatus.textContent =
                `${file.name} (${formatMB(file.size)}) ወደ ስልኩ ማከማቻ በማስቀመጥ ላይ...`;
        }

        try {
            const saved = await saveModelToDevice(file);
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
            if (modelStatus) {
                modelStatus.textContent = `Model Save Error: ${error.message}`;
            }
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
        clearSongMetadataForm();
        const filename = songFilenameInput.value.trim();
        if (filename) loadSongMetadata(filename);
    });
}

// ===== PHRASE & TIMING MANAGEMENT =====
function updateWordCount() {
    if (!wordCountElement) return;
    const totalWords = phrases.reduce(
        (total, phrase) => total + phrase.words.length,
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

// ===== NO-API-KEY ACTIONS =====
if (loadTimingsBtn) {
    loadTimingsBtn.addEventListener("click", async () => {
        const filename = songFilenameInput?.value.trim() || "";

        if (!filename) {
            if (connectionStatus) connectionStatus.textContent = "Song Filename አስገባ።";
            return;
        }

        if (!/^[0-9a-f]{32}\.(mp3|wav)$/.test(filename)) {
            if (connectionStatus) connectionStatus.textContent = "የSong Filename ቅርጽ ትክክል አይደለም።";
            return;
        }

        loadTimingsBtn.disabled = true;
        if (connectionStatus) connectionStatus.textContent = "Word Timings በመጫን ላይ...";

        try {
            const response = await fetch(`/lyrics/${encodeURIComponent(filename)}`, {
                method: "GET"
            });

            if (!response.ok) {
                throw new Error(`Server Error: ${response.status}`);
            }

            const data = await response.json();
            if (!Array.isArray(data.word_timings)) {
                throw new Error("Word Timings አልተገኙም።");
            }

            nextPhraseId = 1;
            phrases = data.word_timings.map(word => ({
                id: nextPhraseId++,
                words: [word],
                start: word.start,
                end: word.end
            }));

            restorePhrases(filename);
            savePhrases();
            renderPhrases();

            const totalWords = phrases.reduce(
                (total, phrase) => total + phrase.words.length,
                0
            );

            if (connectionStatus) {
                connectionStatus.textContent =
                    `ተሳክቷል! ${totalWords} Words እና ${phrases.length} Phrases ተጭነዋል።`;
            }

            const timingCheck = checkPhraseTiming();
            if (timingCheck.invalidPhrases.length > 0 || timingCheck.overlaps.length > 0) {
                showTimingWarnings();
            }
        } catch (error) {
            if (connectionStatus) connectionStatus.textContent = error.message;
        } finally {
            loadTimingsBtn.disabled = false;
        }
    });
}

const studioLink = document.getElementById("studioLink");
if (studioLink) {
    studioLink.addEventListener("click", (event) => {
        const filename = songFilenameInput?.value.trim() || "";
        if (filename) {
            studioLink.href = `./studio.html?filename=${encodeURIComponent(filename)}`;
        }
    });
}

if (uploadSongBtn && songFileInput) {
    uploadSongBtn.addEventListener("click", async () => {
        const file = songFileInput.files?.[0];

        if (!file) {
            if (uploadStatus) uploadStatus.textContent = "እባክህ Song File ምረጥ።";
            return;
        }

        const extension = file.name.split(".").pop().toLowerCase();
        if (!["mp3", "wav"].includes(extension)) {
            if (uploadStatus) uploadStatus.textContent = "MP3 ወይም WAV ፋይል ብቻ ይምረጡ።";
            return;
        }

        if (file.size > 50 * 1024 * 1024) {
            if (uploadStatus) uploadStatus.textContent = "ፋይሉ ከ50 MB መብለጥ የለበትም።";
            return;
        }

        const formData = new FormData();
        formData.append("file", file);

        uploadSongBtn.disabled = true;
        if (uploadStatus) uploadStatus.textContent = "ዘፈኑ በመጫን ላይ...";

        try {
            const response = await fetch("/upload", {
                method: "POST",
                body: formData
            });

            const data = await response.json();
            if (!response.ok) {
                throw new Error(data.detail || `Server Error: ${response.status}`);
            }

            if (songFilenameInput) {
                songFilenameInput.value = data.saved_filename;
                songFilenameInput.dispatchEvent(new Event("change"));
            }

            if (uploadStatus) {
                uploadStatus.textContent =
                    `ተሳክቷል! ${data.original_filename || file.name}`;
            }
        } catch (error) {
            if (uploadStatus) uploadStatus.textContent = `Upload Error: ${error.message}`;
        } finally {
            uploadSongBtn.disabled = false;
        }
    });
}

if (saveLyricsBtn && lyricsTextInput) {
    saveLyricsBtn.addEventListener("click", async () => {
        const filename = songFilenameInput?.value.trim() || "";
        const lyrics = lyricsTextInput.value.trim();

        if (!filename || !lyrics) {
            if (lyricsStatus) {
                lyricsStatus.textContent = "Song Filename እና Lyrics ሁሉንም አስገባ።";
            }
            return;
        }

        if (!/^[0-9a-f]{32}\.(mp3|wav)$/.test(filename)) {
            if (lyricsStatus) lyricsStatus.textContent = "Song Filename ትክክል አይደለም።";
            return;
        }

        saveLyricsBtn.disabled = true;
        if (lyricsStatus) lyricsStatus.textContent = "Lyrics በማስቀመጥ ላይ...";

        try {
            const response = await fetch(`/lyrics/${encodeURIComponent(filename)}`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ lyrics })
            });

            const data = await response.json();
            if (!response.ok) {
                throw new Error(data.detail || `Server Error: ${response.status}`);
            }

            if (lyricsStatus) {
                lyricsStatus.textContent =
                    `ተሳክቷል! ${data.lines} የግጥም መስመሮች ተቀምጠዋል።`;
            }
        } catch (error) {
            if (lyricsStatus) lyricsStatus.textContent = `Save Error: ${error.message}`;
        } finally {
            saveLyricsBtn.disabled = false;
        }
    });
}

if (generateTimingsBtn) {
    generateTimingsBtn.addEventListener("click", async () => {
        const filename = songFilenameInput?.value.trim() || "";
        const lyrics = lyricsTextInput?.value.trim() || "";

        if (!filename || !lyrics) {
            if (timingGenerationStatus) {
                timingGenerationStatus.textContent = "Song Filename እና Lyrics ማስገባት አለብህ።";
            }
            return;
        }

        if (!/^[0-9a-f]{32}\.(mp3|wav)$/.test(filename)) {
            if (timingGenerationStatus) {
                timingGenerationStatus.textContent = "የSong Filename ቅርጽ ትክክል አይደለም።";
            }
            return;
        }

        const savedModel = await getSavedModelRecord();
        if (!savedModel && timingGenerationStatus) {
            timingGenerationStatus.textContent =
                "ማሳሰቢያ፦ MMS (.onnx) ፋይል ገና አልተጫነም؛ local alignment ን በመሞከር ላይ...";
        }

        generateTimingsBtn.disabled = true;
        if (timingGenerationStatus) {
            timingGenerationStatus.textContent = "Lyrics በማስቀመጥ ላይ...";
        }

        try {
            const saveResponse = await fetch(`/lyrics/${encodeURIComponent(filename)}`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ lyrics })
            });

            if (!saveResponse.ok) {
                throw new Error(`Lyrics Save Error: ${saveResponse.status}`);
            }

            if (timingGenerationStatus) {
                timingGenerationStatus.textContent =
                    "Local MMS_FA Word Timings በማመንጨት ላይ... እባክህ ጠብቅ።";
            }

            const response = await fetch(
                `/generate-timings-local/${encodeURIComponent(filename)}`,
                { method: "POST" }
            );

            const result = await response.json();
            if (!response.ok) {
                throw new Error(result.detail || `Local Error: ${response.status}`);
            }

            if (timingGenerationStatus) {
                timingGenerationStatus.textContent =
                    `ተሳክቷል! ${result.total_words} Words ተመንጭተዋል። በመጫን ላይ...`;
            }

            if (loadTimingsBtn) loadTimingsBtn.click();
        } catch (error) {
            if (timingGenerationStatus) {
                timingGenerationStatus.textContent = `ስህተት: ${error.message}`;
            }
        } finally {
            generateTimingsBtn.disabled = false;
        }
    });
}

renderPhrases();
refreshSavedModelStatus();
