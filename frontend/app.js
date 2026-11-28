let phrases = [];
let nextPhraseId = 1;

function savePhrases() {
    const filename = songFilenameInput.value.trim();

    if (!filename || phrases.length === 0) return;

    const key = `lyrivo_phrases_${filename}`;

    localStorage.setItem(key, JSON.stringify(phrases));
}


const songTitleInput = document.getElementById("songTitle");
const artistNameInput = document.getElementById("artistName");
const artistPhotoInput = document.getElementById("artistPhoto");
const artistPhotoPreview = document.getElementById("artistPhotoPreview");

let artistPhotoData = "";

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

        if (artistPhotoData) {
            artistPhotoPreview.src = artistPhotoData;
            artistPhotoPreview.hidden = false;
        } else {
            artistPhotoPreview.removeAttribute("src");
            artistPhotoPreview.hidden = true;
        }
    } catch (error) {
        console.warn("Could not load song metadata:", error);
    }
}

[songTitleInput, artistNameInput].forEach(input => {
    input.addEventListener("input", saveSongMetadata);
});

artistPhotoInput.addEventListener("change", () => {
    const file = artistPhotoInput.files?.[0];
    if (!file) return;

    if (!file.type.startsWith("image/")) {
        connectionStatus.textContent = "Please select an image file.";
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

            artistPhotoPreview.src = artistPhotoData;
            artistPhotoPreview.hidden = false;
            saveSongMetadata();
            connectionStatus.textContent = "Artist photo saved.";
        };
        image.onerror = () => {
            connectionStatus.textContent = "Could not read the selected image.";
        };
        image.src = reader.result;
    };
    reader.readAsDataURL(file);
});


function clearSongMetadataForm() {
    songTitleInput.value = "";
    artistNameInput.value = "";
    artistPhotoInput.value = "";
    artistPhotoData = "";
    artistPhotoPreview.removeAttribute("src");
    artistPhotoPreview.hidden = true;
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

const phraseList = document.getElementById("phraseList");
const wordCountElement = document.getElementById("wordCount");

function updateWordCount() {
    const totalWords = phrases.reduce(
        (total, phrase) => total + phrase.words.length,
        0
    );

    wordCountElement.textContent =
        `${totalWords} Words · ${phrases.length} Phrases`;
}
const mergeSelectedBtn = document.getElementById("mergeSelectedBtn");
const loadTimingsBtn = document.getElementById("loadTimingsBtn");
const songFilenameInput = document.getElementById("songFilename");
const apiKeyInput = document.getElementById("apiKey");
const connectionStatus = document.getElementById("connectionStatus");

songFilenameInput.addEventListener("change", () => {
    clearSongMetadataForm();
    const filename = songFilenameInput.value.trim();
    if (filename) loadSongMetadata(filename);
});

function formatTime(seconds) {
    return Number(seconds).toFixed(2);
}

function renderPhrases() {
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
                connectionStatus.textContent =
                    "Error: Start Time 0 ወይም ከዚያ በላይ፣ End Time ደግሞ ከStart መብለጥ አለበት።";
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

    if (targetIndex < 0 || targetIndex >= phrases.length) {
        return;
    }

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
    const selectedIndexes = Array.from(
        phraseList.querySelectorAll(".phrase-select:checked")
    )
        .map(box => Number(box.dataset.index))
        .sort((a, b) => a - b);

    if (selectedIndexes.length < 2) {
        connectionStatus.textContent = "ቢያንስ ሁለት Phrase ምረጥ።";
        return;
    }

    for (let i = 1; i < selectedIndexes.length; i++) {
        if (selectedIndexes[i] !== selectedIndexes[i - 1] + 1) {
            connectionStatus.textContent =
                "ተያያዥ Phrase-ዎችን ብቻ መምረጥ ትችላለህ።";
            return;
        }
    }

    const first = selectedIndexes[0];
    const last = selectedIndexes[selectedIndexes.length - 1];

    if (selectedIndexes.slice(1).some(index => phrases[index].newStanza)) {
        connectionStatus.textContent =
            "የተለያዩ አንቀጾችን በአንድ Merge ማድረግ አይቻልም።";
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

    if (index === -1 || phrases[index].words.length < 2) {
        return;
    }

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

mergeSelectedBtn.addEventListener("click", mergeSelectedPhrases);

loadTimingsBtn.addEventListener("click", async () => {
    const filename = songFilenameInput.value.trim();
    const apiKey = apiKeyInput.value;

    if (!filename || !apiKey) {
        connectionStatus.textContent =
            "Song Filename እና API Key አስገባ።";
        return;
    }

    if (!/^[0-9a-f]{32}\.(mp3|wav)$/.test(filename)) {
        connectionStatus.textContent =
            "የSong Filename ቅርጽ ትክክል አይደለም።";
        return;
    }

    loadTimingsBtn.disabled = true;
    connectionStatus.textContent = "Word Timings በመጫን ላይ...";

    try {
        const response = await fetch(
            `/lyrics/${encodeURIComponent(filename)}`,
            {
                method: "GET",
                headers: {
                    "X-API-Key": apiKey
                }
            }
        );

        if (!response.ok) {
            throw new Error(
                response.status === 401
                    ? "API Key ትክክል አይደለም።"
                    : `Server Error: ${response.status}`
            );
        }

        const data = await response.json();

        if (!Array.isArray(data.word_timings)) {
            throw new Error("Word Timings በBackend ውስጥ አልተገኙም።");
        }

        nextPhraseId = 1;

        phrases = data.word_timings.map(word => ({
            id: nextPhraseId++,
            words: [word],
            start: word.start,
            end: word.end
        }));

        const restored = restorePhrases(filename);
        savePhrases();

        renderPhrases();

        const totalWords = phrases.reduce(
            (total, phrase) => total + phrase.words.length,
            0
        );

        connectionStatus.textContent =
            `ተሳክቷል! ${totalWords} Words እና ${phrases.length} Phrases ተጭነዋል።`;

        const timingCheck = checkPhraseTiming();

        if (timingCheck.invalidPhrases.length > 0 ||
            timingCheck.overlaps.length > 0) {
            showTimingWarnings();
        }

    } catch (error) {
        connectionStatus.textContent = error.message;
    } finally {
        loadTimingsBtn.disabled = false;
    }
});

renderPhrases();

const studioLink = document.getElementById("studioLink");

if (studioLink) {
    studioLink.addEventListener("click", (event) => {
        const filename = songFilenameInput.value.trim();

        if (filename) {
            studioLink.href = `/studio?filename=${encodeURIComponent(filename)}`;
        } else {
            event.preventDefault();
            connectionStatus.textContent = "Please enter a song filename first.";
        }
    });
}


// ===== LYRIVO_UPLOAD_AND_LYRICS =====
const songFileInput = document.getElementById("songFile");
const uploadSongBtn = document.getElementById("uploadSongBtn");
const uploadStatus = document.getElementById("uploadStatus");
const lyricsTextInput = document.getElementById("lyricsText");
const saveLyricsBtn = document.getElementById("saveLyricsBtn");
const lyricsStatus = document.getElementById("lyricsStatus");

uploadSongBtn.addEventListener("click", async () => {
    const file = songFileInput.files?.[0];
    const apiKey = apiKeyInput.value.trim();

    if (!file || !apiKey) {
        uploadStatus.textContent = "Song File እና API Key አስገባ።";
        return;
    }

    const extension = file.name.split(".").pop().toLowerCase();
    if (!["mp3", "wav"].includes(extension)) {
        uploadStatus.textContent = "MP3 ወይም WAV ፋይል ብቻ ይምረጡ።";
        return;
    }

    if (file.size > 50 * 1024 * 1024) {
        uploadStatus.textContent = "ፋይሉ ከ50 MB መብለጥ የለበትም።";
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    uploadSongBtn.disabled = true;
    uploadStatus.textContent = "ዘፈኑ በመጫን ላይ...";

    try {
        const response = await fetch("/upload", {
            method: "POST",
            headers: { "X-API-Key": apiKey },
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || `Server Error: ${response.status}`);
        }

        songFilenameInput.value = data.saved_filename;
        songFilenameInput.dispatchEvent(new Event("change"));

        uploadStatus.textContent =
            `Upload ተሳክቷል! ${data.original_filename || file.name}`;

    } catch (error) {
        uploadStatus.textContent = `Upload Error: ${error.message}`;
    } finally {
        uploadSongBtn.disabled = false;
    }
});

saveLyricsBtn.addEventListener("click", async () => {
    const filename = songFilenameInput.value.trim();
    const apiKey = apiKeyInput.value.trim();
    const lyrics = lyricsTextInput.value.trim();

    if (!filename || !apiKey || !lyrics) {
        lyricsStatus.textContent =
            "Song Filename፣ API Key እና Lyrics ሁሉንም አስገባ።";
        return;
    }

    if (!/^[0-9a-f]{32}\.(mp3|wav)$/.test(filename)) {
        lyricsStatus.textContent = "Song Filename ትክክል አይደለም።";
        return;
    }

    saveLyricsBtn.disabled = true;
    lyricsStatus.textContent = "Lyrics በማስቀመጥ ላይ...";

    try {
        const response = await fetch(
            `/lyrics/${encodeURIComponent(filename)}`,
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                    "X-API-Key": apiKey
                },
                body: JSON.stringify({ lyrics })
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || `Server Error: ${response.status}`);
        }

        lyricsStatus.textContent =
            `ተሳክቷል! ${data.lines} የግጥም መስመሮች ተቀምጠዋል።`;

    } catch (error) {
        lyricsStatus.textContent = `Save Error: ${error.message}`;
    } finally {
        saveLyricsBtn.disabled = false;
    }
});
// ===== END LYRIVO_UPLOAD_AND_LYRICS =====


// ===== LYRIVO_GENERATE_TIMINGS =====
const generateTimingsBtn = document.getElementById("generateTimingsBtn");
const timingGenerationStatus = document.getElementById("timingGenerationStatus");

generateTimingsBtn.addEventListener("click", async () => {
    const filename = songFilenameInput.value.trim();
    const apiKey = apiKeyInput.value;
    const lyrics = document.getElementById("lyricsText").value.trim();

    if (!filename || !apiKey || !lyrics) {
        timingGenerationStatus.textContent =
            "Song Filename, API Key እና Lyrics ማስገባት አለብህ።";
        return;
    }

    if (!/^[0-9a-f]{32}\.(mp3|wav)$/.test(filename)) {
        timingGenerationStatus.textContent =
            "የSong Filename ቅርጽ ትክክል አይደለም።";
        return;
    }

    generateTimingsBtn.disabled = true;
    timingGenerationStatus.textContent =
        "Lyrics በማስቀመጥ ላይ...";

    try {
        const saveResponse = await fetch(
            `/lyrics/${encodeURIComponent(filename)}`,
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                    "X-API-Key": apiKey
                },
                body: JSON.stringify({ lyrics })
            }
        );

        if (!saveResponse.ok) {
            throw new Error(`Lyrics Save Error: ${saveResponse.status}`);
        }

        timingGenerationStatus.textContent =
            "MMS_FA Word Timings በማመንጨት ላይ... እባክህ ጠብቅ።";

        let response;
        let result;

        // 1. Try local ONNX first
        timingGenerationStatus.textContent =
            "Local ONNX Word Timings በማመንጨት ላይ... እባክህ ጠብቅ።";

        response = await fetch(
            `/generate-timings-local/${encodeURIComponent(filename)}`,
            {
                method: "POST",
                headers: { "X-API-Key": apiKey }
            }
        );

        result = await response.json();

        // 2. If local alignment fails, try Colab fallback
        if (!response.ok) {
            const localError = result.detail || `Local Error: ${response.status}`;

            timingGenerationStatus.textContent =
                "Local ONNX አልተሳካም፤ Colab fallback በመሞከር ላይ...";

            response = await fetch(
                `/generate-timings/${encodeURIComponent(filename)}`,
                {
                    method: "POST",
                    headers: { "X-API-Key": apiKey }
                }
            );

            result = await response.json();

            if (!response.ok) {
                throw new Error(
                    `Local: ${localError} | Colab: ${result.detail || response.status}`
                );
            }
        }

        timingGenerationStatus.textContent =
            `ተሳክቷል! ${result.total_words} Words ተመንጭተዋል። በመጫን ላይ...`;

        loadTimingsBtn.click();

    } catch (error) {
        timingGenerationStatus.textContent =
            `ስህተት: ${error.message}`;
    } finally {
        generateTimingsBtn.disabled = false;
    }
});
