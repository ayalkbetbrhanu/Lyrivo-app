const themes = {
    Teal: {
        background: "#001a1a",
        card: "#004747",
        text: "#ffffff",
        highlight: "#00d8d8",
        accent: "#00d4d4"
    },
    Emerald: {
        background: "#071b16",
        card: "#103329",
        text: "#effff6",
        highlight: "#35e6a0",
        accent: "#23845e"
    },
    Royal: {
        background: "#101126",
        card: "#242448",
        text: "#f5f2ff",
        highlight: "#8c7cff",
        accent: "#6559c9"
    },
    Gold: {
        background: "#1b1710",
        card: "#352a18",
        text: "#fff8e8",
        highlight: "#f3c45e",
        accent: "#a77b32"
    },
    Ocean: {
        background: "#00121f",
        card: "#0a3a5c",
        text: "#eaf8ff",
        highlight: "#46c9ff",
        accent: "#2a9fd8"
    },
    Sunset: {
        background: "#1a0c05",
        card: "#5c2a14",
        text: "#fff4ea",
        highlight: "#ff9a4d",
        accent: "#e0803a"
    },
    Ruby: {
        background: "#1a0508",
        card: "#4d0f1c",
        text: "#fff0f2",
        highlight: "#ff5c7a",
        accent: "#d63a5c"
    },
    Midnight: {
        background: "#070a1a",
        card: "#17224d",
        text: "#eef2ff",
        highlight: "#8fa8ff",
        accent: "#5d7be0"
    },
    Rose: {
        background: "#190b14",
        card: "#4a1f3a",
        text: "#fff1f8",
        highlight: "#ff8fc7",
        accent: "#e070b0"
    },
    Habesha: {
        background: "#0b1407",
        card: "#1c3a1a",
        text: "#fffbe8",
        highlight: "#ffd34d",
        accent: "#c9a227"
    },
    Neon: {
        background: "#0f0620",
        card: "#3a1566",
        text: "#fbf2ff",
        highlight: "#d57bff",
        accent: "#b05cf0"
    },
    Graphite: {
        background: "#0b0b0d",
        card: "#26272c",
        text: "#ffffff",
        highlight: "#d7dae0",
        accent: "#8a8f99"
    }
};

const colorNames = {
    background: "Background",
    card: "Card",
    text: "Text",
    highlight: "Highlight",
    accent: "Accent"
};

let selectedTheme = "Teal";
let currentColors = { ...themes.Teal };
let savedAnimation = "none";
let savedSpeed = "1";

const themeList = document.getElementById("themeList");
const colorControls = document.getElementById("colorControls");
const animationControls = document.getElementById("animationControls");
const videoCanvas = document.getElementById("videoCanvas");
const previewCard = document.querySelector(".preview-card");
const previewRise = document.getElementById("previewRise");
const previewMotion = document.getElementById("previewMotion");
const previewLyrics = document.getElementById("previewLyrics");
const previewSongTitle = document.getElementById("previewSongTitle");
const previewArtistName = document.getElementById("previewArtistName");
const previewArtistPhoto = document.getElementById("previewArtistPhoto");
const previewLabel = document.querySelector(".music-category");
const previewHighlight = document.querySelector(".preview-highlight");
const previewStatus = document.getElementById("previewStatus");

// Wrap the avatar in a ring so the photo can be grayscale while the ring keeps its colour.
(function wrapAvatar() {
    const img = previewArtistPhoto;
    if (!img || !img.parentElement || img.parentElement.classList.contains("avatar-ring")) return;
    const ring = document.createElement("div");
    ring.className = "avatar-ring no-photo";
    img.replaceWith(ring);
    ring.appendChild(img);
})();

function updateAvatarPlaceholder() {
    const ring = document.querySelector(".avatar-ring");
    if (ring && previewArtistPhoto) {
        ring.classList.toggle("no-photo", !previewArtistPhoto.getAttribute("src"));
    }
}

// Fit long song titles / artist names inside the header and keep the tail line next to the title.
function fitSongHeader() {
    const title = document.querySelector(".card-song-title");
    const tail = document.querySelector(".song-title-tail");
    const artist = document.querySelector(".card-artist-name");

    if (title) {
        title.style.fontSize = "";
        const maxTitle = 470;
        const natural = title.offsetWidth;
        if (natural > maxTitle) {
            title.style.fontSize = `${(44 * maxTitle / natural).toFixed(1)}px`;
        }
        if (tail) {
            tail.style.left = `${title.offsetLeft + title.offsetWidth + 10}px`;
            tail.style.top = `${title.offsetTop + title.offsetHeight / 2 + 4}px`;
        }
    }

    if (artist) {
        artist.style.fontSize = "";
        const maxArtist = 540;
        const natural = artist.offsetWidth;
        if (natural > maxArtist) {
            artist.style.fontSize = `${(26 * maxArtist / natural).toFixed(1)}px`;
        }
    }
}

// Shrink a lyric line a little if it would run past the card edge.
function fitLyricLines() {
    if (!previewLyrics) return;
    const maxWidth = 640;
    previewLyrics.querySelectorAll(".lyric-line").forEach(line => {
        const phrases = line.querySelectorAll(".lyric-phrase");
        phrases.forEach(p => { p.style.fontSize = ""; });
        const natural = line.scrollWidth;
        if (natural > maxWidth) {
            const size = (27 * maxWidth / natural).toFixed(1);
            phrases.forEach(p => { p.style.fontSize = `${size}px`; });
        }
    });
}

const studioParams = new URLSearchParams(window.location.search);
const studioFilename = studioParams.get("filename");

const CARD_W = 760;
const CARD_H = 1500;

function computeQuadMatrix(q) {
    const src = [[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]];
    const A = [], b = [];

    for (let i = 0; i < 4; i++) {
        const [x, y] = src[i];
        const [u, v] = q[i];
        A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
        b.push(u);
        A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
        b.push(v);
    }

    for (let c = 0; c < 8; c++) {
        let pivot = c;
        for (let r = c + 1; r < 8; r++) {
            if (Math.abs(A[r][c]) > Math.abs(A[pivot][c])) pivot = r;
        }
        [A[c], A[pivot]] = [A[pivot], A[c]];
        [b[c], b[pivot]] = [b[pivot], b[c]];

        for (let r = 0; r < 8; r++) {
            if (r === c) continue;
            const factor = A[r][c] / A[c][c];
            for (let k = c; k < 8; k++) A[r][k] -= factor * A[c][k];
            b[r] -= factor * b[c];
        }
    }

    const h = b.map((value, i) => value / A[i][i]);
    return `matrix3d(${[
        h[0], h[3], 0, h[6],
        h[1], h[4], 0, h[7],
        0, 0, 1, 0,
        h[2], h[5], 0, 1
    ].join(",")})`;
}

function updatePreviewScale() {
    if (!videoCanvas) return;
    const scale = videoCanvas.clientWidth / 1080;
    videoCanvas.style.setProperty("--preview-scale", scale);
}

function applyReferencePerspective() {
    if (!previewCard) return;
    previewCard.style.transformOrigin = "top left";
    previewCard.style.transform = computeQuadMatrix([
        [120, 465], [880, 768], [1002, 2174], [160, 2414]
    ]);
}

function loadSongMetadataForStudio() {
    if (!studioFilename) return;

    try {
        const saved = localStorage.getItem(`lyrivo_metadata_${studioFilename}`);
        if (!saved) return;

        const data = JSON.parse(saved);
        if (previewSongTitle) previewSongTitle.textContent = data.title || "Song Title";
        if (previewArtistName) previewArtistName.textContent = data.artist || "Artist Name";

        if (previewArtistPhoto) {
            if (data.photo) {
                previewArtistPhoto.src = data.photo;
            } else {
                previewArtistPhoto.removeAttribute("src");
            }
        }
    } catch (error) {
        console.error("Could not load song metadata:", error);
    }
}

function saveStudioSettings() {
    localStorage.setItem("lyrivo_studio_settings", JSON.stringify({
        selectedTheme,
        colors: currentColors,
        animation: document.getElementById("animationType")?.value ?? savedAnimation,
        speed: document.getElementById("animationSpeed")?.value ?? savedSpeed
    }));
}

function applyColors() {
    if (videoCanvas) {
        videoCanvas.style.background = currentColors.background;
        videoCanvas.style.setProperty("--canvas-glow", currentColors.card);
        videoCanvas.style.setProperty("--canvas-mid", currentColors.background);
    }

    if (previewCard) {
        previewCard.style.background = currentColors.card;
        previewCard.style.backgroundImage =
            "linear-gradient(175deg, rgba(255, 255, 255, 0.04) 0%, rgba(0, 0, 0, 0.18) 100%)";
        previewCard.style.borderColor = `${currentColors.accent}57`;
    }

    if (previewLyrics) {
        previewLyrics.style.color = currentColors.text;
        previewLyrics.style.setProperty("--stanza-accent", currentColors.highlight);
    }

    if (previewLabel) {
        previewLabel.style.color = currentColors.highlight;
    }

    if (previewHighlight) {
        previewHighlight.style.background = "transparent";
        previewHighlight.style.borderColor = "rgba(255, 255, 255, 0.98)";
        previewHighlight.style.boxShadow =
            `0 0 10px rgba(255, 255, 255, 0.28), 0 0 22px ${currentColors.highlight}55`;
    }

    const category = document.querySelector(".music-category");
    const avatar = document.querySelector(".artist-avatar");
    const songTitle = document.querySelector(".card-song-title");
    const artistName = document.querySelector(".card-artist-name");
    const titleTail = document.querySelector(".song-title-tail");
    const divider = document.querySelector(".card-divider");
    const tabs = document.querySelectorAll(".card-tabs span");

    if (category) {
        category.style.color = currentColors.highlight;
        category.style.textShadow = "none";
    }

    const ring = document.querySelector(".avatar-ring");
    if (ring) {
        ring.style.setProperty("--ring-a", currentColors.highlight);
        ring.style.setProperty("--ring-b", currentColors.accent);
    }

    if (songTitle) {
        songTitle.style.color = currentColors.text;
        songTitle.style.textShadow = "none";
    }

    if (artistName) {
        artistName.style.color = currentColors.text;
        artistName.style.textShadow = "none";
    }

    if (titleTail) {
        titleTail.style.background = currentColors.highlight;
        titleTail.style.boxShadow = "none";
    }

    if (divider) {
        divider.querySelectorAll("span").forEach(line => {
            line.style.background = currentColors.accent;
            line.style.boxShadow = `0 0 7px ${currentColors.highlight}`;
        });

        const diamond = divider.querySelector("i");
        if (diamond) {
            diamond.style.borderColor = currentColors.accent;
            diamond.style.boxShadow = `0 0 8px ${currentColors.highlight}`;
        }
    }

    tabs.forEach(tab => {
        tab.style.borderColor = currentColors.accent;
        tab.style.boxShadow = `0 0 9px ${currentColors.highlight}66`;

        if (tab.classList.contains("active")) {
            tab.style.background = currentColors.highlight;
            tab.style.color = currentColors.background;
            tab.style.borderColor = currentColors.text;
            tab.style.boxShadow = "none";
        } else {
            tab.style.background = "transparent";
            tab.style.color = currentColors.text;
        }
    });
}

function renderThemes() {
    if (!themeList) return;
    themeList.innerHTML = "";

    Object.keys(themes).forEach(name => {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = name;
        button.style.cssText = `
            margin: 4px;
            padding: 9px 14px;
            border: 1px solid ${themes[name].highlight};
            border-radius: 7px;
            background: ${themes[name].background};
            color: ${themes[name].text};
            cursor: pointer;
        `;
        button.addEventListener("click", () => {
            selectedTheme = name;
            currentColors = { ...themes[name] };
            renderThemes();
            renderColorControls();
            applyColors();
            saveStudioSettings();
        });

        if (name === selectedTheme) {
            button.style.outline = "2px solid #ffffff";
        }

        themeList.appendChild(button);
    });
}

function renderColorControls() {
    if (!colorControls) return;
    colorControls.innerHTML = "";

    Object.entries(colorNames).forEach(([key, label]) => {
        const wrapper = document.createElement("div");
        wrapper.style.cssText = `
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            margin: 12px 0;
            color: #d9f5f7;
            font-size: 13px;
        `;

        const text = document.createElement("label");
        text.textContent = label;

        const input = document.createElement("input");
        input.type = "color";
        input.value = currentColors[key];
        input.setAttribute("aria-label", label);
        input.style.cssText = `
            width: 48px;
            height: 32px;
            padding: 2px;
            background: transparent;
            border: 1px solid #28616b;
            border-radius: 6px;
            cursor: pointer;
        `;

        input.addEventListener("input", () => {
            currentColors[key] = input.value;
            applyColors();
            saveStudioSettings();
        });

        wrapper.append(text, input);
        colorControls.appendChild(wrapper);
    });
}

function renderAnimationControls() {
    if (!animationControls) return;
    animationControls.innerHTML = `
        <label for="animationType">Animation Style</label>
        <select id="animationType" style="
            display:block;
            width:100%;
            margin:8px 0 16px;
            padding:10px;
            color:#e8f5f7;
            background:#102b32;
            border:1px solid #28616b;
            border-radius:7px;
        ">
            <option value="none">None</option>
            <option value="float">Floating Card</option>
            <option value="pulse">Soft Pulse</option>
        </select>
        <label for="animationSpeed">Animation Speed</label>
        <input id="animationSpeed" type="range"
            min="0.5" max="2" step="0.1" value="${savedSpeed}"
            style="display:block;width:100%;margin-top:10px;">
    `;

    const typeSelect = document.getElementById("animationType");
    const speedInput = document.getElementById("animationSpeed");
    if (typeSelect) {
        typeSelect.value = savedAnimation;
        typeSelect.addEventListener("change", applyAnimation);
    }
    if (speedInput) {
        speedInput.addEventListener("input", applyAnimation);
    }
}

function applyAnimation() {
    if (!previewMotion) return;
    const type = document.getElementById("animationType")?.value ?? savedAnimation;
    const speed = Number(document.getElementById("animationSpeed")?.value ?? savedSpeed) || 1;
    savedAnimation = type;
    savedSpeed = String(speed);

    previewMotion.style.animation = "none";
    previewMotion.style.animationPlayState = "running";
    if (type === "float") {
        previewMotion.style.animation = `lyrivoFloat ${3 / speed}s ease-in-out infinite`;
    } else if (type === "pulse") {
        previewMotion.style.animation = `lyrivoPulse ${2 / speed}s ease-in-out infinite`;
    }

    saveStudioSettings();
}

function loadStudioSettings() {
    try {
        const saved = JSON.parse(localStorage.getItem("lyrivo_studio_settings"));
        if (!saved) return;

        if (themes[saved.selectedTheme]) {
            selectedTheme = saved.selectedTheme;
            currentColors = { ...themes[selectedTheme] };
        }

        if (saved.colors && typeof saved.colors === "object") {
            Object.keys(colorNames).forEach(key => {
                if (/^#[0-9a-fA-F]{6}$/.test(saved.colors[key] || "")) {
                    currentColors[key] = saved.colors[key];
                }
            });
        }

        if (typeof saved.animation === "string") {
            savedAnimation = saved.animation;
        }
        if (saved.speed !== undefined) {
            savedSpeed = String(saved.speed);
        }
    } catch (error) {
        console.warn("Could not load Studio settings:", error);
    }
}

document.getElementById("resetThemeBtn")?.addEventListener("click", () => {
    currentColors = { ...themes[selectedTheme] };
    savedAnimation = "none";
    savedSpeed = "1";
    renderColorControls();
    applyColors();
    const typeEl = document.getElementById("animationType");
    const speedEl = document.getElementById("animationSpeed");
    if (typeEl) typeEl.value = "none";
    if (speedEl) speedEl.value = "1";
    applyAnimation();
});

const animationStyle = document.createElement("style");
animationStyle.textContent = `
    @keyframes lyrivoFloat {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-14px); }
    }

    @keyframes lyrivoPulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.04); }
    }
`;
document.head.appendChild(animationStyle);

loadStudioSettings();
applyReferencePerspective();
updatePreviewScale();
window.addEventListener("resize", () => {
    updatePreviewScale();
    highlightUnits = null;
    if (typeof updatePhraseFromAudio === "function") {
        updatePhraseFromAudio();
    }
});

renderThemes();
renderColorControls();
renderAnimationControls();
applyColors();
applyAnimation();

const studioApiKey = document.getElementById("studioApiKey");
const connectAudioBtn = document.getElementById("connectAudioBtn");
const studioAudio = document.getElementById("studioAudio");
const audioStatus = document.getElementById("audioStatus");

loadSongMetadataForStudio();
updateAvatarPlaceholder();
fitSongHeader();
if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => {
        fitSongHeader();
        fitLyricLines();
        highlightUnits = null;
    });
}

let studioPhrases = [];
let studioAudioUrl = null;
let highlightAnimationFrame = null;
let highlightUnits = null;

function loadStudioPhraseData() {
    if (!studioFilename) return;

    try {
        const saved = localStorage.getItem(`lyrivo_phrases_${studioFilename}`);
        const phrases = JSON.parse(saved || "null");
        if (!Array.isArray(phrases)) return;

        studioPhrases = phrases
            .filter(phrase =>
                Array.isArray(phrase.words) &&
                Number.isFinite(Number(phrase.start)) &&
                Number.isFinite(Number(phrase.end))
            )
            .sort((a, b) => Number(a.start) - Number(b.start));
        renderStudioLyrics();
    } catch (error) {
        console.error("Could not prepare phrase timings:", error);
    }
}

function renderStudioLyrics() {
    if (!previewLyrics) return;
    previewLyrics.replaceChildren();

    // Words per line cycle: 4, 5, 3, 4, 5, 3 ... (a phrase is never split)
    const LINE_WORD_TARGETS = [4, 5, 3];
    let stanza = null;
    let line = null;
    let lineWords = 0;
    let lineNumber = 0;

    studioPhrases.forEach((phrase, index) => {
        const newStanza = !stanza || (index > 0 && phrase.newStanza === true);
        if (newStanza) {
            stanza = document.createElement("div");
            stanza.className = "lyric-stanza";
            previewLyrics.appendChild(stanza);
            line = null;
            lineNumber = 0;
        }

        const wordCount = Math.max(1, phrase.words.length);
        const target = LINE_WORD_TARGETS[lineNumber % LINE_WORD_TARGETS.length];

        if (!line || lineWords + wordCount > target) {
            if (line) lineNumber++;
            line = document.createElement("div");
            line.className = "lyric-line";
            stanza.appendChild(line);
            lineWords = 0;
        } else {
            line.append(" ");
        }
        lineWords += wordCount;

        const group = document.createElement("span");
        group.className = "lyric-phrase";
        group.dataset.phraseIndex = String(index);

        phrase.words.forEach((word, wordIndex) => {
            if (wordIndex > 0) group.append(" ");

            const wordSpan = document.createElement("span");
            wordSpan.className = "lyric-word";
            wordSpan.textContent = word.text || "";
            group.appendChild(wordSpan);
        });

        line.appendChild(group);
    });

    fitLyricLines();
    highlightUnits = null;
    if (previewHighlight) previewHighlight.style.opacity = "0";
}

function updateCameraMotion() {
    if (!studioAudio || !previewRise || !videoCanvas) return;
    const duration = studioAudio.duration;
    if (!Number.isFinite(duration) || duration <= 0) return;

    const progress = Math.max(
        0,
        Math.min(1, studioAudio.currentTime / duration)
    );

    const designScale = videoCanvas.clientWidth / 1080;
    const cameraY = (210 - 885 * progress) * designScale;
    previewRise.style.translate = `0 ${cameraY.toFixed(2)}px`;
}

const HIGHLIGHT_MODE = "phrase";
const HOP_SECONDS = { phrase: 0.45, word: 0.18 };
const PILL_HEIGHT = 36;
const PILL_PADDING = 9;
const PILL_OPEN_SECONDS = 0.4;
const PILL_CLOSE_SECONDS = 0.5;

function getWordHighlightBox(element) {
    if (!element || !previewMotion) return null;
    let x = 0;
    let y = 0;
    let node = element;

    while (node && node !== previewMotion) {
        x += node.offsetLeft;
        y += node.offsetTop;
        node = node.offsetParent;
    }

    if (node !== previewMotion) return null;

    return {
        x: x - PILL_PADDING,
        y: y + (element.offsetHeight - PILL_HEIGHT) / 2,
        width: element.offsetWidth + PILL_PADDING * 2
    };
}

function buildHighlightUnits() {
    if (!previewLyrics) return [];
    const groups = previewLyrics.querySelectorAll(".lyric-phrase");
    const wordElements = previewLyrics.querySelectorAll(".lyric-word");
    const units = [];

    if (HIGHLIGHT_MODE === "word") {
        let wordIndex = 0;
        studioPhrases.forEach(phrase => {
            phrase.words.forEach(word => {
                units.push({
                    start: Number(word.start),
                    end: Number(word.end),
                    element: wordElements[wordIndex++]
                });
            });
        });
    } else {
        studioPhrases.forEach((phrase, index) => {
            units.push({
                start: Number(phrase.start),
                end: Number(phrase.end),
                element: groups[index]
            });
        });
    }

    return units.filter(unit =>
        unit.element &&
        Number.isFinite(unit.start) &&
        Number.isFinite(unit.end)
    );
}

function easeOut(p) {
    const q = Math.max(0, Math.min(1, p));
    return 1 - (1 - q) * (1 - q);
}

function computePillBox(time) {
    const units = highlightUnits;
    if (!units || !units.length) return null;

    const hop = HOP_SECONDS[HIGHLIGHT_MODE] || 0.45;
    const first = units[0];
    const last = units[units.length - 1];

    if (time < first.start) {
        const opening = (time - (first.start - PILL_OPEN_SECONDS)) / PILL_OPEN_SECONDS;
        if (opening <= 0) return null;

        const box = getWordHighlightBox(first.element);
        if (!box) return null;

        const k = easeOut(opening);
        return {
            x: box.x + box.width * (1 - k) / 2,
            y: box.y,
            width: box.width * k
        };
    }

    let index = 0;
    while (index + 1 < units.length && units[index + 1].start <= time) index++;

    const current = units[index];
    const currentBox = getWordHighlightBox(current.element);
    if (!currentBox) return null;

    if (index === units.length - 1) {
        const closing = (time - last.end) / PILL_CLOSE_SECONDS;
        if (closing >= 1) return null;
        if (closing > 0) {
            const k = 1 - easeOut(closing);
            return {
                x: currentBox.x + currentBox.width * (1 - k) / 2,
                y: currentBox.y,
                width: currentBox.width * k
            };
        }
        return currentBox;
    }

    const next = units[index + 1];
    const hopStart = Math.max(next.start - hop, current.start + 0.1);
    const hopLength = Math.max(0.05, next.start - hopStart);

    if (time <= hopStart) return currentBox;

    const nextBox = getWordHighlightBox(next.element);
    if (!nextBox) return currentBox;

    const k = easeOut((time - hopStart) / hopLength);

    return {
        x: currentBox.x + (nextBox.x - currentBox.x) * k,
        y: currentBox.y + (nextBox.y - currentBox.y) * k,
        width: currentBox.width + (nextBox.width - currentBox.width) * k
    };
}

function showPill(box) {
    if (!previewHighlight) return;
    if (!box || box.width < 2) {
        previewHighlight.style.opacity = "0";
        return;
    }
    previewHighlight.style.height = `${PILL_HEIGHT}px`;
    previewHighlight.style.width = `${box.width}px`;
    previewHighlight.style.transform = `translate(${box.x}px, ${box.y}px)`;
    previewHighlight.style.opacity = box.width < 30 ? String(box.width / 30) : "1";
}

function updatePhraseFromAudio() {
    updateCameraMotion();
    if (!studioAudio || !previewLyrics) return;
    const currentTime = studioAudio.currentTime;
    const groups = previewLyrics.querySelectorAll(".lyric-phrase");

    const activePhraseIndex = studioPhrases.findIndex(phrase =>
        currentTime >= Number(phrase.start) &&
        currentTime <= Number(phrase.end)
    );

    groups.forEach((group, index) => {
        group.classList.toggle("active", index === activePhraseIndex);
    });

    if (previewStatus && studioPhrases.length) {
        if (activePhraseIndex !== -1) {
            previewStatus.textContent = `Phrase ${activePhraseIndex + 1} / ${studioPhrases.length}`;
        } else if (!studioAudio.paused) {
            previewStatus.textContent = `Playing · ${studioPhrases.length} phrases`;
        }
    }

    if (!studioPhrases.length || !groups.length) return;
    if (!highlightUnits) highlightUnits = buildHighlightUnits();

    showPill(computePillBox(currentTime));
}

function runHighlightAnimation() {
    updatePhraseFromAudio();

    if (studioAudio && !studioAudio.paused && !studioAudio.ended) {
        highlightAnimationFrame = requestAnimationFrame(runHighlightAnimation);
    } else {
        highlightAnimationFrame = null;
    }
}

function stopHighlightAnimation() {
    if (highlightAnimationFrame !== null) {
        cancelAnimationFrame(highlightAnimationFrame);
        highlightAnimationFrame = null;
    }
}

function openStudioDB() {
    return new Promise((resolve, reject) => {
        const req = indexedDB.open("LyrivoOfflineDB", 1);
        req.onupgradeneeded = () => {
            const db = req.result;
            if (!db.objectStoreNames.contains("models")) db.createObjectStore("models");
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error || new Error("ማከማቻውን መክፈት አልተቻለም"));
    });
}

async function loadSongFromDevice() {
    if (!studioFilename) {
        if (audioStatus) audioStatus.textContent = "የዘፈን ስም አልተገኘም — ከ Lyrics Editor ተመልሰህ ክፈት";
        return;
    }
    if (connectAudioBtn) connectAudioBtn.disabled = true;
    if (audioStatus) audioStatus.textContent = "ዘፈኑን በማምጣት ላይ...";

    try {
        const db = await openStudioDB();
        const record = await new Promise((resolve, reject) => {
            const req = db.transaction("models", "readonly").objectStore("models").get(`song:${studioFilename}`);
            req.onsuccess = () => resolve(req.result || null);
            req.onerror = () => reject(req.error);
        });
        if (!record || !record.blob || !record.blob.size) {
            throw new Error("ዘፈኑ በስልኩ ውስጥ አልተገኘም — በ Lyrics Editor 'Upload Song' ንካ");
        }

        if (studioAudioUrl) URL.revokeObjectURL(studioAudioUrl);
        studioAudioUrl = URL.createObjectURL(record.blob);
        studioAudio.src = studioAudioUrl;
        studioAudio.load();

        loadStudioPhraseData();

        if (audioStatus) audioStatus.textContent = `Song ready · ${studioPhrases.length} timed phrases`;
        if (previewStatus) {
            previewStatus.textContent = studioPhrases.length
                ? `Ready · ${studioPhrases.length} phrases`
                : "No phrases found";
        }
        updatePhraseFromAudio();
    } catch (error) {
        console.error("Song load error:", error);
        if (audioStatus) audioStatus.textContent = error.message;
    } finally {
        if (connectAudioBtn) connectAudioBtn.disabled = false;
    }
}

connectAudioBtn?.addEventListener("click", loadSongFromDevice);
loadSongFromDevice();

studioAudio?.addEventListener("timeupdate", updatePhraseFromAudio);
studioAudio?.addEventListener("seeked", updatePhraseFromAudio);
studioAudio?.addEventListener("play", () => {
    stopHighlightAnimation();
    runHighlightAnimation();
});
studioAudio?.addEventListener("pause", () => {
    stopHighlightAnimation();
    updatePhraseFromAudio();
});

document.getElementById("playPreviewBtn")?.addEventListener("click", async () => {
    if (!studioAudio?.src) {
        if (audioStatus) audioStatus.textContent = "ዘፈኑ ገና አልተጫነም";
        applyAnimation();
        if (previewStatus) previewStatus.textContent = "Preview animation playing";
        return;
    }
    try {
        await studioAudio.play();
        stopHighlightAnimation();
        runHighlightAnimation();
        applyAnimation();
        if (previewStatus) previewStatus.textContent = "Song playing";
    } catch (error) {
        if (audioStatus) audioStatus.textContent = "Could not play audio: " + error.message;
    }
});

document.getElementById("pausePreviewBtn")?.addEventListener("click", () => {
    if (studioAudio && !studioAudio.paused) {
        studioAudio.pause();
    }
    stopHighlightAnimation();
    updatePhraseFromAudio();
    if (previewMotion) previewMotion.style.animationPlayState = "paused";
    if (previewStatus) previewStatus.textContent = "Preview paused";
});

studioAudio?.addEventListener("ended", () => {
    stopHighlightAnimation();
    if (previewStatus) previewStatus.textContent = "Song finished";
    updatePhraseFromAudio();
});

window.addEventListener("beforeunload", () => {
    if (studioAudioUrl) {
        URL.revokeObjectURL(studioAudioUrl);
    }
});
