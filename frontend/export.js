/* Lyrivo Studio - 3D video export (export-v1)
 *
 * Draws the lyrics card to a canvas, projects it with the same 4-corner
 * perspective as the preview (WebGL2), and records canvas + song audio with
 * WebCodecs (H.264 + AAC, exact 30 fps) with a MediaRecorder fallback. Needs studio.js first.
 */
(function () {
    "use strict";

    const CARD_W = 760;
    const CARD_H = 1500;
    const STAGE_W = 1080;
    const STAGE_H = 1920;
    const QUAD = [[120, 465], [880, 768], [1002, 2174], [160, 2414]];
    const MARGIN = 8;          // transparent margin around the card texture (smooth edges)
    const SHADOW_PAD = 160;    // padding of the blurred shadow texture
    const FPS = 30;

    let exporting = false;
    let cancelRequested = false;
    let allowSlowExport = false;

    /* ------------------------------------------------------------ UI */

    const controls = document.querySelector(".preview-controls");
    if (!controls) return;

    const exportBtn = document.createElement("button");
    exportBtn.id = "exportVideoBtn";
    exportBtn.type = "button";
    exportBtn.textContent = "Export Video";

    const qualitySelect = document.createElement("select");
    qualitySelect.id = "exportQuality";
    qualitySelect.setAttribute("aria-label", "Video quality");
    qualitySelect.style.cssText =
        "padding:10px;color:#e8f5f7;background:#12343c;border:1px solid #28616b;border-radius:8px;";
    qualitySelect.innerHTML =
        '<option value="1">1080 x 1920</option><option value="0.6667">720 x 1280</option>';

    controls.append(qualitySelect, exportBtn);
    controls.style.flexWrap = "wrap";

    const progressWrap = document.createElement("div");
    progressWrap.style.cssText =
        "display:none;margin:14px auto 0;max-width:360px;text-align:center;font-size:13px;color:#8ba9af;";
    progressWrap.innerHTML =
        '<div style="height:8px;background:#12343c;border-radius:6px;overflow:hidden;">' +
        '<div id="exportBar" style="height:100%;width:0%;background:#43d9e8;"></div></div>' +
        '<p id="exportMsg" style="margin:8px 0 0;"></p>';
    controls.insertAdjacentElement("afterend", progressWrap);

    const exportBar = progressWrap.querySelector("#exportBar");
    const exportMsg = progressWrap.querySelector("#exportMsg");

    function setMessage(text) {
        exportMsg.textContent = text;
        progressWrap.style.display = "block";
    }

    exportBtn.addEventListener("click", () => {
        if (exporting) {
            cancelRequested = true;
            return;
        }
        startExport().catch(error => {
            console.error("Export failed:", error);
            setMessage("Export failed: " + (error && error.message ? error.message : error));
            endUi();
        });
    });

    function endUi() {
        exporting = false;
        cancelRequested = false;
        allowSlowExport = false;
        exportBtn.textContent = "Export Video";
        qualitySelect.disabled = false;
    }

    /* --------------------------------------------------- small helpers */

    function hexToRgb(hex) {
        const h = String(hex).replace("#", "");
        const n = parseInt(h.length === 3 ? h.split("").map(c => c + c).join("") : h.slice(0, 6), 16);
        return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }

    function rgba(hex, alpha) {
        const [r, g, b] = hexToRgb(hex);
        return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }

    function roundRectPath(ctx, x, y, w, h, r) {
        const radius = Math.min(r, w / 2, h / 2);
        ctx.beginPath();
        ctx.moveTo(x + radius, y);
        ctx.arcTo(x + w, y, x + w, y + h, radius);
        ctx.arcTo(x + w, y + h, x, y + h, radius);
        ctx.arcTo(x, y + h, x, y, radius);
        ctx.arcTo(x, y, x + w, y, radius);
        ctx.closePath();
    }

    // Position of an element inside the card (border-box coordinates).
    function cardPos(el) {
        let x = previewCard.clientLeft;
        let y = previewCard.clientTop;
        let node = el;
        while (node && node !== previewCard) {
            x += node.offsetLeft;
            y += node.offsetTop;
            node = node.offsetParent;
        }
        return node === previewCard ? { x, y } : null;
    }

    function fontOf(el) {
        const cs = getComputedStyle(el);
        return `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
    }

    // 3x3 homography mapping the card rectangle to the quad (column-major for WebGL).
    function solveHomography(dst) {
        const src = [[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]];
        const A = [];
        const b = [];
        for (let i = 0; i < 4; i++) {
            const [x, y] = src[i];
            const [u, v] = dst[i];
            A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
            A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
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
                const f = A[r][c] / A[c][c];
                for (let k = c; k < 8; k++) A[r][k] -= f * A[c][k];
                b[r] -= f * b[c];
            }
        }
        const h = b.map((value, i) => value / A[i][i]);
        return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1]; // row-major
    }

    function invert3(m) {
        const [a, b, c, d, e, f, g, h, i] = m;
        const A = e * i - f * h;
        const B = -(d * i - f * g);
        const C = d * h - e * g;
        const det = a * A + b * B + c * C;
        const inv = [
            A, -(b * i - c * h), b * f - c * e,
            B, a * i - c * g, -(a * f - c * d),
            C, -(a * h - b * g), a * e - b * d
        ].map(v => v / det);
        return inv; // row-major
    }

    function toColumnMajor(m) {
        return new Float32Array([m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]);
    }

    /* --------------------------------------------- stage background */

    function drawStageBackground(width, height) {
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext("2d");
        const W = width;
        const H = height;
        const glow = currentColors.card;
        const mid = currentColors.background;

        ctx.fillStyle = currentColors.background;
        ctx.fillRect(0, 0, W, H);

        // The preview overlays these three layers at 90% opacity.
        const layer = document.createElement("canvas");
        layer.width = W;
        layer.height = H;
        const lc = layer.getContext("2d");

        // linear-gradient(155deg, glow 0%, mid 46%, #000 96%)
        const ang = 155 * Math.PI / 180;
        const dx = Math.sin(ang);
        const dy = -Math.cos(ang);
        const len = Math.abs(W * Math.sin(ang)) + Math.abs(H * Math.cos(ang));
        const lin = lc.createLinearGradient(
            W / 2 - dx * len / 2, H / 2 - dy * len / 2,
            W / 2 + dx * len / 2, H / 2 + dy * len / 2
        );
        lin.addColorStop(0, glow);
        lin.addColorStop(0.46, mid);
        lin.addColorStop(0.96, "#000000");
        lc.fillStyle = lin;
        lc.fillRect(0, 0, W, H);

        // radial-gradient(circle at 22% 18%, glow 0%, transparent 62%)
        const gx = W * 0.22;
        const gy = H * 0.18;
        const gr = Math.hypot(W * 0.78, H * 0.82);
        const rad = lc.createRadialGradient(gx, gy, 0, gx, gy, gr);
        rad.addColorStop(0, glow);
        rad.addColorStop(0.62, rgba(glow, 0));
        lc.fillStyle = rad;
        lc.fillRect(0, 0, W, H);

        // radial-gradient(ellipse at 50% 42%, transparent 38%, rgba(0,0,0,.72) 100%)
        lc.save();
        lc.translate(W * 0.5, H * 0.42);
        lc.scale(W * 0.5 * Math.SQRT2, H * 0.58 * Math.SQRT2);
        const vig = lc.createRadialGradient(0, 0, 0, 0, 0, 1);
        vig.addColorStop(0.38, "rgba(0, 0, 0, 0)");
        vig.addColorStop(1, "rgba(0, 0, 0, 0.72)");
        lc.fillStyle = vig;
        lc.fillRect(-2, -2, 4, 4);
        lc.restore();

        ctx.globalAlpha = 0.9;
        ctx.drawImage(layer, 0, 0);
        ctx.globalAlpha = 1;
        return canvas;
    }

    /* ------------------------------------------------- card texture */

    function drawCardTexture(scale) {
        const canvas = document.createElement("canvas");
        canvas.width = Math.ceil((CARD_W + MARGIN * 2) * scale);
        canvas.height = Math.ceil((CARD_H + MARGIN * 2) * scale);
        const ctx = canvas.getContext("2d");
        ctx.scale(scale, scale);
        ctx.translate(MARGIN, MARGIN);
        ctx.textBaseline = "middle";

        const hi = currentColors.highlight;
        const ac = currentColors.accent;

        // card body
        roundRectPath(ctx, 0, 0, CARD_W, CARD_H, 18);
        ctx.fillStyle = currentColors.card;
        ctx.fill();

        const ang = 175 * Math.PI / 180;
        const len = Math.abs(CARD_W * Math.sin(ang)) + Math.abs(CARD_H * Math.cos(ang));
        const dx = Math.sin(ang);
        const dy = -Math.cos(ang);
        const sheen = ctx.createLinearGradient(
            CARD_W / 2 - dx * len / 2, CARD_H / 2 - dy * len / 2,
            CARD_W / 2 + dx * len / 2, CARD_H / 2 + dy * len / 2
        );
        sheen.addColorStop(0, "rgba(255, 255, 255, 0.04)");
        sheen.addColorStop(1, "rgba(0, 0, 0, 0.18)");
        ctx.fillStyle = sheen;
        ctx.fill();

        roundRectPath(ctx, 1, 1, CARD_W - 2, CARD_H - 2, 17);
        ctx.lineWidth = 2;
        ctx.strokeStyle = rgba(ac, 0.34);
        ctx.stroke();

        // stanza lines
        previewLyrics.querySelectorAll(".lyric-stanza").forEach(stanza => {
            const p = cardPos(stanza);
            if (!p) return;
            const x = p.x - 28;
            const y = p.y + 2;
            const h = stanza.offsetHeight - 4;
            ctx.save();
            ctx.shadowColor = hi;
            ctx.shadowBlur = 8 * scale;
            const g = ctx.createLinearGradient(0, y, 0, y + h);
            g.addColorStop(0, hi);
            g.addColorStop(1, rgba(hi, 0));
            ctx.fillStyle = g;
            ctx.fillRect(x, y, 3, h);
            ctx.restore();
        });

        // artist avatar
        const ring = document.querySelector(".avatar-ring");
        const ringPos = ring && cardPos(ring);
        if (ringPos) {
            const cx = ringPos.x + ring.offsetWidth / 2;
            const cy = ringPos.y + ring.offsetHeight / 2;
            const R = ring.offsetWidth / 2;
            const ringA = ring.style.getPropertyValue("--ring-a") || hi;
            const ringB = ring.style.getPropertyValue("--ring-b") || ac;

            ctx.save();
            ctx.shadowColor = "rgba(0, 0, 0, 0.42)";
            ctx.shadowBlur = 20 * scale;
            ctx.shadowOffsetY = 8 * scale;
            const rg = ctx.createLinearGradient(cx - R, cy - R, cx + R, cy + R);
            rg.addColorStop(0, ringA);
            rg.addColorStop(1, ringB);
            ctx.fillStyle = rg;
            ctx.beginPath();
            ctx.arc(cx, cy, R, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();

            const r = R - 6;
            ctx.save();
            ctx.beginPath();
            ctx.arc(cx, cy, r, 0, Math.PI * 2);
            ctx.clip();

            const img = previewArtistPhoto;
            const hasPhoto = img && img.getAttribute("src") && img.complete && img.naturalWidth > 0;
            if (hasPhoto) {
                const side = Math.min(img.naturalWidth, img.naturalHeight);
                const sx = (img.naturalWidth - side) / 2;
                const sy = (img.naturalHeight - side) / 2;
                ctx.fillStyle = "#092b32";
                ctx.fillRect(cx - r, cy - r, r * 2, r * 2);
                ctx.filter = "grayscale(1)";
                ctx.drawImage(img, sx, sy, side, side, cx - r, cy - r, r * 2, r * 2);
                ctx.filter = "none";
            } else {
                ctx.fillStyle = "#0a2b30";
                ctx.fillRect(cx - r, cy - r, r * 2, r * 2);
                const pg = ctx.createRadialGradient(cx - r * 0.3, cy - r * 0.44, 0, cx, cy, r);
                pg.addColorStop(0, "rgba(255, 255, 255, 0.2)");
                pg.addColorStop(1, "rgba(0, 0, 0, 0.28)");
                ctx.fillStyle = pg;
                ctx.fillRect(cx - r, cy - r, r * 2, r * 2);
                ctx.fillStyle = "rgba(255, 255, 255, 0.6)";
                ctx.font = "76px sans-serif";
                ctx.textAlign = "center";
                ctx.fillText("♪", cx, cy + 4);
            }
            ctx.restore();
        }

        // header texts
        ctx.textAlign = "left";
        [".music-category", ".card-song-title", ".card-artist-name"].forEach(selector => {
            const el = document.querySelector(selector);
            const p = el && cardPos(el);
            if (!p) return;
            ctx.font = fontOf(el);
            ctx.fillStyle = getComputedStyle(el).color;
            ctx.fillText(el.textContent, p.x, p.y + el.offsetHeight / 2);
        });

        const tail = document.querySelector(".song-title-tail");
        const tailPos = tail && cardPos(tail);
        if (tailPos) {
            ctx.fillStyle = hi;
            ctx.fillRect(tailPos.x, tailPos.y, tail.offsetWidth, tail.offsetHeight);
        }

        // divider
        const divider = document.querySelector(".card-divider");
        if (divider) {
            ctx.save();
            ctx.shadowColor = hi;
            ctx.shadowBlur = 7 * scale;
            ctx.fillStyle = ac;
            divider.querySelectorAll("span").forEach(line => {
                const p = cardPos(line);
                if (p) ctx.fillRect(p.x, p.y, line.offsetWidth, line.offsetHeight);
            });
            const diamond = divider.querySelector("i");
            const dp = diamond && cardPos(diamond);
            if (dp) {
                ctx.shadowBlur = 8 * scale;
                ctx.translate(dp.x + diamond.offsetWidth / 2, dp.y + diamond.offsetHeight / 2);
                ctx.rotate(Math.PI / 4);
                ctx.lineWidth = 3;
                ctx.strokeStyle = ac;
                const s = diamond.offsetWidth - 3;
                ctx.strokeRect(-s / 2, -s / 2, s, s);
            }
            ctx.restore();
        }

        // tabs
        document.querySelectorAll(".card-tabs span").forEach(tab => {
            const p = cardPos(tab);
            if (!p) return;
            const cs = getComputedStyle(tab);
            const w = tab.offsetWidth;
            const h = tab.offsetHeight;
            const active = tab.classList.contains("active");

            ctx.save();
            if (active) {
                roundRectPath(ctx, p.x, p.y, w, h, 40);
                ctx.fillStyle = cs.backgroundColor;
                ctx.fill();
            } else {
                ctx.shadowColor = rgba(hi, 0.4);
                ctx.shadowBlur = 9 * scale;
            }
            roundRectPath(ctx, p.x + 1.5, p.y + 1.5, w - 3, h - 3, 38.5);
            ctx.lineWidth = 3;
            ctx.strokeStyle = cs.borderTopColor;
            ctx.stroke();
            ctx.restore();

            ctx.font = fontOf(tab);
            ctx.fillStyle = cs.color;
            ctx.textAlign = "center";
            ctx.fillText(tab.textContent, p.x + w / 2, p.y + h / 2 + 1);
        });

        // lyrics
        ctx.textAlign = "left";
        previewLyrics.querySelectorAll(".lyric-phrase").forEach(phrase => {
            const pp = cardPos(phrase);
            if (!pp) return;
            const cy = pp.y + phrase.offsetHeight / 2;
            phrase.querySelectorAll(".lyric-word").forEach(word => {
                const wp = cardPos(word);
                if (!wp) return;
                ctx.font = fontOf(word);
                ctx.fillStyle = getComputedStyle(word).color;
                ctx.fillText(word.textContent, wp.x, cy + 1);
            });
        });

        return canvas;
    }

    function drawShadowTexture(scale) {
        const sc = Math.max(0.5, scale * 0.5); // blurred, so half resolution is enough
        const canvas = document.createElement("canvas");
        canvas.width = Math.ceil((CARD_W + SHADOW_PAD * 2) * sc);
        canvas.height = Math.ceil((CARD_H + SHADOW_PAD * 2) * sc);
        const ctx = canvas.getContext("2d");
        ctx.scale(sc, sc);
        ctx.translate(SHADOW_PAD, SHADOW_PAD);
        ctx.filter = `blur(${45}px)`; // 90px CSS blur radius = 45px sigma
        ctx.fillStyle = "#000";
        roundRectPath(ctx, 0, 0, CARD_W, CARD_H, 18);
        ctx.fill();
        return canvas;
    }

    /* ------------------------------------------------------- WebGL */

    const VERTEX = `#version 300 es
in vec2 aPos;
out vec2 uv;
void main() {
    uv = vec2((aPos.x + 1.0) * 0.5, (1.0 - aPos.y) * 0.5);
    gl_Position = vec4(aPos, 0.0, 1.0);
}`;

    const FRAGMENT = `#version 300 es
precision highp float;
in vec2 uv;
out vec4 outColor;

uniform sampler2D uBg;
uniform sampler2D uCard;
uniform sampler2D uShadow;
uniform mat3 uInv;
uniform float uCam;
uniform vec4 uPill;
uniform float uPillA;
uniform vec3 uHi;

const float M = ${MARGIN}.0;
const float S = ${SHADOW_PAD}.0;
const vec2 CARD = vec2(${CARD_W}.0, ${CARD_H}.0);

vec3 toCard(vec2 s) {
    vec3 q = uInv * vec3(s, 1.0);
    return vec3(q.xy / q.z, q.z);
}

float sdRoundRect(vec2 p, vec2 h, float r) {
    vec2 d = abs(p) - h + r;
    return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - r;
}

void main() {
    vec2 s = vec2(uv.x * ${STAGE_W}.0, uv.y * ${STAGE_H}.0);
    vec3 col = texture(uBg, uv).rgb;

    // soft shadow, offset (-32px, +42px) like the preview
    vec3 sc = toCard(s + vec2(32.0, -42.0) - vec2(0.0, uCam));
    vec2 su = (sc.xy + vec2(S)) / (CARD + vec2(2.0 * S));
    if (sc.z > 0.0 && su.x > 0.0 && su.x < 1.0 && su.y > 0.0 && su.y < 1.0) {
        col = mix(col, vec3(0.0), texture(uShadow, su).a * 0.78);
    }

    vec3 cc = toCard(s - vec2(0.0, uCam));
    vec2 c = cc.xy;

    vec2 cu = (c + vec2(M)) / (CARD + vec2(2.0 * M));
    if (cc.z > 0.0 && cu.x > 0.0 && cu.x < 1.0 && cu.y > 0.0 && cu.y < 1.0) {
        vec4 t = texture(uCard, cu);          // premultiplied
        col = col * (1.0 - t.a) + t.rgb;
    }

    // highlight pill (drawn in card space, so it is tilted with the card)
    if (uPillA > 0.0 && cc.z > 0.0) {
        vec2 centre = uPill.xy + uPill.zw * 0.5;
        vec2 half2 = uPill.zw * 0.5;
        float d = sdRoundRect(c - centre, half2, min(22.0, half2.y));
        float aa = max(fwidth(d), 0.0001);
        float outer = clamp(0.5 - d / aa, 0.0, 1.0);
        float inner = clamp(0.5 - (d + 3.0) / aa, 0.0, 1.0);
        float border = outer - inner;
        float dd = max(d, 0.0);
        float outside = step(0.0, d);
        float whiteGlow = 0.28 * exp(-dd * dd / 50.0) * outside;
        float hiGlow = 0.33 * exp(-dd * dd / 242.0) * outside;
        col = mix(col, uHi, hiGlow * uPillA);
        col = mix(col, vec3(1.0), whiteGlow * uPillA);
        col = mix(col, vec3(1.0), border * 0.98 * uPillA);
    }

    outColor = vec4(col, 1.0);
}`;

    function compile(gl, type, source) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
            throw new Error("Shader error: " + gl.getShaderInfoLog(shader));
        }
        return shader;
    }

    function makeTexture(gl, source, unit, mipmaps) {
        const tex = gl.createTexture();
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        if (mipmaps) {
            gl.generateMipmap(gl.TEXTURE_2D);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        } else {
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        }
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        return tex;
    }

    function createRenderer(canvas, bgCanvas, cardCanvas, shadowCanvas) {
        const gl = canvas.getContext("webgl2", { antialias: false, preserveDrawingBuffer: true });
        if (!gl) throw new Error("This browser does not support WebGL2.");

        const program = gl.createProgram();
        gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX));
        gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAGMENT));
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
            throw new Error("Program error: " + gl.getProgramInfoLog(program));
        }
        gl.useProgram(program);

        const buffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
        const loc = gl.getAttribLocation(program, "aPos");
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

        makeTexture(gl, bgCanvas, 0, false);
        makeTexture(gl, cardCanvas, 1, true);
        makeTexture(gl, shadowCanvas, 2, false);

        const u = name => gl.getUniformLocation(program, name);
        gl.uniform1i(u("uBg"), 0);
        gl.uniform1i(u("uCard"), 1);
        gl.uniform1i(u("uShadow"), 2);

        const H = solveHomography(QUAD);
        gl.uniformMatrix3fv(u("uInv"), false, toColumnMajor(invert3(H)));
        const [hr, hg, hb] = hexToRgb(currentColors.highlight);
        gl.uniform3f(u("uHi"), hr / 255, hg / 255, hb / 255);

        const uCam = u("uCam");
        const uPill = u("uPill");
        const uPillA = u("uPillA");

        gl.viewport(0, 0, canvas.width, canvas.height);

        return {
            draw(cam, pill) {
                gl.uniform1f(uCam, cam);
                if (pill) {
                    gl.uniform4f(uPill, pill.x, pill.y, pill.w, pill.h);
                    gl.uniform1f(uPillA, pill.a);
                } else {
                    gl.uniform1f(uPillA, 0);
                }
                gl.drawArrays(gl.TRIANGLES, 0, 3);
            },
            dispose() {
                const ext = gl.getExtension("WEBGL_lose_context");
                if (ext) ext.loseContext();
            }
        };
    }

    /* ------------------------------------------------- frame values */

    function frameValues(time, duration, motionPos) {
        const progress = Math.max(0, Math.min(1, time / duration));
        const cam = 210 - 885 * progress;

        let pill = null;
        const box = computePillBox(time);
        if (box && box.width >= 2) {
            pill = {
                x: box.x + motionPos.x,
                y: box.y + motionPos.y,
                w: box.width,
                h: PILL_HEIGHT,
                a: box.width < 30 ? box.width / 30 : 1
            };
        }
        return { cam, pill };
    }

    /* ---------------------------------------------------- MP4 muxer */

    const ascii = s => Uint8Array.from(s, c => c.charCodeAt(0));
    const u8 = (...v) => Uint8Array.from(v);
    const u16 = v => u8((v >> 8) & 255, v & 255);
    const u32 = v => u8((v >>> 24) & 255, (v >>> 16) & 255, (v >>> 8) & 255, v & 255);
    const zeros = n => new Uint8Array(n);

    function concat(parts) {
        let length = 0;
        parts.forEach(p => { length += p.length; });
        const out = new Uint8Array(length);
        let offset = 0;
        parts.forEach(p => { out.set(p, offset); offset += p.length; });
        return out;
    }

    function box(type, ...parts) {
        const body = concat(parts);
        return concat([u32(body.length + 8), ascii(type), body]);
    }

    function fullBox(type, version, flags, ...parts) {
        return box(type, u8(version, (flags >> 16) & 255, (flags >> 8) & 255, flags & 255), ...parts);
    }

    function u32List(list) {
        const out = new Uint8Array(list.length * 4);
        const view = new DataView(out.buffer);
        list.forEach((value, i) => view.setUint32(i * 4, value >>> 0));
        return out;
    }

    const MATRIX = concat([
        u32(0x00010000), u32(0), u32(0),
        u32(0), u32(0x00010000), u32(0),
        u32(0), u32(0), u32(0x40000000)
    ]);

    function sttsBox(durations) {
        const runs = [];
        durations.forEach(d => {
            const last = runs[runs.length - 1];
            if (last && last[1] === d) last[0]++;
            else runs.push([1, d]);
        });
        return fullBox("stts", 0, 0, u32(runs.length), u32List(runs.flat()));
    }

    function trakBox(info) {
        const durationMs = Math.round(info.totalTicks / info.timescale * 1000);
        const tkhd = fullBox("tkhd", 0, 7,
            u32(0), u32(0), u32(info.id), u32(0), u32(durationMs), zeros(8),
            u16(0), u16(0), u16(info.kind === "soun" ? 0x0100 : 0), u16(0),
            MATRIX, u32(((info.width || 0) * 65536) >>> 0), u32(((info.height || 0) * 65536) >>> 0));

        const mdhd = fullBox("mdhd", 0, 0,
            u32(0), u32(0), u32(info.timescale), u32(info.totalTicks), u16(0x55C4), u16(0));

        const hdlr = fullBox("hdlr", 0, 0,
            u32(0), ascii(info.kind), zeros(12),
            ascii(info.kind === "vide" ? "VideoHandler\0" : "SoundHandler\0"));

        const header = info.kind === "vide"
            ? fullBox("vmhd", 0, 1, zeros(8))
            : fullBox("smhd", 0, 0, zeros(4));

        const dinf = box("dinf", fullBox("dref", 0, 0, u32(1), fullBox("url ", 0, 1)));

        const stblParts = [
            fullBox("stsd", 0, 0, u32(1), info.entry),
            sttsBox(info.durations)
        ];
        if (info.sync) {
            stblParts.push(fullBox("stss", 0, 0, u32(info.sync.length), u32List(info.sync)));
        }
        stblParts.push(
            fullBox("stsc", 0, 0, u32(1), u32(1), u32(1), u32(1)),
            fullBox("stsz", 0, 0, u32(0), u32(info.sizes.length), u32List(info.sizes)),
            fullBox("stco", 0, 0, u32(info.offsets.length), u32List(info.offsets))
        );

        const minf = box("minf", header, dinf, box("stbl", ...stblParts));
        return box("trak", tkhd, box("mdia", mdhd, hdlr, minf));
    }

    function avcEntry(width, height, avcC) {
        return box("avc1",
            zeros(6), u16(1), u16(0), u16(0), zeros(12),
            u16(width), u16(height), u32(0x00480000), u32(0x00480000), u32(0),
            u16(1), zeros(32), u16(0x18), u16(0xFFFF),
            box("avcC", avcC));
    }

    function aacEntry(sampleRate, channels, asc) {
        const dcdPayload = 13 + 2 + asc.length;
        const esPayload = 3 + (2 + dcdPayload) + 3;
        const es = concat([
            u8(3, esPayload), u16(0), u8(0),
            u8(4, dcdPayload, 0x40, 0x15, 0, 0, 0), u32(0), u32(0),
            u8(5, asc.length), asc,
            u8(6, 1, 2)
        ]);
        return box("mp4a",
            zeros(6), u16(1), zeros(8), u16(channels), u16(16), u16(0), u16(0),
            u32((sampleRate * 65536) >>> 0),
            fullBox("esds", 0, 0, es));
    }

    function opusEntry(channels, preSkip, inputRate) {
        return box("Opus",
            zeros(6), u16(1), zeros(8), u16(channels), u16(16), u16(0), u16(0),
            u32((48000 * 65536) >>> 0),
            box("dOps", u8(0, channels), u16(preSkip), u32(inputRate), u16(0), u8(0)));
    }

    // p: { width, height, avcC, videoSamples:[{data,key}], videoTimescale, videoTick,
    //      audio:{ kind:"aac"|"opus", sampleRate, channels, desc, preSkip, samples:[{data,dur}] } | null }
    function buildMp4(p) {
        const vs = p.videoSamples;
        const as = p.audio ? p.audio.samples : [];

        const order = [];
        let vTicks = 0;
        vs.forEach((s, i) => {
            order.push({ track: 0, i, t: vTicks / p.videoTimescale, size: s.data.length });
            vTicks += p.videoTick;
        });
        let aTicks = 0;
        as.forEach((s, i) => {
            order.push({ track: 1, i, t: aTicks / p.audio.timescale, size: s.data.length });
            aTicks += s.dur;
        });
        order.sort((a, b) => (a.t - b.t) || (a.track - b.track));

        const voff = new Array(vs.length);
        const aoff = new Array(as.length);
        let cursor = 0;
        order.forEach(e => {
            (e.track === 0 ? voff : aoff)[e.i] = cursor;
            cursor += e.size;
        });
        const mdatSize = cursor;

        const ftyp = box("ftyp", ascii("isom"), u32(512), ascii("isom"), ascii("iso2"), ascii("avc1"), ascii("mp41"));

        function moovWith(base) {
            const movieMs = Math.round(Math.max(
                vTicks / p.videoTimescale,
                p.audio ? aTicks / p.audio.timescale : 0
            ) * 1000);

            const mvhd = fullBox("mvhd", 0, 0,
                u32(0), u32(0), u32(1000), u32(movieMs),
                u32(0x00010000), u16(0x0100), u16(0), zeros(8),
                MATRIX, zeros(24), u32(p.audio ? 3 : 2));

            const traks = [trakBox({
                id: 1, kind: "vide", timescale: p.videoTimescale, totalTicks: vTicks,
                width: p.width, height: p.height,
                entry: avcEntry(p.width, p.height, p.avcC),
                durations: vs.map(() => p.videoTick),
                sizes: vs.map(s => s.data.length),
                offsets: voff.map(o => o + base),
                sync: vs.map((s, i) => (s.key ? i + 1 : 0)).filter(Boolean)
            })];

            if (p.audio) {
                traks.push(trakBox({
                    id: 2, kind: "soun", timescale: p.audio.timescale, totalTicks: aTicks,
                    entry: p.audio.kind === "aac"
                        ? aacEntry(p.audio.sampleRate, p.audio.channels, p.audio.desc)
                        : opusEntry(p.audio.channels, p.audio.preSkip, p.audio.sampleRate),
                    durations: as.map(s => s.dur),
                    sizes: as.map(s => s.data.length),
                    offsets: aoff.map(o => o + base),
                    sync: null
                }));
            }
            return box("moov", mvhd, ...traks);
        }

        let moov = moovWith(0);
        const base = ftyp.length + moov.length + 8;
        moov = moovWith(base);

        const out = new Uint8Array(ftyp.length + moov.length + 8 + mdatSize);
        let pos = 0;
        out.set(ftyp, pos); pos += ftyp.length;
        out.set(moov, pos); pos += moov.length;
        out.set(u32(mdatSize + 8), pos); out.set(ascii("mdat"), pos + 4); pos += 8;

        order.forEach(e => {
            const data = e.track === 0 ? vs[e.i].data : as[e.i].data;
            out.set(data, pos);
            pos += data.length;
        });
        return out;
    }

    window.__lyrivoBuildMp4 = buildMp4; // exposed for testing

    /* ------------------------------------------------ the export */

    function pickMimeType() {
        const candidates = [
            "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
            "video/mp4;codecs=avc1,mp4a.40.2",
            "video/webm;codecs=vp9,opus",
            "video/webm;codecs=vp8,opus",
            "video/webm"
        ];
        return candidates.find(type => window.MediaRecorder && MediaRecorder.isTypeSupported(type)) || "";
    }

    function toBytes(description) {
        if (!description) return null;
        if (ArrayBuffer.isView(description)) {
            return new Uint8Array(description.buffer.slice(
                description.byteOffset, description.byteOffset + description.byteLength));
        }
        return new Uint8Array(description.slice ? description.slice(0) : description);
    }

    function wait(ms) {
        return new Promise(resolve => setTimeout(resolve, ms));
    }

    // Find a H.264 configuration this browser can encode (hardware on phones).
    async function findVideoConfig(width, height, bitrate) {
        if (!window.VideoEncoder || !window.VideoFrame || !window.AudioEncoder || !window.AudioData) return null;
        const codecs = height > 1500
            ? ["avc1.64002A", "avc1.4D002A", "avc1.42002A"]
            : ["avc1.64001F", "avc1.4D001F", "avc1.42001F"];
        for (const codec of codecs) {
            const config = {
                codec, width, height, bitrate, framerate: FPS,
                latencyMode: "quality", avc: { format: "avc" }
            };
            try {
                const result = await VideoEncoder.isConfigSupported(config);
                if (result && result.supported) return config;
            } catch (error) { /* try the next one */ }
        }
        return null;
    }

    async function resampleTo48k(buffer) {
        if (buffer.sampleRate === 48000) return buffer;
        const channels = Math.min(2, buffer.numberOfChannels);
        const offline = new OfflineAudioContext(channels, Math.ceil(buffer.duration * 48000), 48000);
        const source = offline.createBufferSource();
        source.buffer = buffer;
        source.connect(offline.destination);
        source.start();
        return offline.startRendering();
    }

    // Encode the whole song to AAC (or Opus) chunks.
    async function encodeAudio(duration) {
        const response = await fetch(studioAudio.src);
        const bytes = await response.arrayBuffer();
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        const ctx = new AudioCtx();
        let decoded;
        try {
            decoded = await ctx.decodeAudioData(bytes);
        } finally {
            if (ctx.close) ctx.close();
        }

        const channels = Math.min(2, decoded.numberOfChannels);
        let kind = "aac";
        let buffer = decoded;
        let config = {
            codec: "mp4a.40.2", sampleRate: decoded.sampleRate,
            numberOfChannels: channels, bitrate: 192000
        };

        let supported = false;
        try {
            const result = await AudioEncoder.isConfigSupported(config);
            supported = !!(result && result.supported);
        } catch (error) { supported = false; }

        if (!supported) {
            kind = "opus";
            buffer = await resampleTo48k(decoded);
            config = { codec: "opus", sampleRate: 48000, numberOfChannels: channels, bitrate: 128000 };
            let opusOk = false;
            try {
                const result = await AudioEncoder.isConfigSupported(config);
                opusOk = !!(result && result.supported);
            } catch (error) { opusOk = false; }
            if (!opusOk) return null;
        }

        const sampleRate = buffer.sampleRate;
        const samples = [];
        let desc = null;
        let failure = null;

        const encoder = new AudioEncoder({
            output: (chunk, meta) => {
                const data = new Uint8Array(chunk.byteLength);
                chunk.copyTo(data);
                if (!desc && meta && meta.decoderConfig && meta.decoderConfig.description) {
                    desc = toBytes(meta.decoderConfig.description);
                }
                const micro = chunk.duration || (kind === "aac" ? 1024 / sampleRate * 1e6 : 20000);
                samples.push({ data, dur: Math.max(1, Math.round(micro * sampleRate / 1e6)) });
            },
            error: error => { failure = error; }
        });
        encoder.configure(config);

        const limit = Math.min(buffer.length, Math.ceil(duration * sampleRate));
        const step = 4096;
        for (let pos = 0; pos < limit; pos += step) {
            if (failure) throw failure;
            if (cancelRequested) { encoder.close(); return "cancelled"; }
            const n = Math.min(step, limit - pos);
            const planar = new Float32Array(n * channels);
            for (let ch = 0; ch < channels; ch++) {
                planar.set(buffer.getChannelData(ch).subarray(pos, pos + n), ch * n);
            }
            const data = new AudioData({
                format: "f32-planar", sampleRate, numberOfFrames: n, numberOfChannels: channels,
                timestamp: Math.round(pos / sampleRate * 1e6), data: planar
            });
            encoder.encode(data);
            data.close();
            while (encoder.encodeQueueSize > 30) await wait(2);
        }
        await encoder.flush();
        encoder.close();
        if (failure) throw failure;
        if (!samples.length) return null;

        let preSkip = 312;
        if (kind === "opus" && desc && desc.length >= 12) preSkip = desc[10] | (desc[11] << 8);

        return { kind, sampleRate, timescale: sampleRate, channels, desc, preSkip, samples };
    }

    // Offline export: every frame is rendered and encoded at exactly 30 fps.
    async function exportOffline(job) {
        const total = Math.ceil(job.duration * FPS);

        setMessage("Preparing audio...");
        let audio = null;
        try {
            audio = await encodeAudio(job.duration);
        } catch (error) {
            console.warn("Audio encoding failed:", error);
            audio = null;
        }
        if (audio === "cancelled") return null;

        const videoSamples = [];
        let avcC = null;
        let failure = null;

        const encoder = new VideoEncoder({
            output: (chunk, meta) => {
                const data = new Uint8Array(chunk.byteLength);
                chunk.copyTo(data);
                if (!avcC && meta && meta.decoderConfig && meta.decoderConfig.description) {
                    avcC = toBytes(meta.decoderConfig.description);
                }
                videoSamples.push({ data, key: chunk.type === "key" });
            },
            error: error => { failure = error; }
        });
        encoder.configure(job.videoConfig);

        const frameMicros = 1e6 / FPS;
        for (let i = 0; i < total; i++) {
            if (cancelRequested) { encoder.close(); return null; }
            if (failure) throw failure;

            const t = Math.min(i / FPS, job.duration);
            const values = frameValues(t, job.duration, job.motionPos);
            job.renderer.draw(values.cam, values.pill);

            const frame = new VideoFrame(job.glCanvas, {
                timestamp: Math.round(i * frameMicros),
                duration: Math.round(frameMicros)
            });
            encoder.encode(frame, { keyFrame: i % (FPS * 2) === 0 });
            frame.close();

            while (encoder.encodeQueueSize > 6) await wait(2);

            if (i % 5 === 0) {
                const percent = (i / total) * 100;
                exportBar.style.width = percent.toFixed(1) + "%";
                exportMsg.textContent = `Rendering ${percent.toFixed(0)}% (frame ${i} / ${total}) - keep this page open`;
                await wait(0);
            }
        }

        exportMsg.textContent = "Finishing video...";
        await encoder.flush();
        encoder.close();
        if (failure) throw failure;
        if (!avcC || !videoSamples.length) throw new Error("The video encoder returned no data.");

        const bytes = buildMp4({
            width: job.outW,
            height: job.outH,
            avcC,
            videoSamples,
            videoTimescale: FPS * 1000,
            videoTick: 1000,
            audio
        });

        return {
            blob: new Blob([bytes], { type: "video/mp4" }),
            extension: "mp4",
            note: audio ? "" : " (no sound: this browser could not encode audio)"
        };
    }

    // Fallback: record in real time with MediaRecorder (can be choppy on slow phones).
    async function exportRealtime(job) {
        const { renderer, glCanvas, motionPos, duration } = job;

        const videoStream = glCanvas.captureStream(FPS);
        let audioStream = null;
        if (studioAudio.captureStream) audioStream = studioAudio.captureStream();
        else if (studioAudio.mozCaptureStream) audioStream = studioAudio.mozCaptureStream();

        const tracks = [...videoStream.getVideoTracks()];
        if (audioStream) tracks.push(...audioStream.getAudioTracks());

        const mimeType = pickMimeType();
        const recorder = new MediaRecorder(new MediaStream(tracks), {
            ...(mimeType ? { mimeType } : {}),
            videoBitsPerSecond: 5000000,
            audioBitsPerSecond: 192000
        });

        const chunks = [];
        recorder.ondataavailable = event => {
            if (event.data && event.data.size) chunks.push(event.data);
        };
        const stopped = new Promise(resolve => { recorder.onstop = resolve; });

        studioAudio.currentTime = 0;
        await new Promise(resolve => {
            if (studioAudio.currentTime === 0) return resolve();
            studioAudio.addEventListener("seeked", resolve, { once: true });
        });

        renderer.draw(210, null);
        recorder.start(1000);
        await studioAudio.play();

        const startedAt = performance.now();
        let lastDrawn = 0;

        await new Promise(resolve => {
            function tick() {
                const t = studioAudio.currentTime;
                const now = performance.now();
                if (cancelRequested) return resolve();

                if (now - lastDrawn >= 1000 / FPS - 2) {
                    lastDrawn = now;
                    const values = frameValues(t, duration, motionPos);
                    renderer.draw(values.cam, values.pill);
                }

                const percent = Math.min(100, (t / duration) * 100);
                exportBar.style.width = percent.toFixed(1) + "%";
                const elapsed = Math.round((now - startedAt) / 1000);
                exportMsg.textContent =
                    `Recording ${percent.toFixed(0)}% (${elapsed}s / ${Math.round(duration)}s) - keep this page open`;

                if (studioAudio.ended || t >= duration - 0.03) return resolve();
                requestAnimationFrame(tick);
            }
            requestAnimationFrame(tick);
        });

        const cancelled = cancelRequested;
        if (!cancelled) {
            const values = frameValues(duration, duration, motionPos);
            renderer.draw(values.cam, values.pill);
            await wait(500);
        }

        studioAudio.pause();
        if (recorder.state !== "inactive") recorder.stop();
        await stopped;
        videoStream.getTracks().forEach(track => track.stop());

        if (cancelled) return null;

        const type = recorder.mimeType || mimeType || "video/webm";
        return {
            blob: new Blob(chunks, { type }),
            extension: type.includes("mp4") ? "mp4" : "webm",
            note: " (recorded in real time; if it looks choppy, use a browser with H.264 support)"
        };
    }

    function explainNoEncoder() {
        if (window.isSecureContext === false) {
            return "Chrome turns off the fast video encoder on this address (" + location.origin +
                " is not a secure origin), so the video would be choppy and low quality. " +
                'Fix: open chrome://flags, search "Insecure origins treated as secure", ' +
                "enable it, add " + location.origin + ", tap Relaunch, then export again. " +
                'Or press "Export anyway" for a low quality copy.';
        }
        if (!window.VideoEncoder || !window.AudioEncoder) {
            return "This browser has no fast video encoder (WebCodecs), so the video would be choppy. " +
                'Update Chrome, or press "Export anyway" for a low quality copy.';
        }
        return "This device cannot encode H.264 at this size. Try 720 x 1280, or press " +
            '"Export anyway" for a low quality copy.';
    }

    // በ APK ውስጥ ቪዲዮውን ወደ Gallery (Movies/Lyrivo) ያስቀምጣል፤ በ browser ውስጥ ደግሞ ያወርዳል
    function blobChunkToBase64(blob) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(String(reader.result).split(",")[1] || "");
            reader.onerror = () => reject(reader.error);
            reader.readAsDataURL(blob);
        });
    }

    async function deliverFile(blob, fileName) {
        const cap = window.Capacitor;
        const native = cap && typeof cap.isNativePlatform === "function" && cap.isNativePlatform();
        if (native) {
            // Capacitor core JS በዚህ app ውስጥ ስለማይጫን registerPlugin የለም፤ native bridge የሚሰጠውን Plugins proxy እንጠቀማለን
            const saver = (typeof cap.registerPlugin === "function")
                ? cap.registerPlugin("MediaSaver")
                : (cap.Plugins && cap.Plugins.MediaSaver);
            if (!saver) throw new Error("MediaSaver plugin አልተገኘም (APK እንደገና ይገንቡ)");
            const mime = blob.type || (/\.webm$/i.test(fileName) ? "video/webm" : "video/mp4");
            const { id } = await saver.begin({ name: fileName, mime });
            try {
                const CHUNK = 3 * 512 * 1024; // 1.5 MB (በ 3 የሚካፈል)
                for (let offset = 0; offset < blob.size; offset += CHUNK) {
                    const data = await blobChunkToBase64(blob.slice(offset, offset + CHUNK));
                    await saver.append({ id, data });
                    exportBar.style.width = Math.min(99, 90 + (offset / blob.size) * 9) + "%";
                }
                await saver.finish({ id });
            } catch (error) {
                try { await saver.abort({ id }); } catch (e) { /* ignore */ }
                throw error;
            }
            return "ወደ Gallery (Movies/Lyrivo) ተቀምጧል።";
        }

        const link = document.createElement("a");
        link.href = URL.createObjectURL(blob);
        link.download = fileName;
        document.body.appendChild(link);
        link.click();
        setTimeout(() => {
            URL.revokeObjectURL(link.href);
            link.remove();
        }, 60000);
        return "was downloaded.";
    }

    async function startExport() {
        if (!studioAudio || !studioAudio.src) {
            setMessage("ዘፈኑ ገና አልተጫነም — ከ Lyrics Editor ተመልሰህ Upload Song ንካ።");
            return;
        }
        if (!studioPhrases.length) {
            setMessage("No timed phrases found for this song.");
            return;
        }
        if (!Number.isFinite(studioAudio.duration) || studioAudio.duration <= 0) {
            setMessage("The song is still loading. Try again in a moment.");
            return;
        }

        exporting = true;
        cancelRequested = false;
        exportBtn.textContent = "Cancel Export";
        qualitySelect.disabled = true;
        exportBar.style.width = "0%";
        setMessage("Preparing...");

        studioAudio.pause();
        stopHighlightAnimation();
        if (!highlightUnits) highlightUnits = buildHighlightUnits();

        let quality = Number(qualitySelect.value) || 1;
        let outW = Math.round(STAGE_W * quality);
        let outH = Math.round(STAGE_H * quality);

        // Prefer the exact, frame-by-frame H.264 path; fall back to real-time recording.
        const bitrate = quality >= 1 ? 10000000 : 6000000;
        let videoConfig = await findVideoConfig(outW, outH, bitrate);
        if (!videoConfig && !window.MediaRecorder) {
            throw new Error("This browser cannot export video.");
        }
        if (!videoConfig && !allowSlowExport) {
            // Real-time recording is choppy: explain why and let the user decide.
            setMessage(explainNoEncoder());
            endUi();
            allowSlowExport = true;
            exportBtn.textContent = "Export anyway (low quality)";
            return;
        }
        if (!videoConfig && quality > 0.7) {
            // real-time recording is too heavy at 1080p on most phones
            quality = 0.6667;
            outW = Math.round(STAGE_W * quality);
            outH = Math.round(STAGE_H * quality);
        }

        const bg = drawStageBackground(outW, outH);
        const card = drawCardTexture(quality >= 1 ? 2 : 1.4);
        const shadow = drawShadowTexture(quality);

        const glCanvas = document.createElement("canvas");
        glCanvas.width = outW;
        glCanvas.height = outH;
        glCanvas.style.cssText =
            "position:fixed;right:0;bottom:0;width:2px;height:2px;opacity:0.01;pointer-events:none;";
        document.body.appendChild(glCanvas);

        let renderer;
        try {
            renderer = createRenderer(glCanvas, bg, card, shadow);
        } catch (error) {
            glCanvas.remove();
            throw error;
        }

        let wakeLock = null;
        try {
            if (navigator.wakeLock) wakeLock = await navigator.wakeLock.request("screen");
        } catch (error) { /* optional */ }

        const job = {
            renderer, glCanvas, outW, outH, videoConfig,
            duration: studioAudio.duration,
            motionPos: cardPos(previewMotion) || { x: 0, y: 0 }
        };

        let result = null;
        try {
            setMessage(videoConfig
                ? "Mode: exact 30 fps H.264 (best quality)..."
                : "Mode: real-time recording (low quality)...");
            result = videoConfig ? await exportOffline(job) : await exportRealtime(job);
        } finally {
            renderer.dispose();
            glCanvas.remove();
            if (wakeLock) { try { await wakeLock.release(); } catch (error) { /* ignore */ } }
            studioAudio.pause();
            studioAudio.currentTime = 0;
            updatePhraseFromAudio();
        }

        if (!result) {
            setMessage("Export cancelled.");
            exportBar.style.width = "0%";
            endUi();
            return;
        }

        const title = (previewSongTitle && previewSongTitle.textContent || "lyrics").trim() || "lyrics";
        const safeName = title.replace(/[\\/:*?"<>|]+/g, "").slice(0, 60) || "lyrics";
        const fileName = `${safeName}-lyrivo.${result.extension}`;

        let savedMsg = "was downloaded.";
        try {
            savedMsg = await deliverFile(result.blob, fileName);
        } catch (error) {
            setMessage("ቪዲዮውን ማስቀመጥ አልተቻለም: " + (error && error.message ? error.message : error));
            exportBar.style.width = "0%";
            endUi();
            return;
        }

        exportBar.style.width = "100%";
        const sizeMb = (result.blob.size / 1048576).toFixed(1);
        setMessage(`Done! ${fileName} (${sizeMb} MB) ${savedMsg}${result.note}`);
        endUi();
    }

    window.lyrivoExport = { start: startExport };
})();
