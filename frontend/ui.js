/* Lyrivo UI helpers: stepper, file names, status colours, nav highlight (app.js ን አይነካም) */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const step = (name) => document.querySelector(`.step[data-step="${name}"]`);
  const setDone = (name, on) => { const el = step(name); if (el) el.classList.toggle("done", !!on); };

  function refresh() {
    const model = $("modelStatus")?.textContent || "";
    const song = $("uploadStatus")?.textContent || "";
    const count = $("wordCount")?.textContent || "";
    const hasPhrases = !/\b0 Phrases\b/.test(count);
    setDone("model", /ተሳክቷል|Ready/.test(model));
    setDone("song", /ተቀምጧል|ዝግጁ/.test(song));
    setDone("lyrics", ($("lyricsText")?.value || "").trim().length > 0);
    setDone("timing", hasPhrases);
  }

  function tint(el) {
    const t = el.textContent || "";
    el.classList.toggle("err", /ስህተት|Error|አልተ/.test(t));
    el.classList.toggle("ok", !/ስህተት|Error|አልተ/.test(t) && /ተሳክቷል|ተቀምጧል|ተጭኗል|Ready|ready|✓/.test(t));
  }

  document.querySelectorAll(".status-msg").forEach((el) => {
    new MutationObserver(() => { tint(el); refresh(); }).observe(el, { childList: true, characterData: true, subtree: true });
  });
  const wc = $("wordCount");
  if (wc) new MutationObserver(refresh).observe(wc, { childList: true, characterData: true, subtree: true });
  $("lyricsText")?.addEventListener("input", refresh);

  // ፋይል ሲመረጥ ስሙን አሳይ
  document.querySelectorAll(".file-drop input[type=file]").forEach((input) => {
    const hint = input.parentElement.querySelector(".file-hint");
    const original = hint ? hint.textContent : "";
    input.addEventListener("change", () => {
      const f = input.files && input.files[0];
      input.parentElement.classList.toggle("has-file", !!f);
      if (hint) hint.textContent = f ? f.name : original;
    });
  });

  // ታች navigation: የሚታየውን ክፍል ምልክት አድርግ
  const items = { project: document.querySelector('[data-nav="project"]'), timings: document.querySelector('[data-nav="timings"]') };
  const target = $("phrases-section");
  if (target && "IntersectionObserver" in window) {
    new IntersectionObserver((entries) => {
      const on = entries[0].isIntersecting;
      items.timings?.classList.toggle("active", on);
      items.project?.classList.toggle("active", !on);
    }, { threshold: 0.25 }).observe(target);
  }

  setTimeout(refresh, 600);
  setTimeout(refresh, 2000);
})();
