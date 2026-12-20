// [PENANDA FUNGSI: PREVIEW_CANVAS_JS]
(function () {
  const PRESETS = {
    desktop: { label: "Desktop", w: 0, h: 0 },
    mobile: { label: "Mobile 375×740", w: 375, h: 740 },
    banner: { label: "Banner 1200×400", w: 1200, h: 400 },
    square: { label: "Kad 1080×1080", w: 1080, h: 1080 },
    story: { label: "Story 1080×1920", w: 1080, h: 1920 },
  };

  let currentFile = "";
  let currentPreset = "desktop";

  const panel = document.createElement("section");
  panel.id = "canvas-panel";
  const presetOpts = Object.entries(PRESETS)
    .map(([k, v]) => `<option value="${k}">${v.label}</option>`)
    .join("");
  panel.innerHTML = `
    <div class="canvas-bar">
      <select id="canvas-file-select" title="Pilih fail HTML untuk pratonton"></select>
      <select id="canvas-size-select" title="Pratetap saiz kanvas" style="max-width:145px;">${presetOpts}</select>
      <button id="canvas-refresh-btn" title="Muat semula">↻</button>
      <button id="canvas-open-tab-btn" title="Buka tab baharu">↗</button>
      <button id="canvas-close-btn" title="Tutup panel">✕</button>
    </div>
    <div class="canvas-stage" id="canvas-stage">
      <div class="canvas-empty" id="canvas-empty">
        Belum ada fail <b>.html</b> dipilih.<br/>
        Arahkan <b>Act MCP</b> cipta fail <code>.html</code>/<code>.css</code>/<code>.js</code>, atau klik <b>Hantar ke Canvas</b> pada blok kod dalam mod <b>Chat</b>.
      </div>
      <div id="canvas-frame-wrap" style="display:none;">
        <iframe id="canvas-iframe" sandbox="allow-scripts allow-same-origin"></iframe>
      </div>
    </div>
    <div class="canvas-foot">
      <span id="canvas-path-lbl">Canvas Sedia</span>
      <span class="canvas-size-lbl" id="canvas-size-lbl">Desktop</span>
      <span id="canvas-sync-lbl">Auto-reload aktif</span>
    </div>
  `;
  document.body.appendChild(panel);

  const header = document.querySelector("header");
  const toggleBtn = document.createElement("button");
  toggleBtn.id = "canvas-toggle-btn";
  toggleBtn.type = "button";
  toggleBtn.textContent = "🖥 Canvas";
  if (header) header.appendChild(toggleBtn);

  const sel = document.getElementById("canvas-file-select");
  const sizeSel = document.getElementById("canvas-size-select");
  const stage = document.getElementById("canvas-stage");
  const emptyEl = document.getElementById("canvas-empty");
  const wrapEl = document.getElementById("canvas-frame-wrap");
  const iframe = document.getElementById("canvas-iframe");
  const pathLbl = document.getElementById("canvas-path-lbl");
  const sizeLbl = document.getElementById("canvas-size-lbl");
  const syncLbl = document.getElementById("canvas-sync-lbl");

  function applyPreset() {
    const p = PRESETS[currentPreset] || PRESETS.desktop;
    sizeLbl.textContent = p.label;
    if (p.w === 0) {
      stage.classList.remove("scaled", "mobile");
      iframe.style.width = "100%";
      iframe.style.height = "100%";
      iframe.style.transform = "none";
      return;
    }
    stage.classList.add("scaled");
    const availW = Math.max(240, stage.clientWidth - 40);
    const availH = Math.max(200, stage.clientHeight - 40);
    const scale = Math.min(1, availW / p.w, availH / p.h);
    iframe.style.width = p.w + "px";
    iframe.style.height = p.h + "px";
    iframe.style.transform = `scale(${scale.toFixed(3)})`;
  }

  function setOpen(open) {
    document.body.classList.toggle("canvas-open", open);
    if (open) {
      loadFileList();
      setTimeout(applyPreset, 60);
    }
  }

  function renderFile(relPath) {
    if (!relPath) {
      wrapEl.style.display = "none";
      emptyEl.style.display = "block";
      pathLbl.textContent = "Tiada fail aktif";
      return;
    }
    currentFile = relPath.replace(/^\/+/, "");
    emptyEl.style.display = "none";
    wrapEl.style.display = "flex";
    iframe.src = "/preview/" + encodeURI(currentFile) + "?t=" + Date.now();
    pathLbl.textContent = currentFile;
    if (sel.value !== currentFile) {
      const exists = Array.from(sel.options).some((o) => o.value === currentFile);
      if (!exists) {
        const opt = document.createElement("option");
        opt.value = currentFile;
        opt.textContent = currentFile;
        sel.prepend(opt);
      }
      sel.value = currentFile;
    }
    applyPreset();
  }

  async function loadFileList(preferFile) {
    try {
      const r = await fetch("/api/preview_files");
      const data = await r.json();
      const files = Array.isArray(data.files) ? data.files : [];
      sel.innerHTML = "";
      if (files.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "(Tiada fail .html lagi)";
        sel.appendChild(opt);
        renderFile("");
        return;
      }
      for (const f of files) {
        const opt = document.createElement("option");
        opt.value = f;
        opt.textContent = f;
        sel.appendChild(opt);
      }
      const next = preferFile || (files.includes(currentFile) ? currentFile : files[0]);
      renderFile(next);
    } catch (e) {
      pathLbl.textContent = "Gagal muat senarai fail";
    }
  }

  async function sendCodeToCanvas(code, lang, btn) {
    if (btn) btn.textContent = "Menyimpan...";
    try {
      const r = await fetch("/api/preview_write", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ code, lang }),
      });
      const data = await r.json();
      if (data.ok && data.path) {
        setOpen(true);
        await loadFileList(data.path);
        syncLbl.textContent = "Draf Chat: " + new Date().toLocaleTimeString();
        if (btn) btn.textContent = "✓ Dihantar ke Canvas";
      } else {
        if (btn) btn.textContent = "Gagal hantar";
      }
    } catch (e) {
      if (btn) btn.textContent = "Ralat sambungan";
    }
  }

  function enhanceCodeBlocks() {
    document.querySelectorAll("#chat pre").forEach((pre) => {
      if (pre.dataset.canvasBtnAdded === "1") return;
      const codeEl = pre.querySelector("code") || pre;
      const txt = (codeEl.innerText || codeEl.textContent || "").trim();
      if (txt.length < 15) return;
      const cls = (codeEl.className || "").toLowerCase();
      let lang = "html";
      if (cls.includes("css")) lang = "css";
      else if (cls.includes("js") || cls.includes("javascript")) lang = "js";
      else if (!/<[a-z][\s\S]*>/i.test(txt)) {
        if (/[{][\s\S]*:[\s\S]*;/.test(txt)) lang = "css";
        else if (/function\s|const\s|let\s|document\./.test(txt)) lang = "js";
        else return; // skip plain shell/python snippets
      }
      pre.dataset.canvasBtnAdded = "1";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "send-canvas-btn";
      btn.textContent = `🖥 Hantar ke Canvas (${lang.toUpperCase()})`;
      btn.addEventListener("click", () => sendCodeToCanvas(txt, lang, btn));
      pre.parentNode.insertBefore(btn, pre.nextSibling);
    });
  }

  const chatEl = document.getElementById("chat");
  if (chatEl) {
    const obs = new MutationObserver(() => enhanceCodeBlocks());
    obs.observe(chatEl, { childList: true, subtree: true });
    enhanceCodeBlocks();
  }

  toggleBtn.addEventListener("click", () => setOpen(!document.body.classList.contains("canvas-open")));
  document.getElementById("canvas-close-btn").addEventListener("click", () => setOpen(false));
  document.getElementById("canvas-refresh-btn").addEventListener("click", () => loadFileList(currentFile || undefined));
  sel.addEventListener("change", () => renderFile(sel.value));
  sizeSel.addEventListener("change", () => {
    currentPreset = sizeSel.value;
    applyPreset();
  });
  window.addEventListener("resize", () => {
    if (document.body.classList.contains("canvas-open")) applyPreset();
  });
  document.getElementById("canvas-open-tab-btn").addEventListener("click", () => {
    if (currentFile) window.open("/preview/" + encodeURI(currentFile), "_blank");
  });

  window.StudioCanvas = {
    open: () => setOpen(true),
    loadFile: (p) => { setOpen(true); renderFile(p); },
    notifyFileChange: (rawPath) => {
      const p = String(rawPath || "").trim().replace(/\\/g, "/");
      const low = p.toLowerCase();
      if (low.endsWith(".html") || low.endsWith(".htm")) {
        setOpen(true);
        loadFileList(p);
        syncLbl.textContent = "Dikemas kini: " + new Date().toLocaleTimeString();
      } else if (low.endsWith(".css") || low.endsWith(".js")) {
        if (currentFile && document.body.classList.contains("canvas-open")) {
          renderFile(currentFile);
          syncLbl.textContent = "Reload CSS/JS: " + new Date().toLocaleTimeString();
        }
      }
    },
  };
})();
