// [PENANDA FUNGSI: STUDIO_VLM_JS]
(function () {
  let pendingDataUrl = "";
  let pendingName = "";

  const textarea = document.querySelector("textarea");
  const chatEl = document.getElementById("chat");
  if (!textarea || !chatEl) return;

  const formRow = textarea.parentElement;
  if (!formRow) return;

  const fileInput = document.createElement("input");
  fileInput.type = "file";
  fileInput.accept = "image/*";
  fileInput.style.display = "none";
  document.body.appendChild(fileInput);

  const attachBtn = document.createElement("button");
  attachBtn.type = "button";
  attachBtn.id = "vlm-attach-btn";
  attachBtn.title = "Hantar gambar ke VLM (auto-compress 512px)";
  attachBtn.textContent = "📷";
  attachBtn.style.cssText =
    "width:42px !important;min-width:42px !important;max-width:42px !important;flex:0 0 42px !important;padding:8px 0 !important;font-size:16px;cursor:pointer;background:#1f2d3d;border:1px solid #38bdf866;color:#38bdf8;border-radius:8px;text-align:center;";
  formRow.insertBefore(attachBtn, textarea);

  const previewStrip = document.createElement("div");
  previewStrip.id = "vlm-preview-strip";
  previewStrip.style.cssText =
    "display:none;align-items:center;gap:10px;padding:6px 14px;background:#161b22;border-top:1px solid #30363d;font-size:12px;color:#e6edf3;";
  previewStrip.innerHTML = `
    <img id="vlm-thumb" style="height:44px;width:auto;border-radius:6px;border:1px solid #38bdf866;" />
    <span id="vlm-name" style="color:#8b949e;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"></span>
    <span style="color:#38bdf8;font-weight:600;">VLM 512px</span>
    <button type="button" id="vlm-clear-btn" style="width:auto;padding:3px 8px;font-size:12px;cursor:pointer;">✕</button>
  `;
  formRow.parentElement.insertBefore(previewStrip, formRow);

  const thumbEl = document.getElementById("vlm-thumb");
  const nameEl = document.getElementById("vlm-name");

  function setImage(dataUrl, label) {
    pendingDataUrl = dataUrl || "";
    pendingName = label || "gambar.jpg";
    if (!pendingDataUrl) {
      previewStrip.style.display = "none";
      thumbEl.src = "";
      return;
    }
    thumbEl.src = pendingDataUrl;
    nameEl.textContent = pendingName;
    previewStrip.style.display = "flex";
    textarea.focus();
  }

  function readFileObj(file) {
    if (!file || !file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.onload = () => setImage(String(reader.result || ""), file.name || "pasted_image.png");
    reader.readAsDataURL(file);
  }

  attachBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) readFileObj(fileInput.files[0]);
    fileInput.value = "";
  });
  document.getElementById("vlm-clear-btn").addEventListener("click", () => setImage("", ""));

  textarea.addEventListener("paste", (e) => {
    const items = (e.clipboardData || {}).items || [];
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        const f = item.getAsFile();
        if (f) {
          readFileObj(f);
          break;
        }
      }
    }
  });

  function esc(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  async function sendToVLM() {
    const dataUrl = pendingDataUrl;
    const label = pendingName;
    const promptTxt = (textarea.value || "").trim();
    if (!dataUrl) return;

    setImage("", "");
    textarea.value = "";

    const userMsg = document.createElement("div");
    userMsg.className = "msg user";
    userMsg.innerHTML =
      `<img src="${dataUrl}" style="max-width:220px;border-radius:8px;display:block;margin-bottom:6px;border:1px solid #38bdf866;" />` +
      `<div>${promptTxt ? esc(promptTxt) : "<i>(Jelaskan gambar ini secara terperinci)</i>"}</div>`;
    chatEl.appendChild(userMsg);

    const botMsg = document.createElement("div");
    botMsg.className = "msg bot";
    botMsg.textContent = "⏳ VLM sedang menganalisis gambar (compress 512px)...";
    chatEl.appendChild(botMsg);
    chatEl.scrollTop = chatEl.scrollHeight;

    try {
      const r = await fetch("/api/vlm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_b64: dataUrl,
          prompt: promptTxt,
          max_dim: 512,
        }),
      });
      const data = await r.json();
      if (!data.ok) {
        botMsg.innerHTML = `<span style="color:#ef4444;">Ralat VLM: ${esc(data.error || "Gagal")}</span>`;
      } else {
        const sm = data.space_metrics || {};
        botMsg.innerHTML =
          `<div style="white-space:pre-wrap;">${esc(data.text || "")}</div>` +
          `<div class="meta" style="margin-top:8px;font-size:11px;color:#8b949e;">mod=vlm | ${esc(data.orig_dimensions || "")} → ${esc(data.dimensions || "")} (${data.compressed_kb} KB) | infer=${sm.infer_sec ?? "-"}s | total=${data.elapsed_sec}s | ${esc(label)}</div>`;
      }
    } catch (e) {
      botMsg.innerHTML = `<span style="color:#ef4444;">Ralat sambungan VLM: ${esc(e)}</span>`;
    }
    chatEl.scrollTop = chatEl.scrollHeight;
  }

  // Intercept Hantar button or Enter ONLY when an image is attached
  const sendBtn = Array.from(document.querySelectorAll("button")).find((b) =>
    /hantar/i.test(b.textContent || "")
  );
  if (sendBtn) {
    sendBtn.addEventListener(
      "click",
      (e) => {
        if (!pendingDataUrl) return;
        e.preventDefault();
        e.stopImmediatePropagation();
        sendToVLM();
      },
      true
    );
  }
  textarea.addEventListener(
    "keydown",
    (e) => {
      if (e.key === "Enter" && !e.shiftKey && pendingDataUrl) {
        e.preventDefault();
        e.stopImmediatePropagation();
        sendToVLM();
      }
    },
    true
  );
})();
