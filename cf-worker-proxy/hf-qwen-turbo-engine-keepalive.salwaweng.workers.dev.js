export default {
  // 1. Dicetuskan secara automatik oleh Cron Trigger setiap 5 jam (0 */5 * * *)
  async scheduled(event, env, ctx) {
    ctx.waitUntil(smartKeepAliveQwenTurbo(env, "cron"));
  },

  // 2. Boleh diuji secara manual atau dipanggil melalui SSE_HF_CF_TRIGGER
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const forceHealth = url.searchParams.get("health") === "1";
    const result = await smartKeepAliveQwenTurbo(env, "http", forceHealth);
    return new Response(JSON.stringify(result, null, 2), {
      status: result.ok ? 200 : 502,
      headers: {
        "content-type": "application/json; charset=utf-8",
        "cache-control": "no-store",
      },
    });
  },
};

const SLEEP_MS = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function smartKeepAliveQwenTurbo(env, triggerSource = "cron", triggerHealthApi = false) {
  const spaceId = (env.HF_SPACE_ID || "braderdin007/qwen-turbo-engine").trim();
  const spaceUrl = (env.HF_SPACE_URL || "https://braderdin007-qwen-turbo-engine.hf.space").replace(/\/+$/, "");
  const maxRetries = 3;
  const startedAt = Date.now();

  const headers = {
    "User-Agent": "Cloudflare-Worker-QwenTurbo-KeepAlive/2.0",
    "Accept": "text/html,application/json;q=0.9,*/*;q=0.8",
  };
  if (env.HF_TOKEN) {
    headers["Authorization"] = `Bearer ${env.HF_TOKEN.trim()}`;
  }

  let lastStatus = 0;
  let lastError = "";
  let rootWoke = false;
  let gradioConfigOk = false;
  let healthTriggered = false;
  let hubStage = "unknown";

  // Langkah 1: Ping halaman utama dengan gelung cuba semula pintar jika kontena sedang bangun
  for (let attempt = 1; attempt <= maxRetries; attempt++) {
    try {
      const resp = await fetch(`${spaceUrl}/`, {
        method: "GET",
        headers,
        redirect: "follow",
      });
      lastStatus = resp.status;

      if (resp.ok) {
        const html = await resp.text();
        // Pastikan bukan halaman perantara "Building" atau "Sleeping" HF
        const isStarting =
          html.includes("Your space is in the oven") ||
          html.includes("Space is starting") ||
          html.includes("Preparing Space");
        if (!isStarting) {
          rootWoke = true;
          break;
        }
        lastError = "Space masih dalam fasa permulaan (starting/building)";
      } else {
        lastError = `HTTP ${resp.status}`;
      }
    } catch (err) {
      lastError = String(err);
    }

    if (attempt < maxRetries) {
      await SLEEP_MS(attempt * 4000);
    }
  }

  // Langkah 2: Sentuh endpoint API Gradio (/config) supaya HF mengira aktiviti aplikasi sebenar
  if (rootWoke) {
    try {
      const cfgResp = await fetch(`${spaceUrl}/config`, {
        method: "GET",
        headers: {
          ...headers,
          "Accept": "application/json",
        },
      });
      gradioConfigOk = cfgResp.ok;
    } catch (_) {
      gradioConfigOk = false;
    }

    // Pilihan: Cetuskan endpoint /gradio_api/call/health jika diminta (?health=1 atau env.PING_GRADIO_HEALTH="true")
    if (triggerHealthApi || String(env.PING_GRADIO_HEALTH || "").toLowerCase() === "true") {
      try {
        const hResp = await fetch(`${spaceUrl}/gradio_api/call/health`, {
          method: "POST",
          headers: {
            ...headers,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ data: [] }),
        });
        healthTriggered = hResp.ok;
      } catch (_) {
        healthTriggered = false;
      }
    }
  }

  // Langkah 3: Pemulihan kendiri melalui Hugging Face Hub API jika HF_TOKEN disediakan
  if (env.HF_TOKEN) {
    try {
      const apiHeaders = {
        "Authorization": `Bearer ${env.HF_TOKEN.trim()}`,
        "User-Agent": "Cloudflare-Worker-QwenTurbo-KeepAlive/2.0",
      };
      const metaResp = await fetch(`https://huggingface.co/api/spaces/${spaceId}`, {
        method: "GET",
        headers: apiHeaders,
      });
      if (metaResp.ok) {
        const meta = await metaResp.json();
        hubStage = meta?.runtime?.stage || "unknown";

        // Jika Space tertidur atau ralat runtime, hantar arahan restart automatik
        if (["SLEEPING", "RUNTIME_ERROR", "STOPPED"].includes(hubStage)) {
          await fetch(`https://huggingface.co/api/spaces/${spaceId}/restart`, {
            method: "POST",
            headers: apiHeaders,
          });
          hubStage = `${hubStage} -> RESTART_TRIGGERED`;
        }
      }
    } catch (hubErr) {
      hubStage = `hub_check_error: ${String(hubErr)}`;
    }
  }

  return {
    ok: rootWoke,
    trigger: triggerSource,
    space_id: spaceId,
    space_url: spaceUrl,
    http_status: lastStatus,
    gradio_config_ok: gradioConfigOk,
    health_api_triggered: healthTriggered,
    hub_runtime_stage: hubStage,
    latency_ms: Date.now() - startedAt,
    error: rootWoke ? "" : lastError,
    checked_at_utc: new Date().toISOString(),
  };
}