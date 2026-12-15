export default {
  // 1. Dicetuskan secara automatik oleh Cron Trigger setiap 5 jam
  async scheduled(event, env, ctx) {
    ctx.waitUntil(pingHuggingFaceSpace(env));
  },

  // 2. Boleh juga diuji secara manual dengan membuka URL Worker di pelayar
  async fetch(request, env, ctx) {
    const result = await pingHuggingFaceSpace(env);
    return new Response(JSON.stringify(result, null, 2), {
      headers: { "content-type": "application/json" },
    });
  },
};

async function pingHuggingFaceSpace(env) {
  const spaceUrl = (env.HF_SPACE_URL || "https://braderdin007-mini-engine.hf.space").replace(/\/+$/, "");
  const headers = {
    "User-Agent": "Cloudflare-Worker-HF-KeepAlive/1.0",
  };
  if (env.HF_TOKEN) {
    headers["Authorization"] = `Bearer ${env.HF_TOKEN}`;
  }

  const startedAt = Date.now();
  try {
    const resp = await fetch(`${spaceUrl}/`, {
      method: "GET",
      headers,
    });
    return {
      ok: resp.ok,
      status: resp.status,
      space_url: spaceUrl,
      latency_ms: Date.now() - startedAt,
      checked_at_utc: new Date().toISOString(),
    };
  } catch (err) {
    return {
      ok: false,
      space_url: spaceUrl,
      error: String(err),
      checked_at_utc: new Date().toISOString(),
    };
  }
}