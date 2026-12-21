/**
 * Read-only Cloudflare Worker proxy for a private Backblaze B2 model bucket.
 *
 * Required Cloudflare Worker Secrets / Environment Variables:
 *   - B2_KEY_ID       : Read-only Backblaze Application Key ID (single bucket)
 *   - B2_APP_KEY      : Read-only Backblaze Application Key secret
 *   - B2_BUCKET_NAME  : Exact Backblaze B2 bucket name
 *
 * Exposed endpoints (GET / HEAD only):
 *   - /manifest.json
 *   - /<path/to/model>.gguf
 */

const ALLOWED_EXT_RE = /\.(json|gguf)$/i;
let cachedAuth = null; // { token, downloadUrl, expiresAt }

async function getB2Auth(env, forceRefresh = false) {
  const now = Date.now();
  if (!forceRefresh && cachedAuth && cachedAuth.expiresAt > now) {
    return cachedAuth;
  }
  const basic = btoa(`${env.B2_KEY_ID}:${env.B2_APP_KEY}`);
  const resp = await fetch("https://api.backblazeb2.com/b2api/v2/b2_authorize_account", {
    headers: { Authorization: `Basic ${basic}` },
  });
  if (!resp.ok) {
    throw new Error(`B2 authorize failed: ${resp.status}`);
  }
  const data = await resp.json();
  cachedAuth = {
    token: data.authorizationToken,
    downloadUrl: data.downloadUrl,
    // B2 tokens last up to 24h; refresh every 12h proactively.
    expiresAt: now + 12 * 60 * 60 * 1000,
  };
  return cachedAuth;
}

function sanitizeKey(pathname) {
  const trimmed = decodeURIComponent(pathname || "").replace(/^\/+/, "");
  if (!trimmed || trimmed.includes("..") || trimmed.includes("\\")) {
    return null;
  }
  if (!ALLOWED_EXT_RE.test(trimmed)) {
    return null;
  }
  return trimmed;
}

async function fetchFromB2(env, key, method, rangeHeader, forceRefresh = false) {
  const auth = await getB2Auth(env, forceRefresh);
  const encodedKey = key.split("/").map(encodeURIComponent).join("/");
  const url = `${auth.downloadUrl}/file/${encodeURIComponent(env.B2_BUCKET_NAME)}/${encodedKey}`;
  const headers = { Authorization: auth.token };
  if (rangeHeader) {
    headers["Range"] = rangeHeader;
  }
  return fetch(url, { method, headers });
}

export default {
  async fetch(request, env) {
    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response("Method Not Allowed", { status: 405 });
    }

    const url = new URL(request.url);
    const key = sanitizeKey(url.pathname);
    if (!key) {
      return new Response("Not Found", { status: 404 });
    }

    if (!env.B2_KEY_ID || !env.B2_APP_KEY || !env.B2_BUCKET_NAME) {
      return new Response("Worker secrets not configured", { status: 500 });
    }

    const rangeHeader = request.headers.get("Range");
    let upstream = await fetchFromB2(env, key, request.method, rangeHeader, false);
    if (upstream.status === 401) {
      upstream = await fetchFromB2(env, key, request.method, rangeHeader, true);
    }

    if (!upstream.ok && upstream.status !== 206) {
      return new Response(upstream.status === 404 ? "Not Found" : "Upstream Error", {
        status: upstream.status === 404 ? 404 : 502,
      });
    }

    const headers = new Headers();
    for (const h of ["content-type", "content-length", "content-range", "accept-ranges", "etag"]) {
      const val = upstream.headers.get(h);
      if (val) headers.set(h, val);
    }
    headers.set("cache-control", key.endsWith(".json") ? "public, max-age=60" : "public, max-age=3600");

    // Strip any Backblaze bucket origin from manifest.json by setting base_url to this Worker.
    if (key.endsWith("manifest.json") && request.method === "GET") {
      const raw = await upstream.text();
      try {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          parsed.base_url = `${url.origin}/`;
          const out = JSON.stringify(parsed, null, 2);
          headers.set("content-type", "application/json; charset=utf-8");
          headers.delete("content-length");
          return new Response(out, { status: 200, headers });
        }
      } catch {
        // Fall through and return raw text if JSON couldn't be rewritten.
      }
      headers.set("content-type", "application/json; charset=utf-8");
      headers.delete("content-length");
      return new Response(raw, { status: 200, headers });
    }

    return new Response(upstream.body, {
      status: upstream.status,
      headers,
    });
  },
};
