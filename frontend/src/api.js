// Thin client for the SkinSight API. In dev Vite proxies /api to FastAPI; on Vercel
// VITE_API_BASE points at the Render service (https://<name>.onrender.com/api).
export const BASE = (import.meta.env.VITE_API_BASE || '/api').replace(/\/$/, '')
const ORIGIN = BASE.replace(/\/api$/, '')
const CLIENT_KEY = 'skinsight.client'

// A random id for this browser so your own screenings stay visible only to you.
export function clientId() {
  try {
    let id = localStorage.getItem(CLIENT_KEY)
    if (!id) {
      id = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2) + Date.now().toString(36))
      localStorage.setItem(CLIENT_KEY, id)
    }
    return id
  } catch {
    return 'session-' + (window.__ssid ||= String(Math.random()).slice(2))
  }
}

export const assetUrl = (path) => (path?.startsWith('/') ? ORIGIN + path : path)

export class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status }
}

async function fail(res) {
  let msg = res.status === 429 ? 'Too many requests. Wait a minute and try again.' : `Request failed (${res.status})`
  try {
    const j = await res.json()
    if (typeof j.detail === 'string') msg = j.detail
    else if (Array.isArray(j.detail)) msg = j.detail.map((d) => d.msg).join('; ')
  } catch { /* not json */ }
  throw new ApiError(res.status, msg)
}

export async function api(path, { signal } = {}) {
  const res = await fetch(BASE + path, { headers: { Accept: 'application/json', 'X-Client-Id': clientId() }, signal })
  if (!res.ok) await fail(res)
  return res.json()
}

export async function health() {
  const res = await fetch(ORIGIN + '/health', { cache: 'no-store' })
  if (!res.ok) throw new ApiError(res.status, 'not ready')
  return res.json()
}

// POST /analyze?stream=true and call onStep for each agent as it finishes. Resolves to the saved screening.
export async function analyze(form, onStep, { signal } = {}) {
  const res = await fetch(BASE + '/analyze?stream=true', {
    method: 'POST', body: form, headers: { 'X-Client-Id': clientId() }, signal,
  })
  if (!res.ok) await fail(res)
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buf = '', result = null
  for (;;) {
    const { done, value } = await reader.read()
    if (value) buf += decoder.decode(value, { stream: !done })
    let nl
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl).trim()
      buf = buf.slice(nl + 1)
      if (!line) continue
      const msg = JSON.parse(line)
      if (msg.type === 'step') onStep?.(msg.step)
      else if (msg.type === 'result') result = msg.screening
    }
    if (done) break
  }
  if (!result) throw new ApiError(500, 'The analysis stopped before it finished. Please try again.')
  return result
}
