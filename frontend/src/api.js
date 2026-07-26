// REST API Client for SOC Analyst Operations Console

// When deployed as a single service (FastAPI serves the React build),
// API calls go to the same origin (empty string = relative URL).
// For local dev with separate Vite dev server, fall back to localhost:8000.
const envUrl = String(import.meta.env.VITE_API_BASE_URL || "").trim();

let API_BASE_URL;
if (envUrl && envUrl !== "undefined" && envUrl !== "null") {
  // Explicit env var set (e.g. local override or custom deploy)
  API_BASE_URL = envUrl.startsWith("http") ? envUrl : `https://${envUrl}`;
} else if (typeof window !== "undefined" && window.location.port !== "5173") {
  // Not on Vite dev server → same-origin deployment (FastAPI serves frontend)
  API_BASE_URL = window.location.origin;
} else {
  // Vite dev server on port 5173 → proxy to local backend
  API_BASE_URL = "http://localhost:8000";
}

export const getApiBaseUrl = () => API_BASE_URL;

export const getWsUrl = () => {
  const url = new URL(API_BASE_URL);
  const protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${url.host}/stream`;
};

export async function fetchAlerts(limit = 50, entityId = null) {
  try {
    let endpoint = `${API_BASE_URL}/alerts?limit=${limit}`;
    if (entityId) {
      endpoint += `&entity_id=${encodeURIComponent(entityId)}`;
    }
    const res = await fetch(endpoint);
    if (!res.ok) throw new Error(`HTTP error! status: ${res.status}`);
    return await res.json();
  } catch (err) {
    console.error("Error fetching alerts:", err);
    return [];
  }
}

export async function fetchEntityHistory(entityId) {
  try {
    const endpoint = `${API_BASE_URL}/entities/${encodeURIComponent(entityId)}/history`;
    const res = await fetch(endpoint);
    if (!res.ok) throw new Error(`HTTP error! status: ${res.status}`);
    return await res.json();
  } catch (err) {
    console.error(`Error fetching entity history for ${entityId}:`, err);
    return { entity_id: entityId, recent_alerts: [], profile_snapshot: {} };
  }
}

export async function fetchHealth() {
  try {
    const res = await fetch(`${API_BASE_URL}/health`);
    if (!res.ok) return { status: "unhealthy", models_loaded: false };
    return await res.json();
  } catch (err) {
    return { status: "unreachable", models_loaded: false };
  }
}
