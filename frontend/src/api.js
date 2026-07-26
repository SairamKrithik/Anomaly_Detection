// REST API Client for SOC Analyst Operations Console

let rawUrl = String(import.meta.env.VITE_API_BASE_URL || "").trim();

if (typeof window !== "undefined" && window.location && window.location.hostname.includes("onrender.com")) {
  // Deployed on Render: derive public HTTPS backend hostname from dashboard hostname
  // e.g. "soc-anomaly-dashboard-a1b2.onrender.com" -> "soc-anomaly-backend-a1b2.onrender.com"
  const backendHost = window.location.hostname.replace("dashboard", "backend");
  rawUrl = `https://${backendHost}`;
} else if (!rawUrl || rawUrl === "undefined" || rawUrl === "null") {
  rawUrl = "http://localhost:8000";
} else if (!rawUrl.startsWith("http://") && !rawUrl.startsWith("https://")) {
  rawUrl = `https://${rawUrl}`;
}

const API_BASE_URL = rawUrl;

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
