export const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";
const WS_BASE = API_BASE.replace(/^http/, "ws");

export function wsUrlForSession(sessionId) {
  return `${WS_BASE}/ws/session/${encodeURIComponent(sessionId)}`;
}

async function getJSON(path) {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) throw new Error(`${path} -> ${res.status}`);
  return res.json();
}

export const fetchMudras = () => getJSON("/api/knowledge/mudras");
export const fetchMudra = (id) => getJSON(`/api/knowledge/mudras/${id}`);
export const fetchRasas = () => getJSON("/api/knowledge/rasas");
export const fetchStatus = () => getJSON("/api/knowledge/status");
export const fetchHistory = (sessionId, limit = 100) =>
  getJSON(`/api/history?session_id=${encodeURIComponent(sessionId)}&limit=${limit}`);
export const fetchStats = () => getJSON("/api/history/stats");
export const fetchStories = () => getJSON("/api/stories");
export const fetchStory = (id) => getJSON(`/api/stories/${id}`);
