const rawBaseUrl = (import.meta.env.VITE_API_BASE_URL ?? '').trim();

/**
 * Base URL for backend API requests.
 * Empty in local development so Vite's proxy handles /api, /mcp, and /health.
 * Set VITE_API_BASE_URL (e.g. https://YOUR-BACKEND.onrender.com) in production builds.
 */
export const API_BASE_URL = rawBaseUrl.replace(/\/+$/, '');

export function apiUrl(path: string): string {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  return API_BASE_URL ? `${API_BASE_URL}${normalizedPath}` : normalizedPath;
}
