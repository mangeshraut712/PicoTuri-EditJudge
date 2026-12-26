// Pages and the frontend-only preview run without the Python API. An explicit remote origin still wins.
export function isPagesPreview(hostname = window.location.hostname) {
  const configured = typeof __API_BASE_URL__ !== 'undefined' && __API_BASE_URL__
  return !configured && (import.meta.env.MODE === 'examples' || hostname.endsWith('.github.io'))
}
