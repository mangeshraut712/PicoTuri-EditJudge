// Pages cannot serve the local Python API. An explicit remote origin still wins.
export function isPagesPreview(hostname = window.location.hostname) {
  const configured = typeof __API_BASE_URL__ !== 'undefined' && __API_BASE_URL__
  return !configured && hostname.endsWith('.github.io')
}
