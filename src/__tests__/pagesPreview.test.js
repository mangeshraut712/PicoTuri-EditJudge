import { afterEach, test, expect, vi } from 'vitest'
import { isPagesPreview } from '../utils/pagesPreview'

afterEach(() => {
  vi.unstubAllGlobals()
  vi.unstubAllEnvs()
})

test('uses examples by default on unconfigured Pages deployments', () => {
  expect(isPagesPreview('mangeshraut712.github.io')).toBe(true)
  expect(isPagesPreview('localhost')).toBe(false)
  expect(isPagesPreview('app.example.org')).toBe(false)
  vi.stubGlobal('__API_BASE_URL__', 'https://api.example.org')
  expect(isPagesPreview('mangeshraut712.github.io')).toBe(false)
})

test('the examples build stays offline unless an API origin is configured', () => {
  vi.stubEnv('MODE', 'examples')
  expect(isPagesPreview('127.0.0.1')).toBe(true)
  vi.stubGlobal('__API_BASE_URL__', 'https://api.example.org')
  expect(isPagesPreview('127.0.0.1')).toBe(false)
})
