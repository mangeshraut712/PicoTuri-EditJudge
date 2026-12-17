import { afterEach, test, expect, vi } from 'vitest'
import { isPagesPreview } from '../utils/pagesPreview'

afterEach(() => vi.unstubAllGlobals())

test('uses examples only for the unconfigured Pages deployment', () => {
  expect(isPagesPreview('mangeshraut712.github.io')).toBe(true)
  expect(isPagesPreview('localhost')).toBe(false)
  expect(isPagesPreview('app.example.org')).toBe(false)
  vi.stubGlobal('__API_BASE_URL__', 'https://api.example.org')
  expect(isPagesPreview('mangeshraut712.github.io')).toBe(false)
})
