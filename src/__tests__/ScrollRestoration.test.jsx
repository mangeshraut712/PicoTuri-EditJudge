import { vi } from 'vitest'
import { act, fireEvent, render } from '@testing-library/react'
import { createMemoryRouter, RouterProvider } from 'react-router-dom'
import { DashboardRoute } from '../App'

vi.mock('../pages/AlgorithmsPage', () => ({ default: function AlgorithmsPageMock() {
  return <h2>Algorithms page</h2>
} }))
vi.mock('../pages/PerformanceDashboard', () => ({ default: function PerformanceDashboardMock() {
  return <h2>Performance page</h2>
} }))
vi.mock('../pages/ResearchPage', () => ({ default: function ResearchPageMock() {
  return <h2>Research page</h2>
} }))

beforeEach(() => {
  vi.spyOn(window, 'scrollTo').mockImplementation(() => {})
})
afterEach(() => window.scrollTo.mockRestore())

test('restores each page after scrolling a shorter destination', async () => {
  const router = createMemoryRouter([{ path: '*', element: <DashboardRoute /> }], {
    initialEntries: ['/research/'],
  })
  const view = render(<RouterProvider router={router} />)
  try {
    window.scrollTo.mockClear()
    vi.stubGlobal('scrollY', 4200)
    fireEvent.scroll(window)
    await act(() => router.navigate('/'))
    expect(window.scrollTo).toHaveBeenLastCalledWith(0, 0)
    vi.stubGlobal('scrollY', 230)
    fireEvent.scroll(window)
    await act(() => router.navigate(-1))
    expect(window.scrollTo).toHaveBeenLastCalledWith(0, 4200)
    await act(() => router.navigate(1))
    expect(window.scrollTo).toHaveBeenLastCalledWith(0, 230)
  } finally {
    view.unmount()
    router.dispose()
    vi.unstubAllGlobals()
  }
})
