import { vi } from 'vitest'
import { act, fireEvent, render, screen } from '@testing-library/react'
import { createMemoryRouter, MemoryRouter, RouterProvider } from 'react-router-dom'
import App from '../App'

vi.mock('../pages/AlgorithmsPage', () => ({ default: function AlgorithmsPageMock() {
  return <h2>Algorithms page</h2>
} }))
vi.mock('../pages/PerformanceDashboard', () => ({ default: function PerformanceDashboardMock() {
  return <h2>Performance page</h2>
} }))
vi.mock('../pages/ResearchPage', () => ({ default: function ResearchPageMock() {
  return <h2>Research page</h2>
} }))

const renderApp = () => render(<MemoryRouter><App /></MemoryRouter>)
const openMenu = () => fireEvent.click(screen.getByRole('button', { name: 'Open navigation menu' }))
const expectClosed = () => {
  expect(screen.getByRole('button', { name: 'Open navigation menu' })).toHaveAttribute('aria-expanded', 'false')
  expect(screen.queryByRole('button', { name: 'Dismiss navigation menu' })).not.toBeInTheDocument()
}

test.each(['/research/', '/performance/'])('marks the active page for %s', path => {
  render(<MemoryRouter initialEntries={[path]}><App /></MemoryRouter>)
  openMenu()
  expect(screen.getByRole('link', { current: 'page' })).toHaveAttribute('href', path.slice(0, -1))
})

test('opens and closes the menu repeatedly through the App state', () => {
  renderApp()
  expectClosed()
  for (let attempt = 0; attempt < 2; attempt += 1) {
    openMenu()
    const close = screen.getByRole('button', { name: 'Close navigation menu' })
    expect(close).toHaveAttribute('aria-expanded', 'true')
    expect(close).toHaveAttribute('aria-controls', 'primary-navigation')
    fireEvent.click(close)
    expectClosed()
  }
})

test('releases the mobile menu and restores toggle focus on Back and Forward', async () => {
  const router = createMemoryRouter([{ path: '*', element: <App /> }], {
    initialEntries: ['/', '/research'],
  })
  render(<RouterProvider router={router} />)

  for (const [delta, heading] of [[-1, 'Algorithms page'], [1, 'Research page']]) {
    openMenu()
    screen.getAllByRole('link')[0].focus()
    await act(async () => { await router.navigate(delta) })

    expect(screen.getByRole('heading', { name: heading })).toBeInTheDocument()
    expectClosed()
    expect(screen.getByRole('button', { name: 'Open navigation menu' })).toHaveFocus()
    expect(fireEvent.keyDown(document, { key: 'Tab', shiftKey: true })).toBe(true)
  }
})

test('closes through the overlay and can be reopened', () => {
  renderApp()
  openMenu()
  fireEvent.click(screen.getByRole('button', { name: 'Dismiss navigation menu' }))
  expectClosed()
  openMenu()
  expect(screen.getByRole('button', { name: 'Close navigation menu' })).toHaveAttribute('aria-expanded', 'true')
})

test('closes the menu with Escape and keeps focus inside it', () => {
  renderApp()
  openMenu()
  const close = screen.getByRole('button', { name: 'Close navigation menu' })
  expect(close).toHaveFocus()
  const links = screen.getAllByRole('link')
  links[0].focus()
  fireEvent.keyDown(document, { key: 'Tab' })
  expect(links[0]).toHaveFocus()
  links[links.length - 1].focus()
  fireEvent.keyDown(document, { key: 'Tab' })
  expect(close).toHaveFocus()
  fireEvent.keyDown(document, { key: 'Tab', shiftKey: true })
  expect(links[links.length - 1]).toHaveFocus()

  const cancelled = new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true })
  cancelled.preventDefault()
  document.dispatchEvent(cancelled)
  expect(screen.getByRole('button', { name: 'Close navigation menu' })).toHaveAttribute('aria-expanded', 'true')

  fireEvent.keyDown(document, { key: 'Escape' })
  expectClosed()
})

test('returns focus to the menu button when Escape closes the menu', () => {
  renderApp()
  openMenu()
  const links = screen.getAllByRole('link')
  links[links.length - 1].focus()
  expect(links[links.length - 1]).toHaveFocus()

  fireEvent.keyDown(document, { key: 'Escape' })
  expectClosed()
  expect(screen.getByRole('button', { name: 'Open navigation menu' })).toHaveFocus()
})

test('describes demo contents instead of a live backend status', () => {
  renderApp()
  expect(screen.getByText('Not a live health check.')).toBeInTheDocument()
  expect(screen.getByText('Optional local server')).toBeInTheDocument()
  expect(screen.queryByText('API configured')).not.toBeInTheDocument()
  expect(screen.queryByText('Port 5001')).not.toBeInTheDocument()
})

test.each([/Performance/, /PicoTuri/, /Algorithms/])('restores focus after activating %s in the drawer', name => {
  renderApp()
  openMenu()
  const link = screen.getByRole('link', { name })
  link.focus()
  fireEvent.click(link)
  expectClosed()
  expect(screen.getByRole('button', { name: 'Open navigation menu' })).toHaveFocus()
})

test('keeps focus on a permanent sidebar link when the drawer is closed', () => {
  renderApp()
  const link = screen.getByRole('link', { name: /Performance/ })
  link.focus()
  fireEvent.click(link)
  expect(link).toHaveFocus()
})

test('closes when navigating to a page or clicking the home logo', () => {
  renderApp()
  openMenu()
  fireEvent.click(screen.getByRole('link', { name: /Performance/ }))
  expect(screen.getByRole('heading', { name: 'Performance page' })).toBeInTheDocument()
  expectClosed()
  openMenu()
  fireEvent.click(screen.getByRole('link', { name: /PicoTuri/ }))
  expect(screen.getByRole('heading', { name: 'Algorithms page' })).toBeInTheDocument()
  expectClosed()
})

test('closes the open drawer when the viewport grows to the desktop breakpoint', () => {
  const realMatchMedia = window.matchMedia
  const listeners = []
  const media = {
    matches: false,
    addEventListener: (_type, listener) => listeners.push(listener),
    removeEventListener: (_type, listener) => listeners.splice(listeners.indexOf(listener), 1),
  }
  window.matchMedia = vi.fn(() => media)
  try {
    renderApp()
    openMenu()
    expect(screen.getByRole('button', { name: 'Close navigation menu' })).toHaveAttribute('aria-expanded', 'true')

    media.matches = true
    act(() => listeners.forEach((listener) => listener()))

    expectClosed()
  } finally {
    window.matchMedia = realMatchMedia
  }
})
