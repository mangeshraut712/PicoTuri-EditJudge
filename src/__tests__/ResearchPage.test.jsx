import { fireEvent, render, screen } from '@testing-library/react'
import ResearchPage from '../pages/ResearchPage'

const publications = () => screen.getAllByRole('article')

test('filters publications by category and combines category with search', () => {
  render(<ResearchPage />)
  expect(publications()).toHaveLength(6)
  fireEvent.click(screen.getByRole('button', { name: 'Quality Assessment' }))
  expect(screen.getByRole('button', { name: 'Quality Assessment' })).toHaveAttribute('aria-pressed', 'true')
  expect(screen.getByRole('button', { name: 'All Papers' })).toHaveAttribute('aria-pressed', 'false')
  expect(publications()).toHaveLength(2)
  fireEvent.change(screen.getByRole('searchbox', { name: 'Search publications' }), { target: { value: 'semantic' } })
  expect(publications()).toHaveLength(1)
  fireEvent.change(screen.getByRole('searchbox', { name: 'Search publications' }), { target: { value: 'no matching publication' } })
  expect(screen.queryByRole('article')).not.toBeInTheDocument()
  expect(screen.getByText('No sample publications match this search.')).toBeInTheDocument()
  fireEvent.change(screen.getByRole('searchbox', { name: 'Search publications' }), { target: { value: '' } })
  fireEvent.click(screen.getByRole('button', { name: 'All Papers' }))
  expect(publications()).toHaveLength(6)
})

test.each(['sarah CHEN', 'ResNet'])('searches authors and keywords without case sensitivity: %s', query => {
  render(<ResearchPage />)
  fireEvent.change(screen.getByRole('searchbox', { name: 'Search publications' }), { target: { value: query } })
  expect(publications()).toHaveLength(1)
  expect(screen.getByRole('heading', { name: /Multi-Modal Image Editing/ })).toBeInTheDocument()
})

test('labels the bibliography as sample data and does not link fabricated DOIs', () => {
  render(<ResearchPage />)
  expect(screen.getByRole('note')).toHaveTextContent('Sample bibliography')
  expect(screen.getByText('DOI 10.1109/CVPR57869.2024.01234')).toBeInTheDocument()
  expect(screen.queryByRole('link')).not.toBeInTheDocument()
  expect(screen.getByText('No citation trend data is available for this sample bibliography.')).toBeInTheDocument()
})

test('identifies each publication disclosure by title and reflects its expanded state', () => {
  render(<ResearchPage />)
  const cards = publications()
  const getTitle = card => card.querySelector('h3').textContent.trim()
  for (const card of cards) {
    const button = screen.getByRole('button', { name: `Read More: ${getTitle(card)}` })
    expect(button).toHaveAttribute('aria-expanded', 'false')
    expect(button).toHaveTextContent(/^Read More$/)
  }

  const title = getTitle(cards[1])
  fireEvent.click(screen.getByRole('button', { name: `Read More: ${title}` }))
  const expandedButton = screen.getByRole('button', { name: `Show Less: ${title}` })
  expect(expandedButton).toHaveAttribute('aria-expanded', 'true')
  expect(expandedButton).toHaveTextContent(/^Show Less$/)
  expect(screen.getByRole('button', { name: `Read More: ${getTitle(cards[0])}` })).toHaveAttribute('aria-expanded', 'false')
  expect(screen.getAllByRole('button', { name: /^Read More:/ })).toHaveLength(5)
  fireEvent.click(expandedButton)
  expect(screen.getByRole('button', { name: `Read More: ${title}` })).toHaveAttribute('aria-expanded', 'false')
})

test('summary counts distinct researchers across the full bibliography while filtering', () => {
  render(<ResearchPage />)
  const papers = publications()
  const names = papers.flatMap(card => card.querySelector('h3 + div').textContent.split(', '))
  const researchers = new Set(names).size
  expect(researchers).toBe(18)

  const checkSummary = () => {
    expect(screen.getByText('Researchers').previousElementSibling.textContent).toBe(String(researchers))
    expect(screen.getByText('Publications').previousElementSibling.textContent).toBe(String(papers.length))
    for (const label of ['Citations', 'Total Citations']) {
      expect(screen.getByText(label).previousElementSibling.textContent).toBe('785')
    }
  }
  checkSummary()
  fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'Sarah Chen' } })
  expect(publications()).toHaveLength(1)
  checkSummary()
})

test('matches pasted publication text without changing the input or category', () => {
  render(<ResearchPage />)
  const search = screen.getByRole('searchbox', { name: 'Search publications' })
  fireEvent.click(screen.getByRole('button', { name: 'Quality Assessment' }))

  for (const query of ['  Multi-Modal   Image ', 'Sarah\u00a0Chen', ' ResNet ']) {
    fireEvent.change(search, { target: { value: query } })
    expect(search).toHaveValue(query)
    expect(publications()).toHaveLength(1)
    expect(screen.getByRole('heading', { name: /Multi-Modal Image Editing/ })).toBeInTheDocument()
  }

  fireEvent.change(search, { target: { value: '   ' } })
  expect(publications()).toHaveLength(2)
})
