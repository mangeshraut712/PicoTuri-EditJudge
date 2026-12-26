import { useLayoutEffect, useState } from 'react'
import { Link, Routes, Route, useLocation, useNavigationType } from 'react-router-dom'
import Navigation from './components/layout/Navigation'
import AlgorithmsPage from './pages/AlgorithmsPage'
import PerformanceDashboard from './pages/PerformanceDashboard'
import ResearchPage from './pages/ResearchPage'

function App() {
  const [navigationOpen, setNavigationOpen] = useState(false)

  const { pathname, hash } = useLocation()
  const navigationType = useNavigationType()

  // Leave direct visits, fragment links and Back/Forward restoration to the browser.
  useLayoutEffect(() => {
    if (navigationType === 'PUSH' && !hash) window.scrollTo(0, 0)
  }, [pathname, hash, navigationType])

  return (
    <div className="min-h-screen bg-[#101719]">
      {/* Navigation Sidebar */}
      <Navigation
        isOpen={navigationOpen}
        onToggle={setNavigationOpen}
      />

      {/* Main Content */}
      <Routes>
        <Route path="/" element={<AlgorithmsPage />} />
        <Route path="/performance" element={<PerformanceDashboard />} />
        <Route path="/research" element={<ResearchPage />} />
        <Route path="*" element={
          <main className="p-8 pt-24 text-white lg:ml-80 lg:pt-8">
            <h1 className="mb-4 text-3xl font-bold">Page not found</h1>
            <Link className="text-cyan-300 underline" to="/">Back to Algorithms</Link>
          </main>
        } />
      </Routes>
    </div>
  )
}

export default App
