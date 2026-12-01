import { BrowserRouter, Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
import ServerWake from './components/ServerWake'
import Detail from './pages/Detail'
import History from './pages/History'
import How from './pages/How'
import Screen from './pages/Screen'

export default function App() {
  return (
    <ServerWake>
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route index element={<Screen />} />
            <Route path="history" element={<History />} />
            <Route path="history/:id" element={<Detail />} />
            <Route path="how-it-works" element={<How />} />
            <Route path="*" element={<div className="page"><section className="hero"><h1>Page not found</h1></section></div>} />
          </Route>
        </Routes>
      </BrowserRouter>
    </ServerWake>
  )
}
