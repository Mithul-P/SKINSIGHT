import { NavLink, Outlet, Link } from 'react-router-dom'
import { ThemeToggle } from '../theme'
import { Logo } from './icons'

export default function Layout() {
  return (
    <>
      <a className="sr-only" href="#main">Skip to content</a>
      <header className="topbar">
        <Link to="/" className="brand" aria-label="SkinSight home">
          <Logo />
          <span className="brand-name">SkinSight</span>
          <span className="chip hide-sm">screening aid · not a diagnosis</span>
        </Link>
        <nav className="nav" aria-label="Main">
          <NavLink to="/" end>Screen</NavLink>
          <NavLink to="/history">History</NavLink>
          <NavLink to="/how-it-works">How it works</NavLink>
        </nav>
        <div className="top-actions">
          <span className="guest" title="Public demo: you are signed in as a guest">Guest</span>
          <ThemeToggle />
        </div>
      </header>
      <main id="main"><Outlet /></main>
      <footer className="footer">
        <span>SkinSight is a screening-triage aid for SDG 3, not a medical diagnosis. Always see a qualified clinician.</span>
        <span className="mono">Demo data resets when the server sleeps</span>
      </footer>
    </>
  )
}
