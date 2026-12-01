// The API sleeps when idle (Render free plan) and re-seeds demo data when it wakes.
// Ping /health first; if it is slow, show a waking screen until it answers.
import { useEffect, useState } from 'react'
import { health } from '../api'
import { Logo } from './icons'

export default function ServerWake({ children }) {
  const [state, setState] = useState('checking') // checking | waking | ready
  const [secs, setSecs] = useState(0)

  useEffect(() => {
    let alive = true, timer = 0
    const slow = setTimeout(() => alive && setState((s) => (s === 'ready' ? s : 'waking')), 2000)
    const tick = setInterval(() => alive && setSecs((s) => s + 1), 1000)
    const ping = async () => {
      try {
        const h = await health()
        if (alive && h?.status) { setState('ready'); clearInterval(tick); return }
      } catch { /* still asleep */ }
      if (alive) timer = setTimeout(ping, 3000)
    }
    ping()
    return () => { alive = false; clearTimeout(slow); clearTimeout(timer); clearInterval(tick) }
  }, [])

  if (state === 'ready') return children
  if (state === 'checking') return null
  return (
    <div className="center-page">
      <div className="wake-card rise" role="status" aria-live="polite">
        <div className="brand"><Logo width="26" height="26" /><span className="brand-name">SkinSight</span></div>
        <h2>Waking the demo server</h2>
        <p className="muted">The server sleeps when nobody is using it. It is starting up and preparing fresh demo screenings. This usually takes under a minute.</p>
        <div className="wake-bar"><span /></div>
        <p className="mono small muted">{secs}s</p>
      </div>
    </div>
  )
}
