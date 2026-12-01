import { useEffect, useMemo, useState } from 'react'
import { useNavigate, Link } from 'react-router-dom'
import { api } from '../api'
import { TIER_TEXT, when } from '../format'
import { TierPill } from '../components/Result'
import { useReveal } from '../components/useReveal'

const FILTERS = ['All', 'URGENT', 'MONITOR', 'ROUTINE', 'Mine']

export default function History() {
  const [rows, setRows] = useState(null)
  const [stats, setStats] = useState(null)
  const [error, setError] = useState('')
  const [filter, setFilter] = useState('All')
  const nav = useNavigate()
  const ref = useReveal()

  useEffect(() => {
    Promise.all([api('/screenings?limit=200'), api('/stats')])
      .then(([r, s]) => { setRows(r); setStats(s) })
      .catch((e) => setError(e.message))
  }, [])

  const shown = useMemo(() => (rows || []).filter((r) =>
    filter === 'All' ? true : filter === 'Mine' ? r.mine : r.final_tier === filter), [rows, filter])

  return (
    <div className="page" ref={ref}>
      <section className="hero">
        <p className="eyebrow">History</p>
        <h1>Every screening, and <span className="mark">why</span> it landed where it did.</h1>
        <p className="lede">Demo cases plus your own. Photos you upload are visible only in this browser and disappear when the server restarts.</p>
      </section>

      {error && <div className="empty error" role="alert">{error}</div>}
      {stats && (
        <div className="tiles reveal">
          <div className="tile"><div className="k">Screenings</div><div className="v">{stats.total}</div></div>
          <div className="tile"><div className="k">Urgent</div><div className="v" style={{ color: 'var(--urgent)' }}>{stats.by_tier.URGENT}</div></div>
          <div className="tile"><div className="k">Monitor</div><div className="v" style={{ color: 'var(--monitor)' }}>{stats.by_tier.MONITOR}</div></div>
          <div className="tile"><div className="k">Routine</div><div className="v" style={{ color: 'var(--routine)' }}>{stats.by_tier.ROUTINE}</div></div>
          <div className="tile"><div className="k">Sent back by the auditor</div><div className="v">{stats.auditor_rejections}</div></div>
          <div className="tile"><div className="k">Raised by the gate</div><div className="v">{stats.gate_escalations}</div></div>
        </div>
      )}

      <div className="filters reveal" role="group" aria-label="Filter by tier">
        {FILTERS.map((f) => (
          <button key={f} type="button" className="pill" aria-pressed={filter === f} onClick={() => setFilter(f)}>
            {TIER_TEXT[f] || f}
          </button>
        ))}
      </div>

      <div className="table-box reveal">
        <table>
          <thead>
            <tr><th>Photo</th><th>When</th><th>Body site</th><th>Size</th><th>Top estimate</th><th>Agents first said</th><th>Final</th></tr>
          </thead>
          <tbody>
            {rows === null && <tr><td colSpan="7" className="muted">Loading…</td></tr>}
            {rows && shown.length === 0 && <tr><td colSpan="7" className="muted">Nothing here yet. <Link to="/">Run a screening</Link>.</td></tr>}
            {shown.map((r) => (
              <tr key={r.id} onClick={() => nav(`/history/${r.id}`)}>
                <td><img className="thumb" src={r.image} alt="" /></td>
                <td className="mono small muted">{when(r.created_at)}</td>
                <td><Link className="row-link" to={`/history/${r.id}`} onClick={(e) => e.stopPropagation()}>{r.body_site}</Link>{r.mine && <span className="chip" style={{ marginLeft: 8 }}>yours</span>}</td>
                <td className="mono">{r.diameter_mm.toFixed(1)} mm</td>
                <td className="muted">{r.top_class || '—'}</td>
                <td className="muted">{r.first_proposal ? TIER_TEXT[r.first_proposal] : '—'}{r.retries > 0 && ' · sent back'}</td>
                <td><TierPill tier={r.final_tier} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
