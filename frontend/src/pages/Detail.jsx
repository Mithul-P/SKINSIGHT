import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { api } from '../api'
import { when } from '../format'
import { Arrow } from '../components/icons'
import LesionView from '../components/LesionView'
import Pipeline from '../components/Pipeline'
import Result from '../components/Result'

export default function Detail() {
  const { id } = useParams()
  const [s, setS] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    setS(null); setError('')
    api(`/screenings/${id}`).then(setS).catch((e) => setError(e.message))
  }, [id])

  return (
    <div className="page">
      <Link to="/history" className="back"><Arrow /> All screenings</Link>
      {error && <div className="empty error" role="alert"><strong className="mono">Not found</strong><span>{error}</span></div>}
      {!s && !error && <p className="muted">Loading…</p>}
      {s && (
        <>
          <section className="hero" style={{ paddingTop: 12 }}>
            <p className="eyebrow">{when(s.created_at)} · {s.source === 'demo' ? 'demo case' : s.source === 'sample' ? 'sample photo' : 'your photo'} · agents: {s.engine === 'gemini' ? 'Gemini' : 'rule-based'}</p>
            <h1 style={{ fontSize: 'clamp(26px, 3.4vw, 40px)' }}>{s.body_site}, {s.diameter_mm.toFixed(1)} mm</h1>
          </section>
          <div className="detail-grid">
            <div className="stack">
              <section className="panel">
                <LesionView src={s.image} contour={s.vision?.contour} diameter={s.diameter_mm} alt={`Lesion on ${s.body_site}`} />
              </section>
              <section className="panel" aria-labelledby="trace-h">
                <div className="panel-head"><h2 id="trace-h" className="panel-title">Agent trace</h2><span className="small muted">{s.trace.length} steps</span></div>
                <Pipeline trace={s.trace} failed={!s.quality_passed} />
              </section>
            </div>
            <section className="panel" aria-labelledby="r-h">
              <div className="panel-head"><h2 id="r-h" className="panel-title">Triage result</h2></div>
              <Result s={s} />
            </section>
          </div>
        </>
      )}
    </div>
  )
}
