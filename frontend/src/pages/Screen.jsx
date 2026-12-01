import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { analyze, api, assetUrl } from '../api'
import { BODY_SITES, SYMPTOMS } from '../format'
import { Upload } from '../components/icons'
import LesionView from '../components/LesionView'
import Pipeline from '../components/Pipeline'
import Result from '../components/Result'

const MAX_BYTES = 8 * 1024 * 1024

export default function Screen() {
  const [samples, setSamples] = useState([])
  const [pick, setPick] = useState(null) // { kind: 'sample', id, url } | { kind: 'file', file, url }
  const [diameter, setDiameter] = useState(6.0)
  const [site, setSite] = useState('')
  const [symptoms, setSymptoms] = useState({})
  const [running, setRunning] = useState(false)
  const [trace, setTrace] = useState([])
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [over, setOver] = useState(false)
  const [elapsed, setElapsed] = useState(0)
  const fileRef = useRef(null)
  const abortRef = useRef(null)

  useEffect(() => {
    api('/samples').then((list) => {
      setSamples(list)
      if (list[1]) choose(list[1])
    }).catch(() => setError('Could not load the sample photos. Is the API running?'))
    return () => abortRef.current?.abort()
  }, [])

  useEffect(() => () => { if (pick?.kind === 'file') URL.revokeObjectURL(pick.url) }, [pick])

  const reset = () => { setTrace([]); setResult(null); setError('') }

  function choose(s) {
    setPick({ kind: 'sample', id: s.id, url: assetUrl(s.image_url) })
    setDiameter(s.diameter_mm)
    reset()
  }

  function takeFile(file) {
    if (!file) return
    if (!file.type.startsWith('image/')) return setError('Please choose a JPG or PNG photo.')
    if (file.size > MAX_BYTES) return setError('That photo is over 8 MB. Please use a smaller one.')
    setPick({ kind: 'file', file, url: URL.createObjectURL(file) })
    reset()
  }

  async function run() {
    if (!pick || running) return
    reset()
    setRunning(true)
    const form = new FormData()
    if (pick.kind === 'file') form.append('file', pick.file)
    else form.append('sample_id', pick.id)
    form.append('diameter_mm', String(diameter))
    form.append('body_site', site)
    SYMPTOMS.forEach((s) => form.append(s.key, symptoms[s.key] ? 'true' : 'false'))
    const started = performance.now()
    const ctrl = new AbortController()
    abortRef.current = ctrl
    try {
      const r = await analyze(form, (step) => setTrace((t) => [...t, step]), { signal: ctrl.signal })
      setTrace(r.trace)
      setResult(r)
      setElapsed((performance.now() - started) / 1000)
    } catch (e) {
      if (e.name !== 'AbortError') setError(e.message || 'Something went wrong. Please try again.')
    } finally {
      setRunning(false)
    }
  }

  const status = running ? `step ${Math.min(trace.length + 1, 9)}` : result ? `finished in ${elapsed.toFixed(1)} s` : 'idle'

  return (
    <div className="page">
      <section className="hero">
        <p className="eyebrow">Multi-agent dermatology triage · SDG 3</p>
        <h1>Three AI agents look at a skin spot. <span className="mark">One hard rule</span> keeps them honest.</h1>
        <p className="lede">Add a photo, its size and any symptoms, and watch each agent reason in turn. A plain-code safety gate runs last and can only make the result more cautious.</p>
      </section>

      <div className="grid3">
        <section className="panel lift stack" aria-labelledby="intake-h">
          <div className="panel-head" style={{ margin: 0 }}>
            <h2 id="intake-h" className="panel-title">01 · Intake</h2>
            <span className="small muted">JPG or PNG, up to 8 MB</span>
          </div>

          <input id="photo" ref={fileRef} type="file" accept="image/*" className="sr-only" onChange={(e) => { takeFile(e.target.files?.[0]); e.target.value = '' }} />
          {result?.quality_passed ? (
            <LesionView src={pick?.url} contour={result.vision.contour} diameter={diameter} alt="Your photo with the detected outline" />
          ) : (
            <label
              htmlFor="photo"
              className={`drop ${over ? 'over' : ''}`}
              onDragOver={(e) => { e.preventDefault(); setOver(true) }}
              onDragLeave={() => setOver(false)}
              onDrop={(e) => { e.preventDefault(); setOver(false); takeFile(e.dataTransfer.files?.[0]) }}
            >
              {pick ? <img src={pick.url} alt={pick.kind === 'file' ? 'Your photo' : 'Sample lesion photo'} /> : (
                <span className="drop-hint"><Upload />Drop a photo here or click to choose one</span>
              )}
              <span className="corner tl" /><span className="corner tr" /><span className="corner bl" /><span className="corner br" />
              {pick && <span className="size-tag">{Number(diameter).toFixed(1)} mm</span>}
            </label>
          )}

          <div>
            <span className="label">Or try a sample photo <span className="small">(generated, not real patients)</span></span>
            <div className="pills">
              {samples.map((s) => (
                <button key={s.id} type="button" className="pill sample-pill" aria-pressed={pick?.kind === 'sample' && pick.id === s.id} onClick={() => choose(s)} title={s.description}>
                  <img src={assetUrl(s.image_url)} alt="" />{s.title}
                </button>
              ))}
              <button type="button" className="pill" onClick={() => fileRef.current?.click()} aria-pressed={pick?.kind === 'file'}>Your photo…</button>
            </div>
          </div>

          <div>
            <label className="label" htmlFor="diam">Widest part of the spot</label>
            <div className="range-row">
              <input id="diam" className="range" type="range" min="1" max="20" step="0.1" value={diameter} onChange={(e) => { setDiameter(Number(e.target.value)); reset() }} />
              <span className="range-val">{Number(diameter).toFixed(1)} mm</span>
            </div>
            <span className="small muted">A pencil eraser is about 6 mm.</span>
          </div>

          <div>
            <label className="label" htmlFor="site">Where on the body (optional)</label>
            <select id="site" className="input" value={site} onChange={(e) => setSite(e.target.value)}>
              <option value="">Not given</option>
              {BODY_SITES.map((b) => <option key={b}>{b}</option>)}
            </select>
          </div>

          <fieldset style={{ border: 0, margin: 0, padding: 0 }}>
            <legend className="label">Symptoms in the last month</legend>
            <div className="checks">
              {SYMPTOMS.map((s) => (
                <label key={s.key} className="check">
                  <input type="checkbox" checked={!!symptoms[s.key]} onChange={(e) => { setSymptoms((x) => ({ ...x, [s.key]: e.target.checked })); reset() }} />
                  {s.label}
                </label>
              ))}
            </div>
          </fieldset>

          <button type="button" className="btn primary" onClick={run} disabled={!pick || running} style={{ minHeight: 48 }}>
            {running ? 'Agents working…' : result ? 'Run again' : 'Run screening'}
          </button>
        </section>

        <section className="panel lift" aria-labelledby="pipe-h">
          <div className="panel-head">
            <h2 id="pipe-h" className="panel-title">02 · Agent pipeline</h2>
            <span className="small muted">{status}</span>
          </div>
          <Pipeline trace={trace} running={running} failed={result && !result.quality_passed} />
        </section>

        <section className="panel lift" aria-labelledby="res-h">
          <div className="panel-head">
            <h2 id="res-h" className="panel-title">03 · Triage result</h2>
            {result && <Link className="small muted" to={`/history/${result.id}`}>Open report</Link>}
          </div>
          {error ? (
            <div className="empty error" role="alert"><strong className="mono">Something went wrong</strong><span>{error}</span></div>
          ) : result ? <Result s={result} /> : (
            <div className="empty">
              <span className="mono">{running ? 'Agents are working…' : 'No result yet'}</span>
              <span className="small" style={{ maxWidth: 260 }}>The tier, the features behind it and any rule the gate applied will appear here.</span>
            </div>
          )}
        </section>
      </div>
    </div>
  )
}
