const AGENTS = {
  vision: { name: 'Vision specialist', role: 'Checks the photo, then measures shape, border and colours with OpenCV and describes the lesion.' },
  risk: { name: 'Clinical risk evaluator', role: 'Weighs the features, classifier estimate and symptoms, and proposes a tier.' },
  auditor: { name: 'Safety auditor', role: 'Checks the proposal against the clinical rules and sends it back if it disagrees.' },
  gate: { name: 'Safety gate', role: 'Plain-code rules that can raise the tier but never lower it.' },
}
const ORDER = ['vision', 'risk', 'auditor', 'gate']
const ENGINE = { gemini: 'Gemini', rules: 'rule-based', code: 'plain code · no AI', opencv: 'OpenCV' }

function nextAgent(trace) {
  const last = trace[trace.length - 1]
  if (!last) return 'vision'
  if (last.agent === 'vision') return last.summary.startsWith('Photo rejected') ? null : 'risk'
  if (last.agent === 'risk') return 'auditor'
  if (last.agent === 'auditor') return last.approved === false && !last.summary.startsWith('Retry limit') ? 'risk' : 'gate'
  return null
}

export default function Pipeline({ trace = [], running = false, failed = false }) {
  const items = trace.map((t, i) => ({ ...t, key: i, state: t.agent === 'auditor' && t.approved === false ? 'rejected' : 'done' }))
  if (failed && items.length && items[0].agent === 'vision' && items[0].summary.startsWith('Photo rejected')) items[0].state = 'rejected'
  const next = running || !trace.length ? nextAgent(trace) : null
  if (next) {
    items.push({ agent: next, key: 'next', state: running ? 'active' : 'wait' })
    ORDER.slice(ORDER.indexOf(next) + 1).forEach((a) => items.push({ agent: a, key: 'w-' + a, state: 'wait' }))
  }
  return (
    <ol className="steps" aria-live="polite">
      {items.map((it, i) => {
        const info = AGENTS[it.agent]
        const n = ORDER.indexOf(it.agent) + 1
        return (
          <li key={it.key} className={`step ${it.state}`}>
            <div className="step-rail">
              <span className="dot" aria-hidden="true">{it.state === 'done' ? '✓' : it.state === 'rejected' ? '↺' : n}</span>
              <span className="line" />
            </div>
            <div className="step-body">
              <div className="step-name">
                <strong>{it.title || info.name}</strong>
                {it.engine && <span className={`tag ${it.agent === 'gate' ? 'accent' : ''}`}>{ENGINE[it.engine] || it.engine}</span>}
                {it.state === 'active' && <span className="small muted">working…</span>}
                <span className="sr-only">{it.state === 'wait' ? 'waiting' : it.state}</span>
              </div>
              {!it.summary && <p className="small muted" style={{ margin: '4px 0 0' }}>{info.role}</p>}
              {it.summary && (
                <div className="out rise">
                  <strong>{it.summary}</strong>
                  {it.detail && <p>{it.detail}</p>}
                </div>
              )}
            </div>
          </li>
        )
      })}
    </ol>
  )
}
