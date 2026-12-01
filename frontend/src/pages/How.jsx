import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { TierPill } from '../components/Result'
import { useReveal } from '../components/useReveal'

const FLOW = [
  { n: '01', t: 'Vision specialist', d: 'OpenCV checks sharpness and light, finds the lesion, and measures asymmetry, border shape and dermoscopic colours. An LLM turns the numbers into a plain description.' },
  { n: '02', t: 'Clinical risk evaluator', d: 'Combines the image features, a classifier estimate over 7 lesion types and the reported symptoms, then proposes Urgent, Monitor or Routine.' },
  { n: '03', t: 'Safety auditor', d: 'A second LLM checks the proposal against the mandatory rules. If it disagrees, it sends the case back with feedback, up to two times.' },
  { n: '04', t: 'Safety gate', d: 'Plain Python with no model calls. It applies five fixed rules and can only raise the tier, never lower it. Same input, same answer, every time.', gate: true },
]
const ABCD = [
  { l: 'A', t: 'Asymmetry', d: 'The outline is folded along its two main axes. 0 means the halves match; higher means lopsided.' },
  { l: 'B', t: 'Border', d: 'Perimeter² ÷ (4π × area). A circle scores 1.0; notched or blurry edges score higher.' },
  { l: 'C', t: 'Colour', d: 'Each pixel is matched to six dermoscopy colours: white, red, light and dark brown, blue-grey, black.' },
  { l: 'D', t: 'Diameter', d: 'You enter it, because a phone photo has no scale. Over 6 mm is a classic warning sign.' },
]

export default function How() {
  const [rules, setRules] = useState(null)
  const [hp, setHp] = useState(null)
  const ref = useReveal()
  useEffect(() => {
    api('/rules').then(setRules).catch(() => {})
    api('/health').then(setHp).catch(() => {})
  }, [])

  return (
    <div className="page" ref={ref}>
      <section className="hero">
        <p className="eyebrow">How it works</p>
        <h1>Agents reason. <span className="mark">Code decides</span> the floor.</h1>
        <p className="lede">LLM agents are good at weighing evidence and explaining it, but they can misapply a rule. So the last word on safety belongs to a few lines of deterministic code.</p>
      </section>

      <div className="flow">
        {FLOW.map((f) => (
          <article key={f.n} className={`flow-card reveal ${f.gate ? 'gate' : ''}`}>
            <span className="num">{f.n}</span>
            <h3>{f.t}</h3>
            <p>{f.d}</p>
          </article>
        ))}
      </div>

      <section className="section reveal" aria-labelledby="rules-h">
        <h2 id="rules-h">The five gate rules</h2>
        <p>Each rule sets a minimum tier. The gate takes the agents’ tier and raises it to the highest minimum that applies.</p>
        <ul className="rules">
          {(rules?.rules || []).map((r) => (
            <li key={r.id} className="rule"><span className="rid">{r.id}</span><span>{r.text}</span><TierPill tier={r.minimum} /></li>
          ))}
          {!rules && <li className="muted">Loading rules…</li>}
        </ul>
      </section>

      <section className="section reveal" aria-labelledby="abcd-h">
        <h2 id="abcd-h">What the vision agent measures</h2>
        <p>The ABCD rule is how dermatologists describe a spot at a glance. SkinSight measures each one from the photo.</p>
        <div className="abcd">
          {ABCD.map((a) => (
            <div key={a.l} className="flow-card"><span className="letter">{a.l}</span><h3>{a.t}</h3><p>{a.d}</p></div>
          ))}
        </div>
      </section>

      <section className="section reveal" aria-labelledby="honest-h">
        <h2 id="honest-h">What to know before trusting it</h2>
        <div className="flow">
          <article className="flow-card"><h3>Not a diagnosis</h3><p>SkinSight sorts spots into how soon to get them checked. Only a clinician can diagnose. See one if you are worried, whatever the tier says.</p></article>
          <article className="flow-card"><h3>The classifier</h3><p>{hp?.classifier === 'cnn' ? 'A ResNet-18 trained on HAM10000 estimates the lesion type.' : 'This demo uses a transparent feature-based estimator, not a trained CNN, so its percentages are illustrative. A ResNet-18 can be trained on HAM10000 and switched in.'}</p></article>
          <article className="flow-card"><h3>The agents</h3><p>{hp?.llm ? `The three agents reason with ${hp.llm_model}. If Gemini is unavailable they fall back to rule-based reasoners.` : 'No Gemini key is set on this server, so the three agents use their built-in rule-based reasoners. Add a key and they reason with Gemini.'}</p></article>
          <article className="flow-card"><h3>Your photos</h3><p>Photos are processed in memory, shown only to the browser that sent them, and gone when the demo server restarts.</p></article>
        </div>
      </section>

      <p className="section"><Link className="btn primary" to="/">Try a screening</Link></p>
    </div>
  )
}
