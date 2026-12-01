import { TIER_TEXT, pct, symptomList } from '../format'

export function TierPill({ tier }) {
  if (!tier) return <span className="tier-pill tier-MONITOR">Retake</span>
  return <span className={`tier-pill tier-${tier}`}>{TIER_TEXT[tier]}</span>
}

export default function Result({ s }) {
  if (!s.quality_passed) {
    return (
      <div className="empty error rise" role="alert">
        <strong className="mono">Photo could not be used</strong>
        <span style={{ maxWidth: 300 }}>{s.quality_reason}</span>
      </div>
    )
  }
  const v = s.vision, gate = s.gate, top = s.classifier?.top || []
  const raised = gate?.fired?.filter((r) => r.changed_tier) || []
  const symptoms = symptomList(s.symptoms)
  return (
    <div className="stack rise">
      <div className={`tier-box tier-${s.final_tier}`}>
        <span className="t-label">Final tier</span>
        <span className="t-tier">{TIER_TEXT[s.final_tier]}</span>
        <span className="t-advice">{s.advice}</span>
      </div>
      {gate?.escalated ? (
        <p className="note">The safety gate raised the agents’ <strong>{TIER_TEXT[gate.proposed_tier]}</strong> to <strong>{TIER_TEXT[gate.final_tier]}</strong>. {raised.map((r) => `${r.id}: ${r.text}`).join(' ')}</p>
      ) : s.retries > 0 ? (
        <p className="note">The safety auditor sent the first proposal ({TIER_TEXT[s.first_proposal]}) back {s.retries === 1 ? 'once' : `${s.retries} times`} before approving it.</p>
      ) : null}
      {symptoms.length > 0 && <p className="note">Symptoms reported: {symptoms.join(', ')}.</p>}
      <div>
        <span className="label">ABCD features from the photo</span>
        <div className="metrics">
          <div className="metric"><div className="k">Asymmetry</div><div className="v">{v.asymmetry.toFixed(2)}</div></div>
          <div className="metric"><div className="k">Border</div><div className="v">{v.border_irregular ? 'Irregular' : 'Regular'} <span className="small muted">{v.border_index.toFixed(2)}</span></div></div>
          <div className="metric"><div className="k">Colours</div><div className="v">{v.colour_count}</div><div className="small muted">{v.colours.join(', ')}</div></div>
          <div className="metric"><div className="k">Diameter</div><div className="v">{s.diameter_mm.toFixed(1)} mm</div></div>
        </div>
      </div>
      <div>
        <span className="label">Classifier estimate <span className="small">({s.classifier.method === 'cnn' ? 'CNN' : 'feature-based, illustrative'})</span></span>
        <div className="bars">
          {top.slice(0, 4).map((t) => (
            <div className="bar-row" key={t.code}>
              <span>{t.label}</span>
              <span className="bar-track"><span className="bar-fill" style={{ width: pct(t.p) }} /></span>
              <span className="mono" style={{ textAlign: 'right' }}>{pct(t.p)}</span>
            </div>
          ))}
        </div>
      </div>
      <p className="small muted" style={{ margin: 0 }}>Screening aid only, not a diagnosis. If you are worried about a spot, see a doctor whatever this says.</p>
    </div>
  )
}
