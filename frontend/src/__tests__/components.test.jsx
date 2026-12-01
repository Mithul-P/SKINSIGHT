import { describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'
import Pipeline from '../components/Pipeline'
import Result from '../components/Result'

const step = (agent, summary, extra = {}) => ({ agent, title: agent, engine: 'rules', summary, detail: '', ms: 1, ...extra })

describe('Pipeline', () => {
  it('shows all four agents waiting before a run', () => {
    const { container } = render(<Pipeline />)
    expect(container.querySelectorAll('.step')).toHaveLength(4)
  })

  it('after an auditor rejection the evaluator runs again next', () => {
    const trace = [step('vision', 'ok'), step('risk', 'Proposes ROUTINE'), step('auditor', 'Rejected, sent back', { approved: false })]
    const { container } = render(<Pipeline trace={trace} running />)
    const steps = [...container.querySelectorAll('.step')]
    expect(steps[2].className).toContain('rejected')
    expect(steps[3].className).toContain('active')
    expect(steps[3].textContent).toContain('Clinical risk evaluator')
  })

  it('stops after a rejected photo', () => {
    const { container } = render(<Pipeline trace={[step('vision', 'Photo rejected by the quality check')]} failed />)
    expect(container.querySelectorAll('.step')).toHaveLength(1)
  })
})

describe('Result', () => {
  const base = {
    quality_passed: true, final_tier: 'MONITOR', advice: 'Photograph it again.', retries: 0, first_proposal: 'ROUTINE',
    diameter_mm: 6.5, symptoms: {},
    vision: { asymmetry: 0.13, border_index: 1.13, border_irregular: true, colour_count: 2, colours: ['dark brown', 'light brown'] },
    classifier: { method: 'features', top: [{ code: 'nv', label: 'Nevus (mole)', p: 0.44 }] },
    gate: { escalated: true, proposed_tier: 'ROUTINE', final_tier: 'MONITOR', fired: [{ id: 'R2', text: 'Wider than 6 mm…', changed_tier: true }] },
  }
  it('explains a gate escalation', () => {
    render(<Result s={base} />)
    expect(screen.getByText(/safety gate raised/)).toBeTruthy()
    expect(document.querySelector('.t-tier').textContent).toBe('Monitor')
  })
  it('shows the retake reason when the photo fails', () => {
    render(<Result s={{ quality_passed: false, quality_reason: 'The photo looks blurry.' }} />)
    expect(screen.getByRole('alert').textContent).toContain('blurry')
  })
})
