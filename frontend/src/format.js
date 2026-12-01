export const TIER_TEXT = { URGENT: 'Urgent', MONITOR: 'Monitor', ROUTINE: 'Routine' }
export const SYMPTOMS = [
  { key: 'bleeding', field: 'bleeding_wont_heal', label: 'Bleeding or won’t heal' },
  { key: 'rapid_change', field: 'rapid_change', label: 'Changed quickly in the past month' },
  { key: 'pain', field: 'persistent_itching_pain', label: 'Keeps itching or hurting' },
]
export const BODY_SITES = ['Face', 'Scalp', 'Neck', 'Chest', 'Abdomen', 'Upper back', 'Lower back', 'Left shoulder',
  'Right shoulder', 'Left forearm', 'Right forearm', 'Left thigh', 'Right thigh', 'Left calf', 'Right calf', 'Other']

const timeFmt = new Intl.DateTimeFormat(undefined, { hour: '2-digit', minute: '2-digit' })
const dayFmt = new Intl.DateTimeFormat(undefined, { day: 'numeric', month: 'short' })

export function when(iso) {
  const d = new Date(iso)
  const today = new Date()
  const y = new Date(); y.setDate(today.getDate() - 1)
  const same = (a, b) => a.toDateString() === b.toDateString()
  const day = same(d, today) ? 'Today' : same(d, y) ? 'Yesterday' : dayFmt.format(d)
  return `${day}, ${timeFmt.format(d)}`
}

export const pct = (p) => `${Math.round(p * 100)}%`
export const symptomList = (s = {}) => SYMPTOMS.filter((x) => s[x.field]).map((x) => x.label)
