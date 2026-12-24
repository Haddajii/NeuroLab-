import { useState } from 'react'
import { load } from './store'

export default function Compare() {
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  async function run() {
    setBusy(true); setText('')
    const d = load('neurolab.draft', { layers: '4,4' })
    try {
      const r = await fetch('/api/compare', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...d, layers: d.layers.split(',').filter(Boolean).map(Number) }) })
      const j = await r.json()
      if (!r.ok) throw new Error(typeof j.detail === 'string' ? j.detail : 'Check your Playground settings.')
      const [a, b] = j.history.at(-1)
      setText(`After ${j.history.length} epochs, loss on all points is ${a.toFixed(6)} with NumPy and ${b.toFixed(6)} with PyTorch. Largest weight difference: ${j.maxWeightDifference.toExponential(1)}.`)
    } catch (e) {
      setText(e instanceof Error ? e.message : 'Comparison failed.')
    }
    setBusy(false)
  }
  return (
    <section className="mt-8 border-t border-line pt-4 text-sm">
      <h2 className="text-lg font-bold">NumPy and PyTorch</h2>
      <p className="my-2 text-mute">Trains both from the same weights and batches, using your latest Playground settings (at most 200 epochs, all 200 points).</p>
      <button className="rounded-md bg-pos px-4 py-1.5 font-medium text-ink disabled:opacity-50" disabled={busy} onClick={run}>{busy ? 'Comparing…' : 'Run comparison'}</button>
      <p role="status" className="mt-2">{text}</p>
    </section>
  )
}
