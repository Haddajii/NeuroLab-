import { useEffect, useRef, useState } from 'react'
import Cells from './Cells'
import { load, save, type Experiment } from './store'

type Msg = { epoch: number; done: boolean; loss: number; acc: number; valLoss: number; valAcc: number
  W: number[][][]; b: number[][]; dW: number[][][]; grid: number[]; points: number[][]; error?: string }
const f: Record<string, (z: number) => number> = { tanh: Math.tanh, relu: (z) => Math.max(0, z), sigmoid: (z) => 1 / (1 + Math.exp(-z)) }
const box = 'rounded-md border border-line bg-panel px-2 py-1'

export default function Playground() {
  const [c, setC] = useState(() => ({ data: 'xor', layers: '4,4', activation: 'tanh', optimizer: 'adam', lr: 0.03, epochs: 300, batch: 16, noise: 0.08, ...load('neurolab.draft', {}) }))
  useEffect(() => { save('neurolab.draft', c) }, [c])
  const [name, setName] = useState('')
  const [note, setNote] = useState('')
  const used = useRef(c)
  const [hist, setHist] = useState<Msg[]>([])
  const [state, setState] = useState<'idle' | 'running' | 'paused'>('idle')
  const [error, setError] = useState('')
  const [probe, setProbe] = useState([0.5, 0.5])
  const [pick, setPick] = useState<[number, number]>([0, 0])
  const [act, setAct] = useState('tanh')
  const ws = useRef<WebSocket | null>(null)
  useEffect(() => () => ws.current?.close(), [])

  function start() {
    used.current = c; setNote(''); setHist([]); setError(''); setPick([0, 0]); setAct(c.activation); setState('running')
    const s = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/api/train`)
    s.onopen = () => s.send(JSON.stringify({ ...c, layers: c.layers.split(',').filter(Boolean).map(Number) }))
    s.onmessage = (e) => { const m: Msg = JSON.parse(e.data); if (m.error) setError(m.error); else setHist((h) => [...h, m]) }
    s.onerror = () => setError('Cannot reach the backend. Check that uvicorn is running.')
    s.onclose = () => setState('idle')
    ws.current = s
  }
  const send = (cmd: string) => { ws.current?.send(JSON.stringify({ cmd })); if (cmd !== 'stop') setState(cmd === 'pause' ? 'paused' : 'running') }

  const m = hist.at(-1)
  const values = [probe]
  m?.W.forEach((W, l) => values.push(m.b[l].map((b, j) => {
    const z = values[l].reduce((s, a, i) => s + a * W[i][j], b)
    return (l === m.W.length - 1 ? f.sigmoid : f[act])(z)
  })))
  const pos = (l: number, i: number) => [30 + (l * 340) / (values.length - 1), (240 * (i + 1)) / (values[l].length + 1)]
  const max = Math.max(...hist.flatMap((h) => [h.loss, h.valLoss]), 0.01)
  const line = (k: 'loss' | 'valLoss') => hist.map((h) => `${(h.epoch / hist.at(-1)!.epoch) * 400},${100 - (h[k] / max) * 95}`).join(' ')
  const [pl, pj] = pick
  function keep() {
    if (!m) return
    const item: Experiment = { id: Date.now(), name: name.trim() || `${used.current.data} ${new Date().toLocaleTimeString()}`, config: used.current,
      history: hist.map(({ epoch, loss, acc, valLoss, valAcc }) => ({ epoch, loss, acc, valLoss, valAcc })), weights: m.W, biases: m.b }
    setNote(save('neurolab.experiments', [...load<Experiment[]>('neurolab.experiments', []), item]) ? `Saved ${item.name}.` : 'Could not save. Browser storage is full or blocked.')
  }

  return (
    <div className="mt-4 space-y-4 text-sm">
      <div className="flex flex-wrap items-end gap-3">
        {Object.entries({ data: ['xor', 'moons', 'circles', 'gaussian', 'spiral'], activation: ['tanh', 'relu', 'sigmoid'], optimizer: ['adam', 'sgd', 'momentum', 'rmsprop'] }).map(([k, opts]) => (
          <label key={k} className="grid capitalize">{k}
            <select className={box} value={c[k as 'data']} onChange={(e) => setC({ ...c, [k]: e.target.value })}>{opts.map((o) => <option key={o}>{o}</option>)}</select>
          </label>
        ))}
        <label className="grid">Hidden layers<input className={`${box} w-28`} value={c.layers} onChange={(e) => setC({ ...c, layers: e.target.value })} /></label>
        {(['lr', 'epochs', 'batch', 'noise'] as const).map((k) => (
          <label key={k} className="grid">{{ lr: 'Learning rate', epochs: 'Epochs', batch: 'Batch size', noise: 'Noise' }[k]}
            <input type="number" step="any" className={`${box} w-24`} value={c[k]} onChange={(e) => setC({ ...c, [k]: +e.target.value })} />
          </label>
        ))}
        {state === 'idle' ? <button className="rounded-md bg-pos px-4 py-1.5 font-medium text-ink" onClick={start}>Start training</button> : (<>
          <button className={box} onClick={() => send(state === 'paused' ? 'resume' : 'pause')}>{state === 'paused' ? 'Resume' : 'Pause'}</button>
          <button className={box} onClick={() => send('stop')}>Stop</button>
        </>)}
      </div>
      {error && <p role="alert" className="text-neg">{error}</p>}
      {!m ? <p className="text-mute">Start training to see the network. Hidden layers takes counts like 4,4.</p> : (<>
        <p role="status">Epoch {m.epoch}. Training loss {m.loss.toFixed(3)}, accuracy {(m.acc * 100).toFixed(0)}%. Validation loss {m.valLoss.toFixed(3)}, accuracy {(m.valAcc * 100).toFixed(0)}%.</p>
        {state === 'idle' && <div className="flex flex-wrap items-center gap-2">
          <input className={box} aria-label="Experiment name" placeholder="Experiment name" value={name} onChange={(e) => setName(e.target.value)} />
          <button className={box} onClick={keep}>Save experiment</button><span role="status">{note}</span>
        </div>}
        <div className="grid gap-4 xl:grid-cols-2">
          <svg viewBox="0 0 400 240" className={box}>
            {m.W.flatMap((W, l) => W.flatMap((row, i) => row.map((w, j) => {
              const [x1, y1] = pos(l, i), [x2, y2] = pos(l + 1, j)
              return <line key={`${l}-${i}-${j}`} {...{ x1, y1, x2, y2 }} strokeWidth={Math.min(Math.abs(w) * 1.5, 7)} stroke={w > 0 ? 'var(--color-pos)' : 'var(--color-neg)'} opacity={0.6} />
            })))}
            {values.flatMap((layer, l) => layer.map((a, i) => {
              const [cx, cy] = pos(l, i)
              return <circle key={`${l}-${i}`} {...{ cx, cy }} r={11} stroke={l === pl + 1 && i === pj ? 'var(--color-fg)' : '#66708f'}
                fill={`color-mix(in srgb, #dbe6ff ${Math.min(Math.abs(a), 1) * 100}%, #070a14)`} className={l ? 'cursor-pointer' : ''}
                tabIndex={l ? 0 : undefined} onClick={() => l && setPick([l - 1, i])} onKeyDown={(e) => e.key === 'Enter' && l && setPick([l - 1, i])}><title>{a.toFixed(3)}</title></circle>
            }))}
          </svg>
          <figure>
            <svg viewBox="0 0 30 30" className="w-full max-w-sm cursor-crosshair" onClick={(e) => {
              const r = e.currentTarget.getBoundingClientRect()
              setProbe([((e.clientX - r.left) / r.width) * 2.4 - 1.2, 1.2 - ((e.clientY - r.top) / r.height) * 2.4])
            }}>
              <Cells grid={m.grid} points={m.points} />
              <circle cx={((probe[0] + 1.2) / 2.4) * 30} cy={((1.2 - probe[1]) / 2.4) * 30} r={0.7} fill="none" stroke="#fff" strokeWidth={0.2} />
            </svg>
            <figcaption className="text-mute">Decision boundary. Amber rings are validation points. Click to move the probe input.</figcaption>
          </figure>
          <section className={box}>
            <h2 className="font-bold">Neuron: layer {pl + 1}, number {pj + 1}</h2>
            {m.W[pl] && values[pl].map((a, i) => <p key={i}>input {a.toFixed(3)} × weight {m.W[pl][i][pj]?.toFixed(3)} (gradient {m.dW[pl][i][pj]?.toExponential(1)})</p>)}
            <p>Bias {m.b[pl]?.[pj]?.toFixed(3)}. Weighted sum z = {values[pl].reduce((s, a, i) => s + a * m.W[pl][i][pj], m.b[pl]?.[pj]).toFixed(3)}. {pl === m.W.length - 1 ? 'sigmoid' : act}(z) = {values[pl + 1]?.[pj]?.toFixed(3)}</p>
          </section>
          <figure className={box}>
            <svg viewBox="0 0 400 100" className="w-full">
              <polyline points={line('loss')} fill="none" stroke="var(--color-pos)" strokeWidth={2} />
              <polyline points={line('valLoss')} fill="none" stroke="#fbbf24" strokeWidth={2} />
            </svg>
            <figcaption>Loss by epoch (0 to {max.toFixed(2)}). Blue training, amber validation.</figcaption>
            <p className="mt-2">Gradient norm by layer: {m.dW.map((d) => Math.hypot(...d.flat()).toExponential(1)).join(', ')}</p>
          </figure>
        </div>
      </>)}
    </div>
  )
}
