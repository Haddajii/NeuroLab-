import { useEffect, useState } from 'react'
import Cells from './Cells'
import scenarios from './scenarios.json'

type Config = typeof scenarios.base
type Msg = { epoch: number; done: boolean; seconds: number; loss: number; acc: number; valLoss: number; valAcc: number
  grid: number[]; points: number[][]; dW: number[][][]; error?: string }
const box = 'rounded-md border border-line bg-panel px-2 py-1'
const button = 'rounded-md bg-pos px-4 py-1.5 font-medium text-ink'

function Run({ title, config }: { title: string; config: Config }) {
  const [hist, setHist] = useState<Msg[]>([])
  const [error, setError] = useState('')
  useEffect(() => {
    const s = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/api/train`)
    s.onopen = () => s.send(JSON.stringify(config))
    s.onmessage = (e) => { const m: Msg = JSON.parse(e.data); if (m.error) setError(m.error); else setHist((h) => [...h, m]) }
    s.onerror = () => setError('Cannot reach the backend.')
    return () => { s.onopen = s.onmessage = s.onerror = null; s.close() }
  }, [config])
  const m = hist.at(-1)
  const sizes = [2, ...config.layers, 1]
  const params = sizes.slice(1).reduce((n, o, i) => n + (sizes[i] + 1) * o, 0)
  const line = (k: 'loss' | 'valLoss') => hist.map((h) => `${(h.epoch / config.epochs) * 300},${100 - Math.min(h[k], 1) * 100}`).join(' ')
  return (
    <article className={`${box} space-y-2 p-4`}>
      <h3 className="font-bold">{title}</h3>
      {error && <p role="alert" className="text-neg">{error}</p>}
      {!m ? <p className="text-mute">Waiting for the first update.</p> : (<>
        <p>Epoch {m.epoch} of {config.epochs}. Loss {m.loss.toFixed(3)} train, {m.valLoss.toFixed(3)} validation. Accuracy {(m.acc * 100).toFixed(0)}% train, {(m.valAcc * 100).toFixed(0)}% validation.</p>
        <p>{params} parameters. {m.seconds.toFixed(2)} s computing. First update at 90% validation accuracy: {hist.find((h) => h.valAcc >= 0.9)?.epoch ?? 'not reached'}.</p>
        <p>Gradient norm, first to last layer: {m.dW.map((d) => Math.hypot(...d.flat()).toExponential(1)).join(', ')}</p>
        <svg viewBox="0 0 30 30" className="w-full max-w-xs" role="img" aria-label="Decision boundary"><Cells grid={m.grid} points={m.points} /></svg>
        <svg viewBox="0 0 300 100" className="w-full" role="img" aria-label="Loss by epoch">
          <polyline points={line('loss')} fill="none" stroke="var(--color-pos)" strokeWidth={2} />
          <polyline points={line('valLoss')} fill="none" stroke="#fbbf24" strokeWidth={2} />
        </svg>
        <p className="text-mute">Loss from 0 to 1 (higher values are clipped). Blue training, amber validation.</p>
      </>)}
    </article>
  )
}

const choices = { data: ['moons', 'xor', 'circles', 'gaussian', 'spiral'], activation: ['relu', 'tanh', 'sigmoid'], optimizer: ['sgd', 'adam', 'momentum', 'rmsprop'] }

function Field({ name, value, set }: { name: string; value: string | number; set: (v: string) => void }) {
  const opts = choices[name as keyof typeof choices]
  return (
    <label className="grid capitalize">{name === 'lr' ? 'Learning rate' : name}
      {opts ? <select className={box} value={value} onChange={(e) => set(e.target.value)}>{opts.map((o) => <option key={o}>{o}</option>)}</select>
        : <input className={`${box} w-28`} value={value} onChange={(e) => set(e.target.value)} />}
    </label>
  )
}

export function Battle() {
  const [shared, setShared] = useState({ data: 'moons', epochs: '200', seed: '0' })
  const [nets, setNets] = useState([
    { optimizer: 'sgd', activation: 'relu', lr: '0.01', layers: '4,4' },
    { optimizer: 'adam', activation: 'tanh', lr: '0.001', layers: '4,4' },
  ])
  const [runs, setRuns] = useState<{ id: number; configs: Config[] }>()
  const start = () => setRuns({ id: Date.now(), configs: nets.map((n) => ({ ...scenarios.base, data: shared.data, epochs: +shared.epochs, seed: +shared.seed,
    optimizer: n.optimizer, activation: n.activation, lr: +n.lr, layers: n.layers.split(',').filter(Boolean).map(Number) })) })
  return (
    <div className="mt-4 space-y-4 text-sm">
      <div className="flex flex-wrap items-end gap-3">
        {Object.entries(shared).map(([k, v]) => <Field key={k} name={k} value={v} set={(x) => setShared({ ...shared, [k]: x })} />)}
        <button className={button} onClick={start}>Start battle</button>
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        {nets.map((n, i) => (
          <div key={i} className="space-y-3">
            <fieldset className="flex flex-wrap gap-3"><legend className="font-bold">Network {'AB'[i]}</legend>
              {Object.entries(n).map(([k, v]) => <Field key={k} name={k} value={v} set={(x) => setNets(nets.map((o, j) => (j === i ? { ...o, [k]: x } : o)))} />)}
            </fieldset>
            {runs && <Run key={`${runs.id}-${i}`} title={`Network ${'AB'[i]} result`} config={runs.configs[i]} />}
          </div>
        ))}
      </div>
    </div>
  )
}

export function Failures() {
  const [pick, setPick] = useState(0)
  const [go, setGo] = useState(0)
  const sc = scenarios.list[pick]
  const [configs, setConfigs] = useState<[string, Config][]>([])
  const run = () => { setGo(go + 1); setConfigs(Object.entries(sc.runs).map(([k, v]) => [k, { ...scenarios.base, ...v } as Config])) }
  return (
    <div className="mt-4 space-y-4 text-sm">
      <div className="flex flex-wrap gap-2">
        {scenarios.list.map((s, i) => <button key={s.name} aria-pressed={i === pick} className={`${box} aria-pressed:border-pos`} onClick={() => { setPick(i); setConfigs([]) }}>{s.name}</button>)}
      </div>
      <dl className="max-w-prose space-y-2">
        {['What happens', 'Why', 'What to look for', 'How to fix it'].map((h, i) => <div key={h}><dt className="font-bold">{h}</dt><dd className="text-mute">{sc.notes[i]}</dd></div>)}
      </dl>
      <button className={button} onClick={run}>Run experiment</button>
      <div className="grid gap-4 lg:grid-cols-2 xl:grid-cols-3">
        {configs.map(([name, config]) => <Run key={`${go}-${name}`} title={name} config={config} />)}
      </div>
    </div>
  )
}
