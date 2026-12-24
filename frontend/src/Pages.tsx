import { useState } from 'react'
import { load, save, type Experiment } from './store'

const box = 'rounded-md border border-line bg-panel px-3 py-1'

export function Dashboard() {
  const list = load<Experiment[]>('neurolab.experiments', [])
  const best = Math.max(0, ...list.map((e) => e.history.at(-1)?.valAcc ?? 0))
  return (
    <div className="mt-4 space-y-4">
      <p>{list.length ? `${list.length} saved experiments. Best final validation accuracy: ${(best * 100).toFixed(0)}%.` : 'No saved experiments yet. Train a network and save it to see it here.'}</p>
      <ul className="max-w-prose divide-y divide-line">{list.slice(-5).reverse().map((e) => (
        <li key={e.id} className="flex justify-between gap-4 py-2"><span>{e.name}</span><span className="text-mute">{e.config.data}, {((e.history.at(-1)?.valAcc ?? 0) * 100).toFixed(0)}%</span></li>
      ))}</ul>
      <div className="flex gap-3"><a className={box} href="#playground">Train a network</a><a className={box} href="#experiments">All experiments</a></div>
    </div>
  )
}

const docs = [
  ['Forward propagation', 'Each layer computes z = aW + b, then a = f(z). Rows of a are samples. Hidden layers use tanh, ReLU or sigmoid. The output is a sigmoid probability.'],
  ['Loss', 'The Playground uses binary cross entropy: −[y ln p + (1 − y) ln(1 − p)], averaged over samples. The engine also has mean squared error and categorical cross entropy.'],
  ['Backpropagation', 'Starting from dL/da, each layer computes delta = dL/da · f′(z). Then dL/dW = a_prevᵀ delta, dL/db is the sum of delta over samples, and delta Wᵀ is passed to the layer before.'],
  ['SGD and momentum', 'SGD: p = p − lr·g. Momentum: m = 0.9m + g, then p = p − lr·m.'],
  ['RMSprop and Adam', 'RMSprop divides g by the root of a running average of g². Adam keeps running averages of g (0.9) and g² (0.999), corrects their startup bias, then updates.'],
  ['Using the lab', 'Design layers in the Architecture Builder, train in the Playground, click neurons to inspect them, save runs, and compare two setups in Network Battle.'],
]

export function Docs() {
  return <div className="mt-4 max-w-prose space-y-5">{docs.map(([h, t]) => <section key={h}><h2 className="font-bold">{h}</h2><p className="mt-1 text-mute">{t}</p></section>)}</div>
}

export function Settings() {
  const [theme, setTheme] = useState(() => load('neurolab.theme', 'dark'))
  const [confirm, setConfirm] = useState(false)
  const [note, setNote] = useState('')
  const pickTheme = (t: string) => { setTheme(t); save('neurolab.theme', t); document.documentElement.dataset.theme = t }
  const clear = (key: string, message: string) => { try { localStorage.removeItem(key); setNote(message) } catch { setNote('Browser storage is blocked.') } setConfirm(false) }
  return (
    <div className="mt-4 space-y-4">
      <label className="flex items-center gap-3">Theme
        <select className={box} value={theme} onChange={(e) => pickTheme(e.target.value)}><option value="dark">Dark</option><option value="light">Light</option></select>
      </label>
      <button className={box} onClick={() => clear('neurolab.draft', 'Playground settings reset.')}>Reset Playground settings</button>
      <div className="flex gap-3">
        <button className={box} onClick={() => (confirm ? clear('neurolab.experiments', 'Saved experiments deleted.') : setConfirm(true))}>{confirm ? 'Confirm: delete all experiments' : 'Delete all experiments'}</button>
        {confirm && <button className={box} onClick={() => setConfirm(false)}>Cancel</button>}
      </div>
      <p role="status">{note}</p>
    </div>
  )
}
