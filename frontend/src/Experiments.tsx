import { useState } from 'react'
import { load, save, toCsv, type Experiment } from './store'

const box = 'rounded-md border border-line bg-panel px-3 py-1'
const colors = ['#4c8dff', '#a66bff', '#fbbf24', '#34d399', '#f472b6', '#e2e8f0']

function download(name: string, text: string, type: string) {
  const url = URL.createObjectURL(new Blob([text], { type }))
  Object.assign(document.createElement('a'), { href: url, download: name }).click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export default function Experiments() {
  const [list, setList] = useState(() => load<Experiment[]>('neurolab.experiments', []))
  if (!list.length) return <p className="mt-3 text-mute">No saved experiments. Train a network in the <a className="underline" href="#playground">Playground</a>, then save it.</p>
  const maxLoss = Math.max(...list.flatMap((e) => e.history.map((p) => p.valLoss)), 0.01)
  const maxEpoch = Math.max(...list.flatMap((e) => e.history.map((p) => p.epoch)), 1)
  const remove = (id: number) => { const next = list.filter((e) => e.id !== id); if (save('neurolab.experiments', next)) setList(next) }
  return (
    <div className="mt-4 space-y-4 text-sm">
      <div className="flex gap-2">
        <button className={box} onClick={() => download('neurolab.json', JSON.stringify(list, null, 2), 'application/json')}>Export JSON</button>
        <button className={box} onClick={() => download('neurolab.csv', toCsv(list), 'text/csv')}>Export CSV</button>
      </div>
      <svg viewBox="0 0 400 120" className="w-full max-w-3xl" role="img" aria-label="Validation loss of saved experiments">
        {list.map((e, i) => <polyline key={e.id} fill="none" stroke={colors[i % colors.length]} strokeWidth={1.5}
          points={e.history.map((p) => `${(p.epoch / maxEpoch) * 400},${118 - (p.valLoss / maxLoss) * 115}`).join(' ')} />)}
      </svg>
      <p className="text-mute">Validation loss by epoch, from 0 to {maxLoss.toFixed(2)}. Colors match the names in the table.</p>
      <div className="overflow-x-auto">
        <table className="w-full whitespace-nowrap text-left">
          <thead><tr>{['Name', 'Data', 'Layers', 'Optimizer', 'Learning rate', 'Validation loss', 'Validation accuracy', 'Actions'].map((h) => <th key={h} className="p-2">{h}</th>)}</tr></thead>
          <tbody>{list.map((e, i) => {
            const last = e.history.at(-1)
            return (
              <tr key={e.id} className="border-t border-line">
                <td className="p-2 font-bold" style={{ color: colors[i % colors.length] }}>{e.name}</td>
                {[e.config.data, e.config.layers || 'none', e.config.optimizer, e.config.lr, last?.valLoss.toFixed(3), `${((last?.valAcc ?? 0) * 100).toFixed(0)}%`].map((v, k) => <td key={k} className="p-2">{v}</td>)}
                <td className="flex gap-2 p-2">
                  <button className={box} onClick={() => { save('neurolab.draft', e.config); location.hash = 'playground' }}>Open settings</button>
                  <button className={box} onClick={() => remove(e.id)}>Delete</button>
                </td>
              </tr>
            )
          })}</tbody>
        </table>
      </div>
    </div>
  )
}
