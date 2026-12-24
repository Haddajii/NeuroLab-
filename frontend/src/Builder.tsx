import { useState } from 'react'
import { load, save } from './store'

const box = 'rounded-md border border-line bg-panel px-3 py-1 disabled:opacity-40'
const presets = { 'Simple perceptron': [], 'XOR network': [4], 'Binary classifier': [6, 6], 'Deep network': [8, 8, 8, 8] } as Record<string, number[]>

export default function Builder() {
  const [layers, setLayers] = useState<number[]>(() => load('neurolab.draft', { layers: '4,4' }).layers.split(',').filter(Boolean).map(Number))
  const sizes = [2, ...layers, 1]
  const params = sizes.slice(1).reduce((n, o, i) => n + (sizes[i] + 1) * o, 0)
  const resize = (i: number, d: number) => setLayers(layers.map((n, j) => (j === i ? Math.min(8, Math.max(1, n + d)) : n)))
  const use = () => { save('neurolab.draft', { ...load('neurolab.draft', {}), layers: layers.join(',') }); location.hash = 'playground' }
  return (
    <div className="mt-4 space-y-4 text-sm">
      <div className="flex flex-wrap gap-2">{Object.entries(presets).map(([k, v]) => <button key={k} className={box} onClick={() => setLayers(v)}>{k}</button>)}</div>
      <div className="flex gap-4 overflow-x-auto py-2">
        {sizes.map((n, i) => {
          const hidden = i > 0 && i < sizes.length - 1
          return (
            <section key={i} className="flex min-w-32 flex-col items-center gap-2">
              <h2 className="font-bold">{i === 0 ? 'Input' : hidden ? `Hidden ${i}` : 'Output'}</h2>
              {Array.from({ length: n }, (_, k) => <span key={k} className="size-5 rounded-full border border-slate-200" />)}
              {hidden && <div className="flex gap-1">
                <button className={box} aria-label={`Remove neuron from layer ${i}`} disabled={n === 1} onClick={() => resize(i - 1, -1)}>−</button>
                <button className={box} aria-label={`Add neuron to layer ${i}`} disabled={n === 8} onClick={() => resize(i - 1, 1)}>+</button>
              </div>}
              {hidden && <button className="text-mute underline" onClick={() => setLayers(layers.filter((_, j) => j !== i - 1))}>Remove layer</button>}
            </section>
          )
        })}
      </div>
      <p>{params} parameters. Input is fixed at 2 and output at 1 for the 2D datasets.</p>
      <div className="flex gap-2">
        <button className={box} disabled={layers.length === 4} onClick={() => setLayers([...layers, 4])}>Add layer</button>
        <button className={box} onClick={() => setLayers([4, 4])}>Reset</button>
        <button className="rounded-md bg-pos px-4 py-1 font-medium text-ink" onClick={use}>Use in Playground</button>
      </div>
    </div>
  )
}
