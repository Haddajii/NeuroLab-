import { useState } from 'react'
import { forward, hidden, output } from './forward'

export default function Preview() {
  const [x, setX] = useState([0.5, -0.4])
  const { h, y } = forward(x)
  const layers = [x, h, [y]]
  const weights = [hidden.map((n) => n.w), [output.w]]
  const pos = (l: number, i: number) => [50 + l * 150, (240 * (i + 1)) / (layers[l].length + 1)]
  return (
    <figure className="rounded-2xl border border-line bg-panel p-5">
      <svg viewBox="0 0 400 240" role="img" aria-label={`Network output ${y.toFixed(3)}`}>
        {weights.flatMap((layer, l) =>
          layer.flatMap((ws, to) =>
            ws.map((w, from) => {
              const [x1, y1] = pos(l, from)
              const [x2, y2] = pos(l + 1, to)
              return <line key={`${l}${from}${to}`} {...{ x1, y1, x2, y2 }} strokeWidth={Math.abs(w) * 2}
                stroke={w > 0 ? 'var(--color-pos)' : 'var(--color-neg)'} opacity={0.6} />
            }),
          ),
        )}
        {layers.flatMap((layer, l) =>
          layer.map((a, i) => {
            const [cx, cy] = pos(l, i)
            return (
              <g key={`${l}-${i}`}>
                <circle {...{ cx, cy }} r={20} fill="var(--color-ink)" />
                <circle {...{ cx, cy }} r={20} fill="#dbe6ff" fillOpacity={Math.min(Math.abs(a), 1)} stroke="#dbe6ff" />
                <text x={cx} y={cy + 34} textAnchor="middle" fill="var(--color-fg)" fontSize={11}>{a.toFixed(2)}</text>
              </g>
            )
          }),
        )}
      </svg>
      {x.map((v, i) => (
        <label key={i} className="mt-2 flex items-center gap-3 text-sm">
          Input {i + 1}
          <input type="range" min={-1} max={1} step={0.01} value={v} className="flex-1"
            onChange={(e) => setX(x.map((old, j) => (j === i ? +e.target.value : old)))} />
        </label>
      ))}
      <figcaption className="mt-3 text-sm text-mute">
        A real forward pass through fixed, untrained weights. Blue is positive, violet negative; thicker means larger.
        Brighter neurons have larger activation magnitude.
      </figcaption>
    </figure>
  )
}
