/** Decision boundary and data points, for an SVG with viewBox 0 0 30 30. */
export default function Cells({ grid, points }: { grid: number[]; points: number[][] }) {
  return (<>
    {grid.map((p, i) => <rect key={i} x={i % 30} y={Math.floor(i / 30)} width={1.05} height={1.05}
      fill={`color-mix(in srgb, var(--color-pos) ${p * 100}%, var(--color-neg))`} opacity={0.25 + Math.abs(p - 0.5)} />)}
    {points.map(([a, b, y, val], i) => <circle key={i} cx={((a + 1.2) / 2.4) * 30} cy={((1.2 - b) / 2.4) * 30} r={0.35}
      fill={y ? 'var(--color-pos)' : 'var(--color-neg)'} stroke={val ? '#fbbf24' : '#fff'} strokeWidth={0.12} />)}
  </>)
}
