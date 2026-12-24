/** Fixed, untrained 2-3-1 network for the landing preview. */
export const hidden = [
  { w: [1.6, -1.1], b: 0.2 },
  { w: [-0.9, 1.4], b: -0.3 },
  { w: [0.7, 0.8], b: -0.6 },
]
export const output = { w: [1.3, 1.1, -1.5], b: 0.1 }

export function forward(x: number[]) {
  const sum = (w: number[], a: number[], b: number) => w.reduce((s, v, i) => s + v * a[i], b)
  const h = hidden.map((n) => Math.tanh(sum(n.w, x, n.b)))
  const y = 1 / (1 + Math.exp(-sum(output.w, h, output.b)))
  return { h, y }
}
