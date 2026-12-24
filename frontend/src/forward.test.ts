import { expect, test } from 'vitest'
import { forward } from './forward'

test('forward pass at the origin matches hand calculation', () => {
  const h = [Math.tanh(0.2), Math.tanh(-0.3), Math.tanh(-0.6)]
  const z = 1.3 * h[0] + 1.1 * h[1] - 1.5 * h[2] + 0.1
  expect(forward([0, 0]).y).toBeCloseTo(1 / (1 + Math.exp(-z)), 10)
})
