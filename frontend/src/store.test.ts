import { expect, test } from 'vitest'
import { toCsv, type Experiment } from './store'

test('CSV escapes quotes and formulas', () => {
  const e = { name: '=a"b', history: [{ epoch: 1, loss: 0.5, acc: 1, valLoss: 0.6, valAcc: 1 }] } as Experiment
  expect(toCsv([e]).split('\n')[1]).toBe(`"'=a""b","1","0.5","1","0.6","1"`)
})
