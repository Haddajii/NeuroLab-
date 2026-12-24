export type Draft = { data: string; layers: string; activation: string; optimizer: string; lr: number; epochs: number; batch: number; noise: number }
export type Point = { epoch: number; loss: number; acc: number; valLoss: number; valAcc: number }
export type Experiment = { id: number; name: string; config: Draft; history: Point[]; weights: number[][][]; biases: number[][] }

export function load<T>(key: string, fallback: T): T {
  try {
    return JSON.parse(localStorage.getItem(key) ?? 'null') ?? fallback
  } catch {
    return fallback
  }
}

export function save(key: string, value: unknown): boolean {
  try {
    localStorage.setItem(key, JSON.stringify(value))
    return true
  } catch {
    return false
  }
}

/** Quotes every cell and defuses spreadsheet formulas in text. */
const cell = (v: string | number) => `"${String(typeof v === 'string' ? v.replace(/^[=+\-@]/, "'$&") : v).replaceAll('"', '""')}"`

export const toCsv = (list: Experiment[]) =>
  [['experiment', 'epoch', 'loss', 'acc', 'valLoss', 'valAcc'],
    ...list.flatMap((e) => e.history.map((p) => [e.name, p.epoch, p.loss, p.acc, p.valLoss, p.valAcc]))]
    .map((row) => row.map(cell).join(',')).join('\n')
