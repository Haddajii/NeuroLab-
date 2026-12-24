import { Blocks, BookOpen, FlaskConical, LayoutDashboard, LineChart, Network, Settings as Gear, Swords } from 'lucide-react'
import { useEffect, useState } from 'react'
import Compare from './Compare'
import { Dashboard, Docs, Settings } from './Pages'
import Builder from './Builder'
import Experiments from './Experiments'
import Playground from './Playground'
import { Battle, Failures } from './Lab'

export const pages = [
  { id: 'dashboard', name: 'Dashboard', icon: LayoutDashboard },
  { id: 'playground', name: 'Playground', icon: Network },
  { id: 'builder', name: 'Architecture Builder', icon: Blocks },
  { id: 'experiments', name: 'Training Experiments', icon: LineChart },
  { id: 'battle', name: 'Network Battle', icon: Swords },
  { id: 'failures', name: 'Failure Laboratory', icon: FlaskConical },
  { id: 'docs', name: 'Documentation', icon: BookOpen },
  { id: 'settings', name: 'Settings', icon: Gear },
]

const views: Record<string, () => React.ReactNode> = {
  dashboard: Dashboard, playground: Playground, builder: Builder, experiments: Experiments,
  battle: () => <><Battle /><Compare /></>, failures: Failures, docs: Docs, settings: Settings,
}

export default function Shell({ page }: { page: (typeof pages)[number] }) {
  const View = views[page.id]
  const [api, setApi] = useState('Checking API')
  useEffect(() => {
    fetch('/api/health')
      .then((r) => setApi(r.ok ? 'API connected' : 'API error'))
      .catch(() => setApi('API offline'))
  }, [])
  return (
    <div className="min-h-screen md:grid md:grid-cols-[15rem_1fr]">
      <nav aria-label="Main" className="flex gap-1 overflow-x-auto border-line bg-panel p-3 md:flex-col md:border-r">
        <a href="#" className="px-3 py-2 text-lg font-bold">NeuroLab</a>
        {pages.map((p) => (
          <a key={p.id} href={`#${p.id}`} aria-current={p === page ? 'page' : undefined}
            className="flex shrink-0 items-center gap-3 rounded-md px-3 py-2 text-sm text-mute hover:text-fg aria-[current]:bg-line aria-[current]:text-fg">
            <p.icon size={16} aria-hidden /> {p.name}
          </a>
        ))}
      </nav>
      <div>
        <header className="flex flex-wrap justify-between gap-2 border-b border-line px-6 py-3 text-sm text-mute">
          <span>Local workspace, no experiment open</span>
          <span role="status">{api}</span>
        </header>
        <main className="p-6">
          <h1 className="text-2xl font-bold">{page.name}</h1>
          <View />
        </main>
      </div>
    </div>
  )
}
