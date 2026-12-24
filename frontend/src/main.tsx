import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import Preview from './Preview'
import Shell, { pages } from './Shell'
import { load } from './store'

document.documentElement.dataset.theme = load('neurolab.theme', 'dark')

function App() {
  const [hash, setHash] = useState(location.hash)
  useEffect(() => {
    const onChange = () => setHash(location.hash)
    addEventListener('hashchange', onChange)
    return () => removeEventListener('hashchange', onChange)
  }, [])
  const page = pages.find((p) => `#${p.id}` === hash)
  if (page) return <Shell page={page} />
  return (
    <main className="mx-auto grid min-h-screen max-w-6xl items-center gap-12 px-6 py-12 lg:grid-cols-2">
      <div>
        <p className="font-bold">NeuroLab</p>
        <h1 className="mt-6 text-5xl font-bold tracking-tight">See every number inside a neural network.</h1>
        <p className="mt-5 max-w-prose text-lg text-mute">Move the inputs and watch the signal travel. Then train your own network and watch its decision boundary form.</p>
        <a href="#playground" className="mt-8 inline-block rounded-md bg-pos px-5 py-3 font-medium text-ink">Enter the laboratory</a>
      </div>
      <Preview />
    </main>
  )
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
