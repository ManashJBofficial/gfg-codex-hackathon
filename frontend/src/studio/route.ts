import { useCallback, useEffect, useState } from 'react'

export const screens = ['chat', 'library', 'discover', 'projects', 'processing', 'settings', 'recording'] as const
export type Screen = typeof screens[number]
export type Route = { screen: Screen; project: string; item?: string }

export function page(screen: Screen, project = '', item?: string) {
  return '#/' + [screen, project || '_', ...(item ? [item] : [])].map(encodeURIComponent).join('/')
}

function read(): Route {
  try {
    const [screen, project, item] = location.hash.slice(2).split('/').map(decodeURIComponent)
    if (screens.some(value => value === screen)) return { screen: screen as Screen, project: project === '_' ? '' : project || '', item }
  } catch { /* Malformed or missing links open a new chat. */ }
  return { screen: 'chat', project: '' }
}

export function useRoute() {
  const [route, setRoute] = useState(read)
  useEffect(() => {
    const update = () => setRoute(read())
    window.addEventListener('hashchange', update)
    return () => window.removeEventListener('hashchange', update)
  }, [])
  const navigate = useCallback((next: Route, replace = false) => {
    const hash = page(next.screen, next.project, next.item)
    if (replace) history.replaceState(null, '', hash)
    else location.hash = hash
    setRoute(next)
  }, [])
  return { route, navigate }
}
