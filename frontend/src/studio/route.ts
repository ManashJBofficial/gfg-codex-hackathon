import { useCallback, useEffect, useState } from 'react'

export const screens = ['chat', 'library', 'discover', 'projects', 'project', 'processing', 'settings', 'recording'] as const
export type Screen = typeof screens[number]
export type Route = { screen: Screen; project: string; item?: string; notFound?: boolean }

export function page(screen: Screen, project = '', item?: string) {
  if (screen === 'projects') return '/projects'
  if (screen === 'chat' && item && (!project || project === 'library')) return '/c/' + encodeURIComponent(item)
  if (!project) return '/'
  const section = screen === 'chat' ? (item ? 'c' : 'new') : screen === 'project' ? 'overview' : screen
  return '/projects/' + [project, section, ...(item ? [item] : [])].map(encodeURIComponent).join('/')
}

function parse(url: URL): Route | undefined {
  try {
    if (url.hash.startsWith('#/')) {
      const [screen, project, item, extra] = url.hash.slice(2).split('/').map(decodeURIComponent)
      if (!extra && screens.some(value => value === screen)) {
        const projectId = project === '_' ? '' : project || ''
        return { screen: screen === 'projects' && projectId ? 'project' : screen as Screen, project: projectId, item }
      }
    }
    const parts = url.pathname.split('/').slice(1).map(decodeURIComponent)
    if (parts.length === 1 && !parts[0]) return { screen: 'chat', project: '' }
    if (parts.length === 1 && parts[0] === 'projects') return { screen: 'projects', project: '' }
    if (parts.length === 2 && parts[0] === 'c' && parts[1]) {
      return { screen: 'chat', project: 'library', item: parts[1] }
    }
    if (parts[0] !== 'projects' || !parts[1]) return
    const [, project, section, item] = parts
    if (parts.length === 3 && ['new', 'library', 'discover', 'overview', 'processing', 'settings'].includes(section)) {
      return { screen: section === 'new' ? 'chat' : section === 'overview' ? 'project' : section as Screen, project }
    }
    if (parts.length === 4 && item && ['c', 'recording', 'processing'].includes(section)) {
      return { screen: section === 'c' ? 'chat' : section as Screen, project, item }
    }
  } catch { /* Malformed escapes are handled as an unknown route. */ }
}

function read(): Route {
  return parse(new URL(location.href)) ?? { screen: 'chat', project: '', notFound: true }
}

function changePath(path: string, replace = false) {
  if (location.pathname + location.search + location.hash === path) return
  if (replace) history.replaceState(null, '', path)
  else history.pushState(null, '', path)
  window.dispatchEvent(new Event('studio:navigate'))
}

export function openPage(screen: Screen, project = '', item?: string) {
  changePath(page(screen, project, item))
}

export function useRoute() {
  const [route, setRoute] = useState(read)
  useEffect(() => {
    const update = () => {
      const next = read()
      if (!next.notFound && location.hash.startsWith('#/')) {
        history.replaceState(null, '', page(next.screen, next.project, next.item))
      }
      setRoute(next)
    }
    const follow = (event: MouseEvent) => {
      if (event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
      const link = event.target instanceof Element ? event.target.closest('a') : null
      if (!link || link.hasAttribute('download') || (link.target && link.target !== '_self')) return
      const url = new URL(link.href)
      if (url.origin !== location.origin || url.hash || !parse(url)) return
      event.preventDefault()
      changePath(url.pathname + url.search)
    }
    document.addEventListener('click', follow)
    window.addEventListener('popstate', update)
    window.addEventListener('studio:navigate', update)
    window.addEventListener('hashchange', update)
    update()
    return () => {
      document.removeEventListener('click', follow)
      window.removeEventListener('popstate', update)
      window.removeEventListener('studio:navigate', update)
      window.removeEventListener('hashchange', update)
    }
  }, [])
  const navigate = useCallback((next: Route, replace = false) => {
    changePath(page(next.screen, next.project, next.item), replace)
  }, [])
  return { route, navigate }
}
