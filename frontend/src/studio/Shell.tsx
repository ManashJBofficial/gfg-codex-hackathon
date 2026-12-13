import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { PRODUCT_NAME } from '../branding'
import type { Project } from '../api'
import { Empty, Icon, Dialog, Problem } from './ui'
import type { IconName } from './ui'
import { chatPath, useResource } from './data'
import type { Conversation } from './data'
import { page } from './route'
import type { Route, Screen } from './route'

const primary: [Screen, IconName, string][] = [
  ['library', 'film', 'Library'], ['discover', 'spark', 'Discover'], ['projects', 'layers', 'Projects'],
]
const secondary: [Screen, IconName, string][] = [
  ['processing', 'activity', 'Processing'], ['settings', 'settings', 'Settings'],
]

export function ProjectSelect({ projects, project, onChange }: {
  projects: Project[]; project: string; onChange: (value: string) => void
}) {
  return <label className="project-select">
    <Icon name="layers" /><select aria-label="Current project" value={project}
      onChange={event => onChange(event.target.value)}>
      {!projects.length && <option value="">Choose a project</option>}
      {projects.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
    </select><Icon name="chevron" size={14} />
  </label>
}

export function Shell({ route, project, projects, chats, changeProject, children }: {
  route: Route; project: string; projects: Project[]; chats: Conversation[];
  changeProject: (id: string) => void; children: ReactNode
}) {
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem('studio-sidebar') === 'collapsed' ||
    (localStorage.getItem('studio-sidebar') === null && window.matchMedia('(max-width: 760px)').matches))
  const [search, setSearch] = useState(false)
  const current = projects.find(item => item.id === project)
  useEffect(() => {
    const shortcut = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        setSearch(true)
      }
    }
    window.addEventListener('keydown', shortcut)
    return () => window.removeEventListener('keydown', shortcut)
  }, [])

  function toggle() {
    localStorage.setItem('studio-sidebar', collapsed ? 'expanded' : 'collapsed')
    setCollapsed(!collapsed)
  }

  function nav([target, icon, label]: [Screen, IconName, string]) {
    const active = target === route.screen || target === 'library' && route.screen === 'recording'
    return <a key={target} href={page(target, project)} className="nav-link" title={label} aria-label={label}
      aria-current={active ? 'page' : undefined}><Icon name={icon} /><span>{label}</span></a>
  }

  return <div className={collapsed ? 'studio studio-collapsed' : 'studio'}>
    <a className="skip-content" href="#main-content" onClick={event => {
      event.preventDefault(); document.getElementById('main-content')?.focus()
    }}>Skip to workspace</a>
    <aside className="studio-sidebar" aria-label="Application sidebar">
      <div className="studio-brand">
        <a href={page('chat', project)} aria-label={PRODUCT_NAME} title={PRODUCT_NAME}>
          <span className="studio-mark"><Icon name="play" size={20} /></span><strong>{PRODUCT_NAME}</strong>
        </a>
        <button type="button" className="icon-button sidebar-toggle" onClick={toggle} aria-expanded={!collapsed}
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}>
          <Icon name="panel" />
        </button>
      </div>
      <a className="nav-link new-chat" href={page('chat', project)} aria-label="New chat" title="New chat">
        <Icon name="plus" /><span>New chat</span>
      </a>
      <button type="button" className="nav-link" onClick={() => setSearch(true)}
        title="Search chats" aria-label="Search chats"><Icon name="search" /><span>Search chats</span><kbd>Ctrl K</kbd></button>
      <nav aria-label="Workspace" className="nav-group">{primary.map(nav)}</nav>
      <nav aria-label="Recent chats" className="nav-group recent-chats">
        <span className="sidebar-heading">Recent chats</span>
        {chats.slice(0, 7).map(chat => <a key={chat.id} href={page('chat', project, chat.id)}
          className="nav-link chat-link" title={chat.name} aria-label={chat.name}
          aria-current={route.item === chat.id && route.screen === 'chat' ? 'page' : undefined}>
          <Icon name="chat" size={15} /><span>{chat.name}</span></a>)}
        {!chats.length && <p className="sidebar-empty">No chats in this project yet.</p>}
      </nav>
      <nav aria-label="Application" className="nav-group">{secondary.map(nav)}</nav>
      <div className="sidebar-project">
        <ProjectSelect projects={projects} project={project} onChange={changeProject} />
        {current && <span>{current.video_count} {current.video_count === 1 ? 'recording' : 'recordings'}</span>}
      </div>
    </aside>
    <main id="main-content" className="studio-main" tabIndex={-1}>{children}</main>
    {search && <SearchChats projects={projects} project={project} onClose={() => setSearch(false)} />}
  </div>
}

function SearchChats({ projects, project, onClose }: { projects: Project[]; project: string; onClose: () => void }) {
  const [selected, setSelected] = useState(project)
  const [text, setText] = useState('')
  const chats = useResource<Conversation[]>(selected ? chatPath(selected) : null)
  const matches = chats.data?.filter(chat => chat.name.toLowerCase().includes(text.trim().toLowerCase()))
  return <Dialog title="Search chats" onClose={onClose}>
    <div className="search-controls">
      <input autoFocus type="search" value={text} onChange={event => setText(event.target.value)}
        placeholder="Search conversation titles" aria-label="Search conversation titles" />
      <ProjectSelect projects={projects} project={selected} onChange={setSelected} />
    </div>
    <Problem message={chats.error} />
    <div className="chat-search-results">
      {chats.loading && <p className="studio-muted" role="status">Loading conversations…</p>}
      {matches?.map(chat => <a className="nav-link" key={chat.id} href={page('chat', selected, chat.id)} onClick={onClose}>
        <Icon name="chat" /><span>{chat.name}</span><Icon name="arrow" size={15} /></a>)}
      {matches?.length === 0 && <Empty icon="chat" title={text ? 'No matching chats' : 'No chats in this project'} />}
    </div>
  </Dialog>
}
