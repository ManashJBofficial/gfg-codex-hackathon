import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { PRODUCT_NAME } from '../branding'
import type { Project } from '../api'
import { Empty, Icon, Dialog, Problem, SearchField, Select, SkeletonRows, Tooltip } from './ui'
import type { IconName } from './ui'
import { chatPath, useResource } from './data'
import type { Conversation, Recording } from './data'
import { page } from './route'
import type { Route, Screen } from './route'
import { chatReadiness, processingCaption, useProcessing } from './processingState'
import { projectCoverage, projectLabel } from './ProjectEditor'
import { ConversationActions } from './ConversationActions'

const primary: [Screen, IconName, string][] = [
  ['library', 'film', 'Library'], ['discover', 'spark', 'Discover'], ['projects', 'layers', 'Projects'],
]
const secondary: [Screen, IconName, string][] = [
  ['processing', 'queue', 'Processing'], ['settings', 'settings', 'Settings'],
]

export function ProjectSelect({ projects, project, onChange, onCreate, tooltip }: {
  projects: Project[]; project: string; onChange: (value: string) => void; onCreate?: () => void; tooltip?: string
}) {
  const createOption = '__create_project__'
  const options = projects.map(item => ({ id: item.id, name: projectLabel(item), detail: projectCoverage(item) }))
  return <Select className="project-select" label="Current project" value={project} icon="layers" tooltip={tooltip}
    options={onCreate ? [...options, { id: createOption, name: 'Create project' }] : options}
    onChange={id => id === createOption ? onCreate?.() : onChange(id)} />
}

export function Shell({ route, project, projects, chats, chatsLoading, videos, changeProject, createProject, chatsChanged, children }: {
  route: Route; project: string; projects: Project[]; chats: Conversation[];
  chatsLoading: boolean; videos: Recording[]; changeProject: (id: string) => void; createProject: () => void;
  chatsChanged: () => void; children: ReactNode
}) {
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem('studio-sidebar') === 'collapsed' ||
    (localStorage.getItem('studio-sidebar') === null && window.matchMedia('(max-width: 760px)').matches))
  const [search, setSearch] = useState(false)
  const current = projects.find(item => item.id === project)
  const { jobs, activeIds, errors } = useProcessing()
  const ready = videos.filter(video => chatReadiness(video, jobs[video.id])?.ready).length
  const working = videos.filter(video => activeIds.has(video.id))
  const summary = videos.some(video => errors[video.id]) ? 'Last status: ' + ready + ' of ' + videos.length + ' ready'
    : working.length ? processingCaption(working[0], jobs[working[0].id])
      : ready === videos.length ? 'All recordings ready' : ready + ' of ' + videos.length + ' ready'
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

  function dismissMobileSidebar() {
    if (window.matchMedia('(max-width: 760px)').matches) setCollapsed(true)
  }

  function nav([target, icon, label]: [Screen, IconName, string]) {
    const active = target === route.screen || target === 'library' && route.screen === 'recording'
    const running = target === 'processing' ? working.length : 0
    const description = running ? label + ', ' + running + (running === 1 ? ' active recording' : ' active recordings') : label
    const link = <a key={target} href={page(target, project)} className={'nav-link' + (running ? ' processing-active' : '')}
      aria-label={description} onClick={dismissMobileSidebar} aria-current={active ? 'page' : undefined}>
      <Icon name={running ? 'activity' : icon} /><span>{label}</span>
      {running > 0 && <span className="nav-count" aria-hidden="true">{running}</span>}
    </a>
    return collapsed ? <Tooltip key={target} label={description} side="right">{link}</Tooltip> : link
  }

  const newChat = <a className="nav-link new-chat" href={page('chat', project)} aria-label="New chat" onClick={dismissMobileSidebar}
    aria-current={route.screen === 'chat' && !route.item ? 'page' : undefined}>
    <Icon name="plus" /><span>New chat</span>
  </a>
  const searchChats = <button type="button" className="nav-link" onClick={() => setSearch(true)} aria-label="Search chats">
    <Icon name="search" /><span>Search chats</span><kbd>Ctrl K</kbd>
  </button>
  return <div className={collapsed ? 'studio studio-collapsed' : 'studio'}>
    {!collapsed && <button type="button" className="sidebar-shade" tabIndex={-1} aria-label="Close sidebar" onClick={dismissMobileSidebar} />}
    <a className="skip-content" href="#main-content" onClick={event => {
      event.preventDefault(); document.getElementById('main-content')?.focus()
    }}>Skip to workspace</a>
    <aside className="studio-sidebar" aria-label="Application sidebar">
      <div className="studio-brand">
        <a href={page('chat', project)} aria-label={PRODUCT_NAME} title={PRODUCT_NAME}>
          <span className="studio-mark"><Icon name="play" size={20} /></span><strong>{PRODUCT_NAME}</strong>
        </a>
        <Tooltip label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} side={collapsed ? 'right' : 'bottom'}>
          <button type="button" className="icon-button sidebar-toggle" onClick={toggle} aria-expanded={!collapsed}
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}>
          <Icon name="panel" />
        </button></Tooltip>
      </div>
      <div className="sidebar-project">
        <ProjectSelect projects={projects} project={project} onCreate={createProject}
          tooltip={current ? projectLabel(current) : 'Switch project'}
          onChange={id => { changeProject(id); dismissMobileSidebar() }} />
        {videos.length > 0 && <a className="sidebar-readiness" href={page('processing', project, working[0]?.id)} onClick={dismissMobileSidebar}>
          <Icon name={ready === videos.length ? 'check' : 'clock'} size={13} />
          <span>{summary}</span>
        </a>}
      </div>
      {collapsed ? <Tooltip label="New chat" side="right">{newChat}</Tooltip> : newChat}
      {collapsed ? <Tooltip label="Search chats · Ctrl K" side="right">{searchChats}</Tooltip> : searchChats}
      <nav aria-label="Workspace" className="nav-group">{primary.map(nav)}</nav>
      <nav aria-label="Recent chats" className="nav-group recent-chats">
        <span className="sidebar-heading" title={current?.name}>Recent chats</span>
        {chats.slice(0, 7).map(chat => {
          const active = route.item === chat.id && route.screen === 'chat'
          return <div className="chat-nav-row" key={chat.id}>
            <Tooltip label={chat.name} side="right"><a href={page('chat', project, chat.id)}
              className="nav-link chat-link" aria-label={chat.name} onClick={dismissMobileSidebar}
              aria-current={active ? 'page' : undefined}><Icon name="chat" size={15} /><span>{chat.name}</span></a></Tooltip>
            <ConversationActions project={project} id={chat.id} name={chat.name} current={active} changed={chatsChanged} />
          </div>
        })}
        {chatsLoading && !collapsed && <SkeletonRows label="Loading recent chats" rows={2} />}
        {!chatsLoading && !chats.length && <p className="sidebar-empty">No chats in this project yet.</p>}
      </nav>
      <nav aria-label="Application" className="nav-group">{secondary.map(nav)}</nav>
    </aside>
    <main id="main-content" className="studio-main" tabIndex={-1}>{children}</main>
    {search && <SearchChats key={project} projects={projects} project={project} onClose={() => setSearch(false)} />}
  </div>
}

function SearchChats({ projects, project, onClose }: { projects: Project[]; project: string; onClose: () => void }) {
  const [selected, setSelected] = useState(project)
  const [text, setText] = useState('')
  const [query, setQuery] = useState('')
  useEffect(() => {
    const timer = window.setTimeout(() => setQuery(text.trim()), 180)
    return () => window.clearTimeout(timer)
  }, [text])
  const chats = useResource<Conversation[]>(selected ? chatPath(selected) + (query ? '?q=' + encodeURIComponent(query) : '') : null)
  const matches = chats.data
  return <Dialog title="Search chats" onClose={onClose}>
    <div className="search-controls">
      <SearchField autoFocus value={text} onChange={event => setText(event.target.value)}
        placeholder="Search titles and questions" aria-label="Search titles and questions" maxLength={200} />
      <ProjectSelect projects={projects} project={selected} onChange={setSelected} />
    </div>
    <Problem message={chats.error} />
    <div className="chat-search-results">
      {chats.loading && <SkeletonRows label="Loading conversations" />}
      {matches?.map(chat => <a className="nav-link" key={chat.id} href={page('chat', selected, chat.id)} onClick={onClose}>
        <Icon name="chat" /><span>{chat.name}</span><Icon name="arrow" size={15} /></a>)}
      {matches?.length === 0 && <Empty icon="chat" title={text ? 'No matching chats' : 'No chats in this project'} />}
    </div>
  </Dialog>
}
