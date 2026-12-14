import { useId, useRef } from 'react'
import type { ComponentPropsWithoutRef, ReactNode } from 'react'
import * as AlertPrimitive from '@radix-ui/react-alert-dialog'
import * as CheckboxPrimitive from '@radix-ui/react-checkbox'
import * as DialogPrimitive from '@radix-ui/react-dialog'
import * as SelectPrimitive from '@radix-ui/react-select'
import * as TooltipPrimitive from '@radix-ui/react-tooltip'
import {
  ArrowDown, ArrowRight, ArrowUp, ArrowUpDown, Check, ChevronDown, ChevronUp, CircleAlert, Clock, Copy, Ellipsis, Film, Folder, Layers, LayoutGrid, List, ListTodo,
  Link, LoaderCircle, MessageSquare, PanelLeft, PanelRight, Pause, Play, Plus, RotateCcw, Scissors, Search, Send, Settings,
  ShieldCheck, Sparkles, Square, Upload, X, SlidersHorizontal, Cpu, Plug, ChartNoAxesColumnIncreasing, CircleHelp, ArrowLeft, WandSparkles,
} from 'lucide-react'

const icons = {
  play: Play, film: Film, plus: Plus, search: Search, layers: Layers, spark: Sparkles, folder: Folder,
  chat: MessageSquare, clock: Clock, activity: LoaderCircle, settings: Settings, panel: PanelLeft,
  chevron: ChevronDown, arrow: ArrowRight, send: Send, close: X, upload: Upload, check: Check,
  link: Link, scissors: Scissors, shield: ShieldCheck, alert: CircleAlert, stop: Square, pause: Pause, retry: RotateCcw, queue: ListTodo,
  up: ArrowUp, down: ArrowDown, explorer: PanelRight, copy: Copy, more: Ellipsis, grid: LayoutGrid, list: List, sort: ArrowUpDown,
  sliders: SlidersHorizontal, cpu: Cpu, plug: Plug, usage: ChartNoAxesColumnIncreasing, info: CircleHelp, back: ArrowLeft, setup: WandSparkles,
}
export type IconName = keyof typeof icons

export function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  const Glyph = icons[name]
  return <Glyph aria-hidden="true" size={size} strokeWidth={1.7} className="studio-icon" />
}

export function Tooltip({ label, children, side = 'top' }: {
  label: string; children: ReactNode; side?: 'top' | 'right' | 'bottom' | 'left'
}) {
  return <TooltipPrimitive.Root disableHoverableContent>
    <TooltipPrimitive.Trigger asChild>{children}</TooltipPrimitive.Trigger>
    <TooltipPrimitive.Portal><TooltipPrimitive.Content side={side} sideOffset={7} className="studio-tooltip">
      {label}
    </TooltipPrimitive.Content></TooltipPrimitive.Portal>
  </TooltipPrimitive.Root>
}

export const TooltipProvider = TooltipPrimitive.Provider

export function SearchField(props: Omit<ComponentPropsWithoutRef<'input'>, 'type'>) {
  return <div className="search-field">
    <Icon name="search" size={15} /><input {...props} type="search" />
  </div>
}

export function Select({ label, value, options, onChange, icon, className, popupClassName, disabled, tooltip, placeholder = 'Choose a project' }: {
  label: string; value: string; options: { id: string; name: string; detail?: string; icon?: IconName }[];
  onChange: (value: string) => void; icon?: IconName; className?: string; popupClassName?: string; disabled?: boolean; tooltip?: string; placeholder?: string
}) {
  const trigger = <SelectPrimitive.Trigger className={'studio-select ' + (className ?? '')} aria-label={label}>
      {icon && <Icon name={icon} size={16} />}
      <span className="select-value"><SelectPrimitive.Value placeholder={placeholder} /></span>
      <SelectPrimitive.Icon asChild><Icon name="chevron" size={14} /></SelectPrimitive.Icon>
    </SelectPrimitive.Trigger>
  return <SelectPrimitive.Root value={value} onValueChange={onChange} disabled={disabled || !options.length}>
    {tooltip ? <Tooltip label={tooltip} side="right">{trigger}</Tooltip> : trigger}
    <SelectPrimitive.Portal>
      <SelectPrimitive.Content className={'studio-select-popup ' + (popupClassName ?? '')} position="popper" sideOffset={6} collisionPadding={12}>
        <SelectPrimitive.ScrollUpButton className="select-scroll"><ChevronUp size={15} aria-hidden="true" /></SelectPrimitive.ScrollUpButton>
        <SelectPrimitive.Viewport className="select-options">
          {options.map(option => <SelectPrimitive.Item key={option.id} value={option.id} className={'select-option' + (option.icon ? ' has-option-icon' : '')}
            textValue={option.name}>
            {option.icon && <span className="select-option-icon"><Icon name={option.icon} size={15} /></span>}
            <SelectPrimitive.ItemIndicator className="select-check"><Icon name="check" size={15} /></SelectPrimitive.ItemIndicator>
            <SelectPrimitive.ItemText>{option.name}</SelectPrimitive.ItemText>
            {option.detail && <span className="select-detail" aria-hidden="true">{option.detail}</span>}
          </SelectPrimitive.Item>)}
        </SelectPrimitive.Viewport>
        <SelectPrimitive.ScrollDownButton className="select-scroll"><ChevronDown size={15} aria-hidden="true" /></SelectPrimitive.ScrollDownButton>
      </SelectPrimitive.Content>
    </SelectPrimitive.Portal>
  </SelectPrimitive.Root>
}

export function Switch({ checked, onChange, disabled, children, description }: {
  checked: boolean; onChange: (checked: boolean) => void; disabled?: boolean; children: ReactNode; description?: string
}) {
  const id = useId()
  return <label className="studio-switch-row">
    <span><span id={id}>{children}</span>{description && <small id={id + '-description'}>{description}</small>}</span>
    <button type="button" className="studio-switch" role="switch" aria-checked={checked} aria-labelledby={id}
      aria-describedby={description ? id + '-description' : undefined} disabled={disabled}
      onClick={() => onChange(!checked)}><span /></button>
  </label>
}

export function Checkbox({ checked, onChange, disabled, className, children }: {
  checked: boolean; onChange: (checked: boolean) => void; disabled?: boolean; className?: string; children: ReactNode
}) {
  const labelId = useId()
  return <label className={'studio-check-label ' + (className ?? '')}>
    <CheckboxPrimitive.Root aria-labelledby={labelId} className="studio-checkbox" checked={checked} disabled={disabled}
      onCheckedChange={value => onChange(value === true)}>
      <CheckboxPrimitive.Indicator><Icon name="check" size={13} /></CheckboxPrimitive.Indicator>
    </CheckboxPrimitive.Root>
    <span id={labelId}>{children}</span>
  </label>
}

function restoreDialogFocus(origin: Element | null, event: Event) {
  event.preventDefault()
  if (origin instanceof HTMLElement && origin.isConnected && origin !== document.body) origin.focus()
  else document.getElementById('main-content')?.focus()
}

export function Dialog({ title, onClose, children, busy, className }: {
  title: string; onClose: () => void; children: ReactNode; busy?: boolean; className?: string
}) {
  const origin = useRef(document.activeElement)
  return <DialogPrimitive.Root open onOpenChange={open => { if (!open && !busy) onClose() }}>
    <DialogPrimitive.Portal>
      <DialogPrimitive.Overlay className="studio-overlay" />
      <DialogPrimitive.Content className={'studio-dialog dialog-inner ' + (className ?? '')} aria-describedby={undefined}
        onCloseAutoFocus={event => restoreDialogFocus(origin.current, event)}>
        <div className="row spread">
          <DialogPrimitive.Title>{title}</DialogPrimitive.Title>
          <DialogPrimitive.Close className="icon-button" aria-label="Close dialog" disabled={busy}><Icon name="close" /></DialogPrimitive.Close>
        </div>
        {children}
      </DialogPrimitive.Content>
    </DialogPrimitive.Portal>
  </DialogPrimitive.Root>
}

export function Confirm({ title, message, action, destructive, onClose, onAccept }: {
  title: string; message: string; action: string; destructive?: boolean; onClose: () => void; onAccept: () => void
}) {
  const origin = useRef(document.activeElement)
  return <AlertPrimitive.Root open onOpenChange={open => { if (!open) onClose() }}>
    <AlertPrimitive.Portal>
      <AlertPrimitive.Overlay className="studio-overlay" />
      <AlertPrimitive.Content className="studio-dialog dialog-inner"
        onCloseAutoFocus={event => restoreDialogFocus(origin.current, event)}>
        <AlertPrimitive.Title>{title}</AlertPrimitive.Title>
        <AlertPrimitive.Description className="studio-muted">{message}</AlertPrimitive.Description>
        <div className="row dialog-actions">
          <AlertPrimitive.Cancel className="studio-button">Go back</AlertPrimitive.Cancel>
          <AlertPrimitive.Action className={'studio-button ' + (destructive ? 'danger' : 'primary')}
            onClick={onAccept}>{action}</AlertPrimitive.Action>
        </div>
      </AlertPrimitive.Content>
    </AlertPrimitive.Portal>
  </AlertPrimitive.Root>
}

export function Empty({ icon = 'film', title, children, className }: { icon?: IconName; title: string; children?: ReactNode; className?: string }) {
  return <div className={'studio-empty ' + (className ?? '')}><Icon name={icon} size={21} />
    <h3>{title}</h3>{children}</div>
}

export function Problem({ message }: { message?: string }) {
  return message ? <div role="alert" className="studio-problem"><Icon name="alert" size={16} /><p>{message}</p></div> : null
}

export function Skeleton({ className = '' }: { className?: string }) {
  return <span aria-hidden="true" className={'skeleton ' + className} />
}

export function SkeletonRows({ label, rows = 3 }: { label: string; rows?: number }) {
  return <div role="status" className="skeleton-rows">
    <span className="sr-only">{label}</span>
    {Array.from({ length: rows }, (_, index) => <div className="skeleton-row" key={index}>
      <Skeleton className="skeleton-short" /><Skeleton />
    </div>)}
  </div>
}

export function SkeletonCards({ label = 'Loading recordings', className = 'library-grid', count = 4 }: {
  label?: string; className?: string; count?: number
}) {
  return <div role="status" className={className}>
    <span className="sr-only">{label}</span>
    {Array.from({ length: count }, (_, index) => <div className="skeleton-card" key={index}>
      <Skeleton className="skeleton-preview" /><div><Skeleton /><Skeleton className="skeleton-short" /></div>
    </div>)}
  </div>
}
