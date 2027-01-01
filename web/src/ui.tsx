import { useId, useRef, useState, useEffect, type ReactNode } from 'react'
import {
  Layers3,
  Image,
  Sigma,
  X,
  Play,
  ChevronDown,
  Search,
  Check,
  Copy,
  Info,
  LoaderCircle,
  Inbox,
  CircleAlert,
  type LucideIcon,
} from 'lucide-react'
import { type Run, done, label, num, percent } from './api'

export function Mark() {
  return (
    <svg width="32" height="32" viewBox="0 0 36 36" aria-hidden="true">
      <path fill="#978BFF" d="M2 23.5 18 15l16 8.5-16 9z" />
      <path fill="#7564F7" stroke="var(--card)" strokeWidth="1.4" d="m1 17 17-9 17 9-17 9.5z" />
      <path fill="#5143ED" stroke="var(--card)" strokeWidth="1.4" d="M2 10.5 18 2l16 8.5-16 9z" />
    </svg>
  )
}
export function Glyph({ kind, small = false }: { kind: string; small?: boolean }) {
  const Icon = kind === 'sft' ? Sigma : kind === 'caption' ? Image : Layers3
  return (
    <span className={`glyph ${kind} ${small ? 'mini' : ''}`}>
      <Icon size={small ? 16 : 20} />
    </span>
  )
}
export function Pill({ state }: { state: string }) {
  return (
    <span className={`pill ${state}`}>
      <i />
      {label(state)}
    </span>
  )
}
export function Progress({ run }: { run?: Run | null }) {
  const n = run ? done(run) : 0,
    t = run?.total || 0
  return (
    <div className="progress">
      <div className="between">
        <span>
          {num(n)} <em>/ {num(t)}</em>
        </span>
        <b>{percent(n, t)}</b>
      </div>
      <div className="track">
        <div style={{ width: (t ? (100 * n) / t : 0) + '%' }} />
      </div>
    </div>
  )
}
export function Launch({ onClick, disabled = false }: { onClick: () => void; disabled?: boolean }) {
  return (
    <button className="primary" onClick={onClick} disabled={disabled}>
      <Play size={15} fill="currentColor" />
      생성 시작
    </button>
  )
}
export function Select({
  icon: Icon,
  ...props
}: React.SelectHTMLAttributes<HTMLSelectElement> & { icon?: LucideIcon }) {
  return (
    <div className={'select ' + (Icon ? 'with-icon' : '')}>
      {Icon && <Icon size={16} />}
      <select {...props} />
      <ChevronDown size={15} />
    </div>
  )
}
export function SearchBox({
  text,
  change,
  placeholder,
}: {
  text: string
  change: (s: string) => void
  placeholder: string
}) {
  return (
    <div className="search">
      <Search size={16} />
      <input
        type="search"
        placeholder={placeholder}
        value={text}
        onChange={(e) => change(e.target.value)}
        aria-label={placeholder}
      />
    </div>
  )
}
export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <Inbox size={32} />
      <h3>{title}</h3>
      {children}
    </div>
  )
}
export function Notice({ error, children }: { error?: boolean; children: ReactNode }) {
  return (
    <div role={error ? 'alert' : undefined} className={error ? 'notice error' : 'notice'}>
      {error ? <CircleAlert size={17} /> : <Info size={17} />}
      {children}
    </div>
  )
}
export function Wait({ error }: { error?: string }) {
  return error ? (
    <Notice error>{error}</Notice>
  ) : (
    <div className="empty">
      <LoaderCircle className="spin" />
      불러오는 중
    </div>
  )
}
export function Dialog({
  title,
  close,
  children,
  side = false,
  className = '',
  footer,
}: {
  title: ReactNode
  close: () => void
  children: ReactNode
  side?: boolean
  className?: string
  footer?: ReactNode
}) {
  const titleId = useId()
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const d = ref.current!
    d.showModal()
    return () => d.close()
  }, [])
  return (
    <dialog
      ref={ref}
      aria-labelledby={titleId}
      className={(side ? 'side ' : '') + className}
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
      onClick={(e) => {
        if (e.target === ref.current) close()
      }}
    >
      <div className="dialog-content">
        <header className="between">
          <h2 id={titleId}>{title}</h2>
          <button className="bare" aria-label="닫기" onClick={close}>
            <X />
          </button>
        </header>
        <div className="dialog-body">{children}</div>
        {footer && <footer className="dialog-footer">{footer}</footer>}
      </div>
    </dialog>
  )
}
export function CopyText({ text }: { text: string }) {
  const [state, set] = useState('')
  return (
    <button
      className="small"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text)
          set('복사됨')
        } catch {
          set('직접 선택해 복사하세요')
        }
        setTimeout(() => set(''), 2200)
      }}
    >
      {state === '복사됨' ? <Check size={14} /> : <Copy size={14} />}
      {state || '복사'}
    </button>
  )
}
