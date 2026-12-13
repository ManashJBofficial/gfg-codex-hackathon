/** Render the backend's limited answer formatting without injecting HTML. */
export function AnswerText({ answer, reference }: {
  answer: string
  reference?: (label: string) => { title: string; open: () => void } | undefined
}) {
  return <>{answer.split(/\n+/).filter(line => line.trim()).map((line, index) => {
    const heading = line.startsWith('## ')
    const text = heading ? line.slice(3) : line
    const parts = text.split(/(\*\*[^*]+\*\*|\[\d+(?:,\s*\d+)*\])/g).map((part, i) => {
      if (part.startsWith('**') && part.endsWith('**')) return <strong key={i}>{part.slice(2, -2)}</strong>
      if (reference && /^\[\d+(?:,\s*\d+)*\]$/.test(part)) {
        return <span key={i}>[{part.slice(1, -1).split(',').map((token, j) => {
          const label = token.trim()
          const link = reference(label)
          return <span key={j}>{j > 0 && ', '}{link
            ? <button type="button" className="inline-citation" onClick={link.open}
                title={link.title} aria-label={link.title}>{label}</button> : label}</span>
        })}]</span>
      }
      return part
    })
    return heading ? <h4 key={index}>{parts}</h4> : <p key={index}>{parts}</p>
  })}</>
}
