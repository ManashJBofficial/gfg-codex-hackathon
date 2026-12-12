/** Render saved answer sections as plain text with headings. */
export function AnswerText({ answer }: { answer: string }) {
  return <>{answer.split(/\n+/).map((line, index) =>
    line.startsWith('## ') ? <h4 key={index}>{line.slice(3)}</h4> : <p key={index}>{line}</p>
  )}</>
}
