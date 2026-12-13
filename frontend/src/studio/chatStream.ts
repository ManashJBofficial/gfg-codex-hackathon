import { ApiError } from '../api'

export class StreamFailure extends Error {
  constructor(message: string, readonly retryable = true) { super(message) }
}

export async function streamChat(path: string, payload: unknown, signal: AbortSignal,
  receive: (type: string, value: unknown) => void) {
  const connection = new AbortController()
  let idle: ReturnType<typeof setTimeout> | undefined
  function resetIdle() {
    clearTimeout(idle)
    idle = setTimeout(() => connection.abort(), 30000)
  }
  resetIdle()
  let reader: ReadableStreamDefaultReader<string> | undefined
  try {
    const response = await fetch('/api' + path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify(payload),
      signal: AbortSignal.any([signal, connection.signal]),
      cache: 'no-store',
    })
    if (!response.ok) {
      const problem = await response.json().catch(() => undefined)
      throw new ApiError(response.status, problem?.error?.message || problem?.detail || 'Chat could not open a stream.')
    }
    if (!response.body || !response.headers.get('Content-Type')?.includes('text/event-stream')) {
      throw new StreamFailure('The backend did not return a chat stream. Reload after restarting the backend.', false)
    }
    reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
    let buffer = ''
    let type = 'message'
    let data: string[] = []
    for (;;) {
      const chunk = await reader.read()
      if (chunk.done) {
        if (!buffer.endsWith('\r')) break
        buffer += '\n'
      } else {
        resetIdle()
        buffer += chunk.value
      }
      let start = 0
      for (let i = 0; i < buffer.length; i += 1) {
        const end = buffer[i]
        if (end !== '\n' && end !== '\r') continue
        if (end === '\r' && i === buffer.length - 1) break
        const line = buffer.slice(start, i)
        if (end === '\r' && buffer[i + 1] === '\n') i += 1
        start = i + 1
        if (!line) {
          if (data.length) {
            const value: unknown = JSON.parse(data.join('\n'))
            receive(type, value)
            if (type === 'complete' || type === 'error') return
          }
          type = 'message'
          data = []
        } else if (!line.startsWith(':')) {
          const colon = line.indexOf(':')
          const field = colon < 0 ? line : line.slice(0, colon)
          const value = colon < 0 ? '' : line.slice(colon + 1).replace(/^ /, '')
          if (field === 'event') type = value
          if (field === 'data') data.push(value)
        }
      }
      buffer = buffer.slice(start)
    }
    throw new Error('The connection ended before the answer was received.')
  } finally {
    clearTimeout(idle)
    if (reader) await reader.cancel().catch(() => undefined)
  }
}
