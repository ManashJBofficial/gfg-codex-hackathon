import { createRoot } from 'react-dom/client'
import { App } from './App'
import { TooltipProvider } from './ui'
import { FeedbackProvider } from './feedback'
import './tokens.css'
import './studio.css'
import './workspace.css'
import './pages.css'
import './setup.css'
import './manage.css'
import './library.css'

const root = document.getElementById('root')
if (root) createRoot(root).render(<TooltipProvider delayDuration={350}>
  <FeedbackProvider><App /></FeedbackProvider>
</TooltipProvider>)
