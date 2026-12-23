'use client'

import Link from 'next/link'
import { usePathname } from 'next/navigation'
import type { ReactNode } from 'react'

const PAGES = [
  ['/', 'Live desk'],
  ['/replay', 'Replay lab'],
  ['/results', 'Results'],
  ['/failures', 'Failures'],
  ['/models', 'Models and data'],
  ['/review', 'Case review'],
] as const

export function Shell({ children }: { children: ReactNode }) {
  const path = usePathname()
  return (
    <>
      <a className="skip" href="#content">
        Skip to content
      </a>
      <header className="top">
        <strong>RebookLab</strong>
        <nav aria-label="Pages">
          {PAGES.map(([href, name]) => (
            <Link key={href} href={href} aria-current={path === href ? 'page' : undefined}>
              {name}
            </Link>
          ))}
        </nav>
        <span className="soft">Fictional flights, local simulation</span>
      </header>
      <main id="content">{children}</main>
    </>
  )
}
