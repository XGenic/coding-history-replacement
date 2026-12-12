// All fonts are bundled with the pinned Python Typst package.
#let manuscript(title: [], front: (), abstract: [], body) = {
  set document(
    title: title,
    author: "Denis Gurskiy",
    date: datetime(year: 2026, month: 12, day: 12, hour: 12, minute: 0, second: 0),
  )
  set page(
    paper: "us-letter",
    margin: (x: 0.85in, top: 0.85in, bottom: 0.8in),
    numbering: "1",
    header: context {
      if counter(page).get().first() > 1 {
        set text(size: 8pt, fill: luma(105))
        grid(
          columns: (1fr, auto),
          [Coding-history effects on Qwen’s replacement scores],
          [Preprint v1.0.1 · December 2026],
        )
        v(-0.45em)
        line(length: 100%, stroke: 0.4pt + luma(190))
      }
    },
  )
  set text(font: "Libertinus Serif", size: 10pt, fill: luma(15), lang: "en", number-type: "lining")
  set par(justify: true, leading: 0.58em, spacing: 0.88em)
  show raw: set text(font: "DejaVu Sans Mono", size: 8pt)
  show link: set text(fill: rgb("#24516b"))
  set heading(numbering: "1.1")
  show heading: set text(hyphenate: false)
  show heading: set par(justify: false)
  show heading.where(level: 1): set text(size: 12pt, weight: "bold")
  show heading.where(level: 1): set block(above: 1.6em, below: 0.85em)
  show heading.where(level: 2): set text(size: 10.5pt, weight: "bold")
  show heading.where(level: 2): set block(above: 1.3em, below: 0.7em)
  set list(indent: 0.3em, body-indent: 0.6em, spacing: 0.75em)
  set enum(indent: 0.3em, body-indent: 0.6em, spacing: 0.75em)
  set figure(placement: none, gap: 0.75em, numbering: none, supplement: none)
  show figure: set block(breakable: false)
  show figure.where(kind: table): set block(breakable: true)
  show figure.where(kind: table): set figure.caption(position: top)
  show figure.caption: it => block(width: 100%, breakable: false, sticky: true, above: 0pt, below: 0pt)[
    #set text(size: 8.6pt, fill: luma(35))
    #set par(justify: true, leading: 0.5em)
    #set align(left)
    #show raw: set text(size: 7.3pt)
    #it.body
  ]

  align(center)[
    #block(width: 96%)[
      #set par(justify: false, leading: 0.48em)
      #text(size: 16.5pt, weight: "bold", hyphenate: false, title)
    ]
    #for (index, line) in front.enumerate() {
      v(if index == 0 { 1em } else { 0.35em })
      text(size: if index == 0 { 11.5pt } else { 8.8pt }, fill: if index == 0 { luma(15) } else { luma(85) }, line)
    }
  ]
  v(1.1em)
  align(center, block(width: 88%)[
    #set align(left)
    #set text(size: 9.3pt)
    #set par(leading: 0.55em, spacing: 0.8em)
    #align(center, text(size: 9.3pt, weight: "bold")[Abstract])
    #v(0.2em)
    #abstract
  ])
  body
}

#let display-line(body) = align(center, block[
  #set par(justify: false)
  #body
])

#let paper-figure(caption: none, body) = figure(body, caption: caption, placement: top)

#let paper-box(caption: none, body) = figure(
  kind: "box",
  caption: caption,
  block(
    fill: rgb("#F7F8FA"),
    stroke: 0.6pt + rgb("#C5CCD3"),
    radius: 2pt,
    inset: (x: 9pt, y: 8pt),
    width: 100%,
  )[
    #set align(left)
    #set text(size: 8.2pt)
    #set par(justify: false, leading: 0.45em, spacing: 0.55em)
    #show raw: set text(size: 6.9pt)
    #body
  ],
)

#let paper-table(columns: (), alignments: (), header: (), caption: none, ..cells) = figure(
  kind: table,
  caption: caption,
  // Compact captioned tables float together; longer tables remain breakable.
  placement: if caption != none and cells.pos().len() <= 4 * columns.len() { top } else { none },
  {
    set text(size: 8.5pt, number-width: "tabular")
    set par(justify: false, leading: 0.48em)
    show raw: set text(size: 7.2pt)
    table(
      columns: columns,
      align: alignments,
      stroke: none,
      inset: (x: 4pt, y: 3.4pt),
      table.hline(stroke: 0.8pt),
      table.header(..header.map(cell => strong(cell))),
      table.hline(stroke: 0.5pt),
      ..cells.pos(),
      table.hline(stroke: 0.8pt),
    )
  },
)

#let references(body) = {
  set text(size: 9pt)
  set par(justify: false, leading: 0.5em)
  set enum(numbering: "[1]", indent: 0pt, body-indent: 0.55em, spacing: 0.65em)
  body
}
