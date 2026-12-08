#let navy = rgb("#142E48")
#let teal = rgb("#168B8A")
#let muted = rgb("#536779")
#let pale = rgb("#EDF4F5")

#let theme(body) = {
  set page(
    width: 13.333in,
    height: 7.5in,
    margin: (
      top: 0.55in,
      bottom: 0.55in,
      left: 0.55in,
      right: 0.55in,
    ),
    fill: white,
    header: line(length: 100%, stroke: 3pt + teal),
    footer: [
      #line(length: 100%, stroke: 0.6pt + muted)
      #set text(size: 10pt, fill: muted)
      TEM Nanoparticle Segmentation
      #h(1fr)
      UCF | December 2026
      #h(1fr)
      #context counter(page).display()
    ],
  )
  set text(font: "Libertinus Serif", size: 19pt, fill: navy, lang: "en")
  set par(leading: 0.45em, spacing: 0.6em)
  set list(spacing: 7pt)
  body
}

#let slide-title(title) = {
  text(size: 28pt, weight: "bold", fill: navy, title)
  v(5pt)
  line(length: 100%, stroke: 1pt + teal)
  v(7pt)
}

#let subtitle(body) = text(
  size: 15pt,
  fill: muted,
  body,
)

#let highlight(body) = block(
  width: 100%,
  fill: pale,
  radius: 6pt,
  inset: 10pt,
  text(size: 19pt, weight: "bold", fill: teal, body),
)

#let metric(value, label) = align(center)[
  #text(size: 34pt, weight: "bold", fill: teal, value)
  #linebreak()
  #text(size: 15pt, fill: muted, label)
]

#let fmt(value) = str(calc.round(value, digits: 4))
