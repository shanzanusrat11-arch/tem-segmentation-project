#let fmt(value) = {
  if value == none {
    [N/A]
  } else {
    str(calc.round(value, digits: 4))
  }
}

#let signed-percent(value) = {
  if value == none {
    [N/A]
  } else {
    let sign = if value > 0 { "+" } else { "" }
    sign + str(calc.round(value, digits: 2)) + "%"
  }
}

#let performance-table(data) = {
  let methods = data.methods

  let rows = data.model_order
    .map(id => {
      let model = methods.at(id)
      (
        [Model #id],
        fmt(model.macro_dice),
        fmt(model.macro_iou),
      )
    }).flatten()

  table(
    columns: (2fr, 1fr, 1fr),
    align: (left, center, center),
    inset: 7pt,
    table.header(
      [*Model*],
      [*Macro Dice*],
      [*Macro IoU*],
    ),
    ..rows,
  )
}

#let domain-table(data) = {
  let rows = data.model_order.map(id => {
    let model = data.methods.at(id)

    data.domains.map(domain => {
      let result = model.domains.at(domain)
      (
        [Model #id],
        domain,
        fmt(result.dice),
        fmt(result.iou),
      )
    }).flatten()
  }).flatten()

  table(
    columns: (1fr, 1.2fr, 1fr, 1fr),
    align: (left, left, center, center),
    inset: 6pt,
    table.header(
      [*Model*],
      [*Dataset*],
      [*Dice*],
      [*IoU*],
    ),
    ..rows,
  )
}

#let improvement-table(data) = {
  let rows = data.comparisons.pairs().map(pair => {
    let name = pair.at(0)
    let result = pair.at(1)

    (
      name.replace("_vs_", " vs "),
      signed-percent(result.macro_dice.relative_percent),
      signed-percent(result.macro_iou.relative_percent),
    )
  }).flatten()

  table(
    columns: (1fr, 1fr, 1fr),
    align: (left, center, center),
    inset: 7pt,
    table.header(
      [*Comparison*],
      [*Relative Dice change*],
      [*Relative IoU change*],
    ),
    ..rows,
  )
}

#let dynamic-conclusion(data) = {
  data.conclusion
}
