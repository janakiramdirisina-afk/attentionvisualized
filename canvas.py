"""HTML/CSS/JS bridge behind every clickable visual: token strips, Attention arcs, Query–key score heatmap, coordinate bars, and Token contributions table."""
import streamlit as st

# One component draws every view. Elements with data-query / data-key report clicks to Python.
_CANVAS = st.components.v2.component(
    "attention_canvas",
    html='<div id="root"></div>',
    css="""
    #root{color:#17202c;font:14px Helvetica,Arial,sans-serif}
    .scroll{overflow:auto}
    .block-overview svg{width:100%;min-width:760px;max-width:calc(58dvh * 1220 / 472);margin:0}
    .block-overview [data-view]{cursor:pointer}
    .block-overview [data-view]:is(:hover,:focus-visible) .overview-hit{
      stroke:#0057e7;stroke-width:2.5}
    .block-overview [data-view]:focus-visible{outline:none}
    .block-overview text{pointer-events:none}
    .overview-query-label text{paint-order:stroke;stroke:white;stroke-width:4px;stroke-linejoin:round}
    [data-query],[data-key]{cursor:pointer}
    [data-query]:focus-visible,[data-key]:focus-visible{outline:2px solid #17202c;outline-offset:2px}
    svg{display:block;margin:0 auto;height:auto;font-size:14px}
    svg [data-query]:hover rect{fill:#008744}
    svg [data-query]:hover text{fill:white}

    .arc-grid{position:relative;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,72px),1fr));
      gap:64px 6px;padding:64px 24px 8px 4px;box-sizing:border-box;margin:auto}
    .arc-grid svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
    .arc-grid button,.strip button{background:#eff4fb;color:inherit;border:0;border-radius:6px;font:inherit}
    .arc-grid button{position:relative;min-width:0;padding:7px 4px}
    .strip button:hover:enabled{background:#cee0ff}
    .arc-grid button:hover,.strip button[data-query]:hover:enabled{background:#d9f0e3}
    .strip button.on:enabled{background:#0057e7;color:white;font-weight:bold}
    .arc-grid button.on,.strip button[data-query].on:enabled{background:#008744;color:white;font-weight:bold}
    .arc-grid button span{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    .strip{display:flex;flex-wrap:wrap;gap:6px;max-height:122px;padding:3px}
    .strip button{font-size:13px;padding:6px 11px}
    .strip button small{margin-right:5px}
    .strip button:disabled{opacity:.55;cursor:not-allowed}

    .score-detail{position:fixed;inset:auto;margin:0;box-sizing:border-box;width:min(940px,calc(100vw - 16px));
      max-height:calc(100vh - 16px);overflow:auto;padding:12px 14px;background:white;color:#17202c;
      border:1px solid #cbd5e2;border-radius:10px;box-shadow:0 6px 24px rgba(23,32,44,.2);
      font:14px Helvetica,Arial,sans-serif;pointer-events:none}
    .score-detail.pinned{pointer-events:auto}
    .detail-weight{display:grid;grid-template-columns:minmax(0,1fr) 1fr 54px;gap:8px;align-items:center;padding:5px}
    .detail-weight.selected{background:#ffedc7}
    .neurons{display:grid;grid-template-columns:minmax(0,2fr) minmax(190px,1fr);gap:24px;padding:4px}
    .neurons h4{margin:0 0 12px;font:600 15px Helvetica,Arial,sans-serif}
    .vectors{overflow-x:auto}
    .vector{display:grid;align-items:center;grid-template-columns:62px 1fr;min-width:390px;margin:8px 0}
    .vector svg{width:100%;height:32px;background:#f4f6f8}
    .key-attention{max-height:225px;overflow:auto;padding:3px}
    .key-attention span{overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
    .key-attention strong{text-align:right;font-variant-numeric:tabular-nums}
    .key-attention i{height:10px;background:#008744}
    @container (max-width:650px){.neurons{grid-template-columns:1fr}}
    .neuron-panel{container-type:inline-size}
    .contrib{width:100%;min-width:490px;font:14px Helvetica,Arial,sans-serif}
    .contrib th,.contrib td{position:static;height:32px;padding:2px 6px;text-align:right}
    .contrib thead th{position:sticky;top:0}
    .contrib th button{font:inherit;color:inherit;border:0;background:none;cursor:pointer}
    .column-tip{position:fixed;inset:auto;margin:0;box-sizing:border-box;max-width:min(290px,90vw);
      padding:10px 13px;border:1px solid #d5dfed;border-radius:10px;background:rgba(255,255,255,.96);
      color:#17202c;box-shadow:0 3px 14px rgba(23,32,44,.18);font:14px/1.45 Helvetica,Arial,sans-serif;
      pointer-events:none}
    .column-tip strong{display:block;margin-bottom:6px;font-weight:600}
    .contrib sub,.contrib sup{font-size:.74em}
    .contrib [aria-sort=ascending] button::after{content:" ↑"}
    .contrib [aria-sort=descending] button::after{content:" ↓"}
    .matrix-frame{position:relative;box-sizing:border-box;margin:auto;padding:31px 0 0 32px}
    .matrix-frame table{width:100%}
    .matrix-frame thead tr::before{content:"";display:table-cell;background:white}
    .matrix-axis{position:absolute;color:#465360;font-size:13px;font-weight:600}
    .key-axis{top:0;left:120px;right:1px;text-align:center}
    .key-axis::after{content:"";display:block;height:6px;margin-top:3px;border:solid #68788b;border-width:1px 1px 0}
    .query-axis{top:67px;bottom:1px;left:0;width:27px;display:grid;align-items:center;writing-mode:vertical-rl;
      transform:rotate(180deg);text-align:center}
    .query-axis::before{content:"";position:absolute;inset:0 auto 0 0;width:6px;border:solid #68788b;border-width:1px 1px 1px 0}
    table{border-spacing:1px;background:#cbd5e2;font-size:12px;table-layout:fixed;margin:0 auto}
    th,td{height:46px;padding:0;text-align:center;background:white}
    th{background:#eff4fb;height:34px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:500}
    thead th{position:sticky;top:0;z-index:2}
    tbody th{position:sticky;left:0;z-index:1;text-align:left;padding:0 8px}
    th.on{background:#0057e7;color:white;font-weight:bold}
    th[scope=row].on{background:#008744}
    td.col{background:#edf3ff}
    td.masked{color:#566170;background:#f2f3f4}
    td button{all:unset;cursor:pointer;box-sizing:border-box;width:100%;height:100%;display:flex;
      flex-direction:column;align-items:center;justify-content:flex-end;padding-bottom:3px;gap:2px}
    td button:hover{background:#cee0ff}
    td button:focus-visible{outline:2px solid #17202c;outline-offset:-2px}
    td.pair{background:#ffa700;font-weight:bold}
    td i{flex:1;display:grid;place-items:center}
    td i b{display:block}
    .positive{border-radius:50%;background:#0057e7}
    .negative{background:#d62d20}
    """,
    js="""
function visualScale(element) {
  return element.currentCSSZoom || element.getBoundingClientRect().width / element.offsetWidth || 1
}

function positionPopup(popup, anchor, gap) {
  const scale = visualScale(popup)
  const rect = anchor.getBoundingClientRect()
  const {width, height} = popup.getBoundingClientRect()
  const below = rect.bottom + gap
  const top = below + height <= innerHeight - gap ? below : rect.top - height - gap
  popup.style.top = Math.max(gap, Math.min(top, innerHeight - height - gap)) / scale + "px"
  popup.style.left = Math.max(gap, Math.min(rect.left, innerWidth - width - gap)) / scale + "px"
}

function drawArcs(grid) {
  const svg = grid.querySelector("svg")
  const query = grid.querySelector(".on")
  const bounds = grid.getBoundingClientRect()
  if (!bounds.width) return
  const scale = visualScale(grid)
  const width = bounds.width / scale
  const origin = query.getBoundingClientRect()
  const qx = (origin.left - bounds.left + origin.width / 2) / scale
  const qy = (origin.top - bounds.top) / scale
  const edges = [...grid.querySelectorAll("[data-weight]")]
  edges.sort((a, b) => Number(a.dataset.weight) - Number(b.dataset.weight))
  const paths = edges.map(target => {
    const rect = target.getBoundingClientRect()
    const x = (rect.left - bounds.left + rect.width / 2) / scale
    const y = (rect.top - bounds.top) / scale
    let curve
    if (target === query) {
      curve = `M ${x+10} ${y} C ${x+33} ${y-46} ${x-20} ${y-46} ${x-4} ${y-2}`
    } else if (y === qy) {
      const lift = 16 + 42 * (qx-x) / width
      curve = `M ${qx} ${qy} Q ${(qx+x)/2} ${qy-2*lift} ${x} ${y-2}`
    } else {
      // Rise through the right gutter, then turn below the target row.
      const lane = width - 4 - 12 * x / width
      const tip = (rect.bottom - bounds.top) / scale + 2
      const bend = Math.min(22, (qy-tip)/4)
      curve = `M ${qx} ${qy} Q ${qx} ${qy-bend} ${(qx+lane)/2} ${qy-bend}
        Q ${lane} ${qy-bend} ${lane} ${qy-2*bend} L ${lane} ${tip+2*bend}
        Q ${lane} ${tip+bend} ${(lane+x)/2} ${tip+bend} Q ${x} ${tip+bend} ${x} ${tip}`
    }
    return `<path d="${curve}" fill="none" stroke="#d62d20" stroke-linecap="round"
      stroke-width="${target.dataset.stroke}" opacity="${target.dataset.opacity}"
      marker-end="url(#red-arc-tip)"/>`
  })
  svg.innerHTML = '<defs><marker id="red-arc-tip" markerWidth="6" markerHeight="6" refX="5" refY="3" ' +
    'orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0 L6 3 L0 6 Z" fill="#d62d20"/></marker></defs>' +
    paths.join("")
}

function scorePreview(root, data, pick) {
  const panel = root.querySelector(".score-detail")
  const scope = JSON.stringify(data.scope)
  if (root._scoreScope !== scope) root._pin = null
  root._scoreScope = scope
  const selector = ".matrix-frame button[data-query][data-key]"
  let anchor
  const escape = text => String(text).replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[c])
  const percent = value => (100 * value).toFixed(2) + "%"
  const hide = () => {
    if (panel.matches(":popover-open")) panel.hidePopover()
    anchor = null
  }
  function position() {
    if (!anchor || !panel.matches(":popover-open")) return
    positionPopup(panel, anchor, 8)
  }
  function show(cell, pinned) {
    const query = Number(cell.dataset.query), key = Number(cell.dataset.key)
    const q = data.queries[query], k = data.keys[key - data.firstColumn]
    const {first, probabilities} = data.rows[query]
    const product = q.map((value, i) => value * k[i])
    const dot = product.reduce((sum, value) => sum + value, 0)
    const peak = Math.max(...q.map(Math.abs), ...k.map(Math.abs))
    const token = index => (index + 1) + ': "' + escape(data.labels[index]) + '"'
    function lane(label, vector, scale) {
      const bars = vector.map((value, i) => {
        const height = 15 * Math.abs(value) / (scale || 1)
        const y = value >= 0 ? 16 - height : 16
        const color = value >= 0 ? "#0057e7" : "#d62d20"
        return '<rect x="' + i * 6 + '" y="' + y + '" width="5" height="' + height +
          '" fill="' + color + '"><title>Dimension ' + (i + 1) + ' · ' + label + ' ' +
          value.toFixed(4) + '</title></rect>'
      }).join("")
      return '<div class="vector"><b>' + label + '<br><small>±' + scale.toPrecision(2) +
        '</small></b><svg viewBox="0 0 ' + vector.length * 6 +
        ' 32" preserveAspectRatio="none" role="img" aria-label="' + label +
        ' by dimension"><path d="M0 16 H9999" stroke="#a8b3c0" stroke-width=".5"/>' + bars + '</svg></div>'
    }
    const weights = probabilities.map((value, i) =>
      '<div class="detail-weight' + (i + first === key ? ' selected' : '') + '"><span>' + token(i + first) +
      '</span><i style="width:' + percent(value) + '"></i><strong>' + percent(value) + '</strong></div>'
    ).join("")
    panel.innerHTML = '<div class="neurons"><section><h4>Query ' + token(query) + ' × Key ' + token(key) +
      '</h4><div class="vectors">' + lane("Query", q, peak) + lane("Key", k, peak) +
      lane("Product", product, Math.max(...product.map(Math.abs))) +
      '</div><p>Q·K <b>' + dot.toFixed(3) + '</b> → logit <b>' + (dot / data.divisor).toFixed(3) +
      '</b> → attention <b>' + percent(probabilities[key - first]) +
      '</b></p></section><section><h4>Attention by key</h4><div class="key-attention">' +
      weights + '</div></section></div>'
    panel.classList.toggle("pinned", pinned)
    anchor = cell
    if (!panel.matches(":popover-open")) panel.showPopover()
    position()
  }
  const restore = root._pin && root.querySelector(
    selector + '[data-query="' + root._pin[0] + '"][data-key="' + root._pin[1] + '"]'
  )
  if (restore) show(restore, true)
  else {
    root._pin = null
    hide()
  }
  const preview = event => {
    if (root._pin) return
    const cell = event.target.closest(selector)
    if (cell && cell !== anchor) show(cell, false)
  }
  const leave = event => {
    if (!root._pin && !anchor?.contains(event.relatedTarget)) hide()
  }
  const click = event => {
    const cell = event.target.closest(selector)
    if (!cell) return
    root._pin = [cell.dataset.query, cell.dataset.key]
    show(cell, true)
    pick(cell)
  }
  const dismiss = event => {
    if (event.composedPath().some(node => node === panel || (node.matches?.(selector) && root.contains(node)))) return
    root._pin = null
    hide()
  }
  const escapeKey = event => {
    if (event.key === "Escape") {
      root._pin = null
      hide()
    }
  }
  const scroll = event => {
    if (panel.contains(event.target)) return
    if (root._pin) position()
    else hide()
  }
  const events = [
    [root, "pointerover", preview], [root, "focusin", preview],
    [root, "pointerout", leave], [root, "focusout", leave], [root, "click", click],
    [document, "pointerdown", dismiss, true], [document, "keydown", escapeKey],
    [window, "resize", position], [root, "scroll", scroll, true], [document, "scroll", scroll, true],
  ]
  for (const [element, name, listener, capture] of events) element.addEventListener(name, listener, capture)
  return () => {
    for (const [element, name, listener, capture] of events) element.removeEventListener(name, listener, capture)
  }
}

export default function ({ data, parentElement, setTriggerValue }) {
  const root = parentElement.querySelector("#root")
  if (root._html !== data.html) {
    // Redrawing replaces the elements, so carry scroll position and focus across.
    const old = root.querySelector(".scroll")
    const place = old && [old.scrollLeft, old.scrollTop]
    const active = root.getRootNode().activeElement
    const focus = active && root.contains(active) && [active.dataset.query, active.dataset.key]
    root.innerHTML = data.html
    root._html = data.html
    const box = root.querySelector(".scroll")
    if (place) {
      box.scrollLeft = place[0]
      box.scrollTop = place[1]
    }
    const on = box.querySelector(".pair, .on")
    if (on) {
      const a = on.getBoundingClientRect(), b = box.getBoundingClientRect()
      if (a.left < b.left || a.right > b.right + 1 || a.top < b.top || a.bottom > b.bottom + 1) {
        const scale = visualScale(box)
        box.scrollLeft += (a.left + a.width / 2 - b.left - b.width / 2) / scale
        box.scrollTop += (a.top + a.height / 2 - b.top - b.height / 2) / scale
      }
    }
    if (focus) {
      const same = [...root.querySelectorAll("[data-query],[data-key]")]
        .find(e => e.dataset.query === focus[0] && e.dataset.key === focus[1])
      if (same) same.focus({ preventScroll: true })
    }
  }
  const grid = root.querySelector(".arc-grid")
  let observer
  if (grid) {
    drawArcs(grid)
    observer = new ResizeObserver(() => drawArcs(grid))
    observer.observe(grid)
  }
  const pick = target => {
    const e = target.closest("[data-query],[data-key],[data-view]")
    if (!e || e.disabled) return false
    const value = {}
    if (e.dataset.view !== undefined) value.view = e.dataset.view
    if (e.dataset.query !== undefined) value.query = Number(e.dataset.query)
    if (e.dataset.key !== undefined) value.key = Number(e.dataset.key)
    setTriggerValue("pick", value)
    return true
  }
  const stopPreview = data.details && scorePreview(root, data.details, pick)
  const tip = root.querySelector(".column-tip")
  if (tip) {
    const show = event => {
      const header = event.target.closest(".contrib th")
      if (!header) { tip.hidePopover(); return }
      tip.querySelector("strong").textContent = header.dataset.name
      tip.querySelector("span").textContent = header.dataset.description
      tip.showPopover()
      positionPopup(tip, header, 4)
    }
    root.onpointerover = root.onfocusin = show
    root.onpointerleave = root.onfocusout = () => tip.hidePopover()
  }
  root.onclick = event => {
    const button = event.target.closest(".contrib th button")
    if (!button) {
      if (!data.details) pick(event.target)
      return
    }
    const th = button.parentElement, table = th.closest("table"), index = th.cellIndex
    const asc = th.getAttribute("aria-sort") !== "ascending"
    table.querySelectorAll("[aria-sort]").forEach(h => h.removeAttribute("aria-sort"))
    th.setAttribute("aria-sort", asc ? "ascending" : "descending")
    const body = table.tBodies[0]
    const rows = [...body.rows].sort((a,b) => {
      const x = a.cells[index], y = b.cells[index]
      const order = index === 1 ? x.textContent.localeCompare(y.textContent) : Number(x.dataset.value)-Number(y.dataset.value)
      return asc ? order : -order
    })
    body.append(...rows)
  }
  root.onkeydown = event => {
    // Native buttons already turn Enter and Space into clicks. SVG groups do not.
    if ((event.key === "Enter" || event.key === " ") && !event.target.closest("button")
        && pick(event.target)) event.preventDefault()
  }
  return () => {
    observer?.disconnect()
    if (stopPreview) stopPreview()
  }
}
""",
)


def canvas(markup, key, *, details=None, views=None):
    """Render HTML into the shared canvas component and sync query/key click triggers."""
    def picked():
        value = st.session_state[key].pick
        if value:
            if views and value.get("view") in views:
                st.session_state.view = views[value["view"]]
            for name in ("query", "key"):
                if name in value:
                    st.session_state[name] = int(value[name])

    _CANVAS(data={"html": markup, "details": details}, key=key, on_pick_change=picked)
