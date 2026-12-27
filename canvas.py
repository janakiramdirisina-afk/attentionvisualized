"""HTML/CSS/JS bridge behind every clickable visual: token strips, Attention arcs, Query–key score heatmap, coordinate bars, and Token contributions table."""
import streamlit as st

# One component draws every view. Elements with data-query / data-key report clicks to Python.
_CANVAS = st.components.v2.component(
    "attention_canvas",
    html='<div id="root"></div>',
    css="""
    #root{color:#17202c;font:14px Helvetica,Arial,sans-serif}
    .scroll{overflow:auto}
    [data-query],[data-key]{cursor:pointer}
    [data-query]:focus-visible,[data-key]:focus-visible{outline:2px solid #17202c;outline-offset:2px}
    svg{display:block;margin:0 auto;height:auto;font-size:14px}
    svg [data-query]:hover rect{fill:#0057e7}
    svg [data-query]:hover text{fill:white}

    .arc-grid{position:relative;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,72px),1fr));
      gap:64px 6px;padding:64px 24px 8px 4px;box-sizing:border-box;margin:auto}
    .arc-grid svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
    .arc-grid button,.strip button{background:#eff4fb;color:inherit;border:0;border-radius:6px;font:inherit}
    .arc-grid button{position:relative;min-width:0;padding:7px 4px}
    .arc-grid button:hover,.strip button:hover:enabled{background:#cee0ff}
    .arc-grid button.on,.strip button.on:enabled{background:#0057e7;color:white;font-weight:bold}
    .arc-grid button span{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    .strip{display:flex;flex-wrap:wrap;gap:6px;max-height:122px;padding:3px}
    .strip button{font-size:13px;padding:6px 11px}
    .strip button small{margin-right:5px}
    .strip button:disabled{opacity:.55;cursor:not-allowed}

    .neurons{display:grid;grid-template-columns:minmax(0,2fr) minmax(190px,1fr);gap:24px;padding:4px}
    .neurons h4{margin:0 0 12px;font:600 15px Helvetica,Arial,sans-serif}
    .vectors{overflow-x:auto}
    .vector{display:grid;align-items:center;grid-template-columns:62px 1fr;min-width:390px;margin:8px 0}
    .vector svg{width:100%;height:32px;background:#f4f6f8}
    .key-attention{max-height:225px;overflow:auto;padding:3px}
    .key-attention button{display:grid;grid-template-columns:minmax(0,1fr) 1fr 54px;gap:8px;
      align-items:center;width:100%;padding:6px;border:0;background:white;text-align:left;font:inherit;color:inherit}
    .key-attention span{overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
    .key-attention strong{text-align:right;font-variant-numeric:tabular-nums}
    .key-attention button:hover{background:#eff4fb}
    .key-attention button.on{background:#ffedc7}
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
function drawArcs(grid) {
  const svg = grid.querySelector("svg")
  const query = grid.querySelector(".on")
  const bounds = grid.getBoundingClientRect()
  if (!bounds.width) return
  const origin = query.getBoundingClientRect()
  const qx = origin.left - bounds.left + origin.width / 2, qy = origin.top - bounds.top
  const edges = [...grid.querySelectorAll("[data-weight]")]
  edges.sort((a, b) => Number(a.dataset.weight) - Number(b.dataset.weight))
  const paths = edges.map(target => {
    const rect = target.getBoundingClientRect()
    const x = rect.left - bounds.left + rect.width / 2, y = rect.top - bounds.top
    let curve, tip = y, direction = 1, endX = x
    if (target === query) {
      endX = x - 4
      curve = `M ${x+10} ${y} C ${x+33} ${y-46} ${x-20} ${y-46} ${endX} ${y-5}`
    } else if (y === qy) {
      const lift = 16 + 42 * (qx-x) / bounds.width
      curve = `M ${qx} ${qy} Q ${(qx+x)/2} ${qy-2*lift} ${x} ${y-5}`
    } else {
      // Rise through the right gutter, then turn below the target row.
      const lane = bounds.width - 4 - 12 * x / bounds.width
      tip = rect.bottom - bounds.top
      direction = -1
      const bend = Math.min(22, (qy-tip)/4)
      curve = `M ${qx} ${qy} Q ${qx} ${qy-bend} ${(qx+lane)/2} ${qy-bend}
        Q ${lane} ${qy-bend} ${lane} ${qy-2*bend} L ${lane} ${tip+2*bend}
        Q ${lane} ${tip+bend} ${(lane+x)/2} ${tip+bend} Q ${x} ${tip+bend} ${x} ${tip+5}`
    }
    const color = target.dataset.color
    return `<path d="${curve}" fill="none" stroke="${color}" stroke-width="${target.dataset.stroke}"/>
      <path d="M ${endX} ${tip} l -4 ${-8*direction} h 8 Z" fill="${color}"/>`
  })
  svg.innerHTML = paths.join("")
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
        box.scrollLeft += a.left + a.width / 2 - b.left - b.width / 2
        box.scrollTop += a.top + a.height / 2 - b.top - b.height / 2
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
    const e = target.closest("[data-query],[data-key]")
    if (!e || e.disabled) return false
    const value = {}
    if (e.dataset.query !== undefined) value.query = Number(e.dataset.query)
    if (e.dataset.key !== undefined) value.key = Number(e.dataset.key)
    setTriggerValue("pick", value)
    return true
  }
  const tip = root.querySelector(".column-tip")
  if (tip) {
    const show = event => {
      const header = event.target.closest(".contrib th")
      if (!header) { tip.hidePopover(); return }
      tip.querySelector("strong").textContent = header.dataset.name
      tip.querySelector("span").textContent = header.dataset.description
      tip.showPopover()
      const box = header.getBoundingClientRect()
      tip.style.left = Math.max(4, Math.min(box.left, window.innerWidth - tip.offsetWidth - 4)) + "px"
      tip.style.top = (box.bottom + tip.offsetHeight + 4 <= window.innerHeight
        ? box.bottom + 4 : Math.max(0, box.top - tip.offsetHeight - 4)) + "px"
    }
    root.onpointerover = root.onfocusin = show
    root.onpointerleave = root.onfocusout = () => tip.hidePopover()
  }
  root.onclick = event => {
    const button = event.target.closest(".contrib th button")
    if (!button) { pick(event.target); return }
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
  return () => observer?.disconnect()
}
""",
)


def canvas(markup, key):
    """Render HTML into the shared canvas component and sync query/key click triggers."""
    def picked():
        value = st.session_state[key].pick
        if value:
            for name in ("query", "key"):
                if name in value:
                    st.session_state[name] = int(value[name])

    _CANVAS(data={"html": markup}, key=key, on_pick_change=picked)
