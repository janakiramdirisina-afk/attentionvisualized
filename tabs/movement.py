"""Compare token residual streams around each complete transformer block."""
import math

import altair as alt
import streamlit as st
import torch

from model import layer_residuals, token_label


RED = "#D62D20"
BLUE = "#0057E7"
ORANGE = "#FFA700"
PLOT_SIZE = 224


def _framed(chart, block):
    """Reserve identical plot and axis space for every block."""
    return (
        chart.properties(
            title=f"Attention block {block}",
            width=PLOT_SIZE,
            height=PLOT_SIZE,
            padding={"left": 58, "right": 18, "top": 28, "bottom": 46},
            autosize=alt.AutoSizeParams(type="none", contains="content"),
        )
        .configure_view(stroke="#94A3B8", strokeWidth=1, fill="#FFFFFF")
        .configure_axis(
            domain=False, grid=True, gridColor="#E2E8F0", tickColor="#94A3B8",
            labelColor="#526174", titleColor="#17202C", labelFontSize=10,
            titleFontSize=11, labelPadding=5, titlePadding=9, tickCount=5,
        )
        .configure_title(anchor="start", color="#17202C", fontSize=13, offset=10)
    )


def _shared_projection(blocks):
    # Each boundary appears once, including the embedding and final block output.
    boundaries = [blocks[0][0], *(after for _, after in blocks)]
    center = torch.stack([vectors.mean(dim=0) for vectors in boundaries]).mean(dim=0)
    width = center.numel()
    covariance = center.new_zeros((width, width))
    for vectors in boundaries:
        centered = vectors - center
        covariance.addmm_(centered.T, centered)
    _, directions = torch.linalg.eigh(covariance)
    basis = directions[:, -2:].flip(dims=(1,))
    projected = [(vectors - center) @ basis for vectors in boundaries]
    return list(zip(projected[:-1], projected[1:]))


def _local_projection(before, after):
    centered = torch.cat((before, after))
    centered -= centered.mean(dim=0)
    left, singular, _ = torch.linalg.svd(centered, full_matrices=False)
    projected = left[:, :2] * singular[:2]
    if len(before) == 1:
        projected[:, 1] = 0
    return projected.chunk(2)


def _plot(start, end, tokens, query, block, domain):
    rows = []
    for (index, label), (x, y), (x_after, y_after) in zip(tokens, start.tolist(), end.tolist()):
        dx, dy = x_after - x, y_after - y
        distance = math.hypot(dx, dy)
        rows.append({
            "token": label,
            "query": index == query,
            "x_before": x, "y_before": y,
            "x_after": x_after, "y_after": y_after,
            "angle": math.degrees(math.atan2(dx, dy)) % 360,
            "show_arrowhead": distance > domain * 1e-6,
        })

    chart = alt.Chart(alt.Data(values=rows)).encode(
        tooltip=[
            alt.Tooltip("token:N", title="Token"),
            alt.Tooltip("x_before:Q", title="Before PC1", format=".3f"),
            alt.Tooltip("y_before:Q", title="Before PC2", format=".3f"),
            alt.Tooltip("x_after:Q", title="After PC1", format=".3f"),
            alt.Tooltip("y_after:Q", title="After PC2", format=".3f"),
        ],
    )
    scale = alt.Scale(domain=[-domain, domain], nice=False)
    axis = alt.Axis(format=".3~g")
    x = alt.X("x_before:Q", title="PC1", scale=scale, axis=axis)
    y = alt.Y("y_before:Q", title="PC2", scale=scale, axis=axis)
    x_after = alt.X("x_after:Q", title="PC1", scale=scale, axis=axis)
    y_after = alt.Y("y_after:Q", title="PC2", scale=scale, axis=axis)
    paths = chart.mark_rule(color=ORANGE, strokeWidth=0.9, opacity=0.65).encode(
        x=x, y=y, x2="x_after:Q", y2="y_after:Q"
    )
    arrows = chart.transform_filter("datum.show_arrowhead").mark_point(
        shape="triangle-up", color=ORANGE, filled=True, size=45, opacity=0.65
    ).encode(
        x=x_after,
        y=y_after,
        angle=alt.Angle("angle:Q", scale=None),
    )
    starts = chart.mark_circle(color=RED, opacity=1, size=24).encode(x=x, y=y)
    ends = chart.mark_circle(color=BLUE, opacity=1, size=24).encode(x=x_after, y=y_after)
    ring = chart.transform_filter("datum.query").mark_point(
        shape="circle", color="#008744", filled=False, size=145, strokeWidth=2
    )
    return _framed(
        paths + starts + ends + arrows + ring.encode(x=x, y=y) + ring.encode(x=x_after, y=y_after),
        block,
    )


def _metric_plot(values, tokens, query, block, metric, domain):
    rows = [
        {"position": index + 1, "token": label, "value": value, "query": index == query}
        for (index, label), value in zip(tokens, values)
    ]
    chart = alt.Chart(alt.Data(values=rows)).mark_circle(opacity=1, clip=True).encode(
        x=alt.X("position:Q", title="Token position", axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y(
            "value:Q", title=metric, scale=alt.Scale(domain=domain, nice=False),
            axis=alt.Axis(format=".3~g"),
        ),
        color=alt.condition("datum.query", alt.value("#008744"), alt.value(BLUE)),
        size=alt.condition("datum.query", alt.value(125), alt.value(50)),
        tooltip=[alt.Tooltip("token:N", title="Token"), alt.Tooltip("value:Q", title=metric, format=".6g")],
    )
    return _framed(chart, block)


def render_movement_tab(ctx):
    """Show projected trajectories or exact full-space movement for every block."""
    view = st.segmented_control(
        "View", ["PCA", "Update L2 norm", "Before/after cosine"],
        default="PCA", required=True, key="movement_view",
    )
    hide_first = st.toggle("Hide token 1", disabled=len(ctx.labels) == 1, key="movement_hide_first")
    start = int(hide_first and len(ctx.labels) > 1)
    if start and ctx.query == 0:
        st.caption("The active query is token 1 and is currently hidden.")

    tokens = [(i, token_label(i + 1, ctx.labels[i])) for i in range(start, len(ctx.labels))]
    blocks = [
        tuple(vectors[start:] for vectors in layer_residuals(ctx.model, ctx.steps, ctx.context, layer))
        for layer in range(ctx.layers)
    ]
    if view == "PCA":
        shared = st.toggle("Shared PCA basis", key="movement_shared_pca")
        axes = "All blocks share PCA axes and scale." if shared else "Each block fits its own PCA axes."
        st.caption(
            "Red dots show block inputs, blue dots show outputs after attention and the MLP, "
            f"and orange arrows connect them. Green rings mark the active query. {axes}"
        )
        projected = _shared_projection(blocks) if shared else [
            _local_projection(before, after) for before, after in blocks
        ]
        domains = [
            max(1e-6, 1.12 * max(float(before.abs().max()), float(after.abs().max())))
            for before, after in projected
        ]
    elif view == "Update L2 norm":
        st.caption("Full-space length of the update for each token. Green marks the active query.")
        values = [(after - before).norm(dim=1).tolist() for before, after in blocks]
        metric_domain = [0, max(1e-6, max(map(max, values)) * 1.05)]
    else:
        st.caption(
            "Full-space cosine between each token's input and output vectors. "
            "A value of 1 means the same direction. Green marks the active query."
        )
        values = []
        for before, after in blocks:
            valid = (before.norm(dim=1) > 0) & (after.norm(dim=1) > 0)
            cosine = torch.cosine_similarity(before, after, dim=1).clamp(-1, 1)
            values.append([value if ok else None for value, ok in zip(cosine.tolist(), valid.tolist())])
        metric_domain = [-1, 1]

    with st.container(horizontal=True, gap="medium", horizontal_alignment="left"):
        for layer in range(ctx.layers):
            if view == "PCA":
                domain = max(domains) if shared else domains[layer]
                chart = _plot(*projected[layer], tokens, ctx.query, layer + 1, domain)
            else:
                chart = _metric_plot(values[layer], tokens, ctx.query, layer + 1, view, metric_domain)
            st.altair_chart(chart, width="content", theme=None)
