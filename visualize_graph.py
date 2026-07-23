"""
Visualize the RegulationCheck compliance LangGraph pipeline.
Run: python visualize_graph.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

fig, ax = plt.subplots(1, 1, figsize=(16, 20))
ax.set_xlim(0, 16)
ax.set_ylim(0, 20)
ax.axis("off")
fig.patch.set_facecolor("#0f1117")
ax.set_facecolor("#0f1117")

# ── Colour palette ──────────────────────────────────────────────────────────
C_INPUT    = "#1e3a5f"   # dark blue
C_ROUTER   = "#1a3a2a"   # dark green
C_RETRIEVAL= "#2d1f4a"   # dark purple
C_DOMAIN   = "#3a1f1f"   # dark red
C_SYNTHESIS= "#1f2d3a"   # dark teal
C_OUTPUT   = "#2d2d1a"   # dark yellow
C_EDGE     = "#4a90d9"   # bright blue
C_COND     = "#e8a020"   # amber
C_TEXT     = "#e8eaf0"
C_LABEL    = "#a0b0c8"
C_BORDER   = "#2a3a5a"

def draw_node(ax, x, y, w, h, label, sublabel, color, border="#3a5a8a", radius=0.3):
    box = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle=f"round,pad=0.05,rounding_size={radius}",
        facecolor=color, edgecolor=border, linewidth=1.5, zorder=3
    )
    ax.add_patch(box)
    ax.text(x, y + 0.1, label, ha="center", va="center",
            fontsize=10, fontweight="bold", color=C_TEXT, zorder=4)
    if sublabel:
        ax.text(x, y - 0.32, sublabel, ha="center", va="center",
                fontsize=7.5, color=C_LABEL, zorder=4, style="italic")

def arrow(ax, x1, y1, x2, y2, color=C_EDGE, label=None, style="->", lw=1.8):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle=style, color=color,
            lw=lw, connectionstyle="arc3,rad=0.0"
        ), zorder=2
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx + 0.15, my, label, fontsize=7.5, color=color,
                va="center", fontweight="bold", zorder=5)

def curved_arrow(ax, x1, y1, x2, y2, rad=0.2, color=C_EDGE, label=None, lw=1.8):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="->", color=color,
            lw=lw, connectionstyle=f"arc3,rad={rad}"
        ), zorder=2
    )
    if label:
        mx = (x1 + x2) / 2
        my = (y1 + y2) / 2 + rad * 1.5
        ax.text(mx, my, label, fontsize=7.5, color=color,
                va="center", ha="center", fontweight="bold", zorder=5)

# ── Layout positions (x, y) ─────────────────────────────────────────────────
CX = 8.0   # center x

nodes = {
    "user":       (CX, 19.0),
    "router":     (CX, 16.8),
    "retriever":  (CX, 14.5),
    "reranker":   (CX, 12.2),
    "dpdp":       (3.5, 9.8),
    "labour":     (CX, 9.8),
    "gdpr":       (12.5, 9.8),
    "synthesis":  (CX, 7.2),
    "sse":        (CX, 4.8),
    "end":        (CX, 2.8),
}

# ── Draw nodes ───────────────────────────────────────────────────────────────
draw_node(ax, *nodes["user"],      4.0, 0.9, "User Query",        "query + tenant_id + profile", C_INPUT,    "#2a5a9a")
draw_node(ax, *nodes["router"],    4.0, 0.9, "Router Agent",      "Gemini Flash · classifies domains", C_ROUTER, "#2a6a4a")
draw_node(ax, *nodes["retriever"], 4.0, 0.9, "Retriever",         "pgvector + BM25 + LightRAG", C_RETRIEVAL,"#5a3a8a")
draw_node(ax, *nodes["reranker"],  4.0, 0.9, "Reranker",          "FlashRank cross-encoder", C_RETRIEVAL,  "#5a3a8a")

draw_node(ax, *nodes["dpdp"],      3.6, 0.9, "DPDP Agent",        "DPDP Act 2023", C_DOMAIN,    "#8a3a3a")
draw_node(ax, *nodes["labour"],    3.6, 0.9, "Labour Agent",      "Four Labour Codes", C_DOMAIN, "#8a3a3a")
draw_node(ax, *nodes["gdpr"],      3.6, 0.9, "GDPR Agent",        "GDPR + EU AI Act", C_DOMAIN,  "#8a3a3a")

draw_node(ax, *nodes["synthesis"], 4.0, 0.9, "Synthesis Agent",   "merge · deduplicate · severity", C_SYNTHESIS,"#2a6a7a")
draw_node(ax, *nodes["sse"],       4.0, 0.9, "SSE Stream",        "token / trace / done events", C_OUTPUT,   "#7a7a2a")
draw_node(ax, *nodes["end"],       3.2, 0.8, "END",               "final_answer · citations", "#1a2a1a",    "#3a7a3a")

# ── Straight edges ───────────────────────────────────────────────────────────
arrow(ax, CX, 18.55, CX, 17.25)                     # user → router
arrow(ax, CX, 16.35, CX, 14.95)                     # router → retriever
arrow(ax, CX, 14.05, CX, 12.65)                     # retriever → reranker

# reranker → domain agents (conditional fan-out)
arrow(ax, 6.8, 11.9,  4.85, 10.27, color=C_COND)   # → dpdp
arrow(ax, CX,  11.75, CX,   10.27, color=C_COND)   # → labour
arrow(ax, 9.2, 11.9, 11.15, 10.27, color=C_COND)   # → gdpr

# domain agents → synthesis (fan-in)
arrow(ax, 4.85, 9.33,  6.7,  7.65, color="#50b860")  # dpdp → synthesis
arrow(ax, CX,   9.33,  CX,   7.65, color="#50b860")  # labour → synthesis
arrow(ax, 11.15,9.33,  9.3,  7.65, color="#50b860")  # gdpr → synthesis

arrow(ax, CX, 6.75, CX, 5.25)    # synthesis → sse
arrow(ax, CX, 4.35, CX, 3.22)    # sse → end

# ── Conditional fan-out label ─────────────────────────────────────────────
ax.text(CX, 11.45, "conditional edge — route_to_agents()",
        ha="center", va="center", fontsize=8, color=C_COND,
        fontweight="bold", zorder=5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#1a1408", edgecolor=C_COND, linewidth=1))

# ── State annotations (right side) ─────────────────────────────────────────
def state_note(ax, x, y, lines, color="#2a3a2a", border="#3a6a3a"):
    text = "\n".join(lines)
    ax.text(x, y, text, fontsize=7, color="#90b890", va="center", ha="left",
            family="monospace", zorder=5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=color,
                      edgecolor=border, linewidth=1))

state_note(ax, 10.3, 17.9,
    ["state IN:", "  query", "  tenant_id", "  tenant_profile"],
    "#1a2a1a", "#2a5a2a")

state_note(ax, 10.3, 15.6,
    ["state OUT:", "  domains: ['dpdp','labour']", "  router_confidence: 0.94"],
    "#1a2a1a", "#2a5a2a")

state_note(ax, 10.3, 13.3,
    ["state OUT:", "  retrieved_chunks: [...]", "  (tenant-filtered)"],
    "#1a1a2a", "#2a2a5a")

state_note(ax, 10.3, 11.0,
    ["state OUT:", "  reranked_chunks: [...]", "  (cross-encoder scored)"],
    "#1a1a2a", "#2a2a5a")

state_note(ax, 10.3, 8.0,
    ["state OUT (Annotated[list, add]):", "  domain_responses += [{", "    domain, analysis,", "    citations, findings", "  }]"],
    "#2a1a1a", "#5a2a2a")

state_note(ax, 10.3, 6.0,
    ["state OUT:", "  final_answer", "  citations (deduped)", "  agent_trace"],
    "#1a1a2a", "#2a4a5a")

# ── Legend ──────────────────────────────────────────────────────────────────
legend_x, legend_y = 0.5, 5.5
items = [
    (C_INPUT,    "#2a5a9a", "Entry point / User"),
    (C_ROUTER,   "#2a6a4a", "Router (domain classifier)"),
    (C_RETRIEVAL,"#5a3a8a", "Retrieval pipeline"),
    (C_DOMAIN,   "#8a3a3a", "Domain specialist agents"),
    (C_SYNTHESIS,"#2a6a7a", "Synthesis agent"),
    (C_OUTPUT,   "#7a7a2a", "Output / SSE stream"),
]
ax.text(legend_x, legend_y + 0.5, "Legend", fontsize=9, color=C_TEXT,
        fontweight="bold")
for i, (fc, ec, lbl) in enumerate(items):
    yy = legend_y - i * 0.65
    box = FancyBboxPatch((legend_x, yy - 0.2), 0.8, 0.4,
                         boxstyle="round,pad=0.05",
                         facecolor=fc, edgecolor=ec, linewidth=1, zorder=3)
    ax.add_patch(box)
    ax.text(legend_x + 1.0, yy, lbl, fontsize=8, color=C_LABEL, va="center")

# Arrow legend
arrow_y = legend_y - len(items) * 0.65 - 0.2
ax.annotate("", xy=(legend_x + 0.8, arrow_y), xytext=(legend_x, arrow_y),
            arrowprops=dict(arrowstyle="->", color=C_COND, lw=1.8))
ax.text(legend_x + 1.0, arrow_y, "Conditional edge", fontsize=8, color=C_COND, va="center")

arrow_y2 = arrow_y - 0.55
ax.annotate("", xy=(legend_x + 0.8, arrow_y2), xytext=(legend_x, arrow_y2),
            arrowprops=dict(arrowstyle="->", color="#50b860", lw=1.8))
ax.text(legend_x + 1.0, arrow_y2, "Fan-in to synthesis", fontsize=8, color="#50b860", va="center")

# ── Title ────────────────────────────────────────────────────────────────────
ax.text(CX, 19.7, "RegulationCheck — LangGraph Compliance Pipeline",
        ha="center", va="center", fontsize=14, fontweight="bold",
        color=C_TEXT)
ax.text(CX, 19.35, "regulation-check-engine / app / graph / compliance_graph.py",
        ha="center", va="center", fontsize=8, color=C_LABEL, family="monospace")

plt.tight_layout(pad=0.5)
out = "compliance_graph.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="#0f1117")
print(f"Saved → {out}")
