"""Shared navigation and reading order for the two independent studies."""

from html import escape

GROUPS = (
    ("Human skin", "Steele et al.", (
        ("steele", "Mural ADRA2B"),
        ("steele-walls", "Cells near the wall"),
        ("steele-width", "Width and T-cell density"),
        ("steele-residency", "T-cell residency markers"),
        ("steele-veins", "CDH23 in veins"),
    )),
    ("Mouse melanoma", "YUMMER1.7", (
        ("mouse", "Small wall profiles"),
        ("mouse-biology", "Division and distance"),
        ("mouse-mural", "Mural neighbors"),
        ("mouse-endothelium", "Endothelial Aplnr"),
        ("mouse-rna", "Rhoj in tumor-like cells"),
    )),
)
TABS = {key: label for _, _, group in GROUPS for key, label in group}


def navigation():
    groups = []
    for species, study, group in GROUPS:
        tabs = []
        for key, label in group:
            n = list(TABS).index(key) + 1
            tabs.append(f'''<a role="tab" id="tab-{key}" href="#{key}" aria-controls="{key}"
              aria-label="{species} · {label}" aria-selected="{'true' if n == 1 else 'false'}"
              tabindex="{0 if n == 1 else -1}"><span class="tab-no">{n:02}</span>{label}</a>''')
        groups.append(f'''<div class="species" role="presentation">
        <div class="group-name" aria-hidden="true">{species}<span>{study}</span></div>
        {''.join(tabs)}</div>''')
    return f'''<nav class="index" aria-label="Biological findings">
      <button id="picker" type="button" aria-expanded="false" aria-controls="findings-list">
        <span>Findings</span><b id="selection"></b></button>
      <div id="findings-list" role="tablist" aria-label="Biological findings" aria-orientation="vertical">
        {''.join(groups)}
      </div>
    </nav>'''


def finding(key, context, title, result, figure, significance, implication, further=""):
    """Each panel can be read independently, including when opened by a bookmark."""
    position = list(TABS).index(key) + 1
    mouse = key.startswith("mouse")
    sample = "Mouse melanoma" if mouse else "Human skin"
    return f'''<article role="tabpanel" tabindex="0" aria-labelledby="tab-{key}" id="{key}">
    <div class="byline">
      <p class="kicker"><b>{sample}</b><span>{escape(context)}</span></p>
      <div class="steps" aria-label="Browse findings">
        <button type="button" data-step="-1" aria-label="Previous finding">←</button>
        <span>{position:02} / {len(TABS)}</span>
        <button type="button" data-step="1" aria-label="Next finding">→</button>
      </div>
    </div>
    <h2>{title}</h2>
    <p class="lead">{result}</p>
    {figure.strip()}
    <div class="interpretation">
      <div class="significance"><h3>Significance</h3><p>{significance}</p></div>
      <div class="implication"><h3>Biological implication</h3><p>{implication}</p></div>
    </div>
    {further.strip()}
    </article>'''


def plot(name, label):
    return f'<div class="plot" role="group" id="{name}" aria-label="{escape(label)}"></div>'


def table(head, rows, *, narrow=None):
    headers = "".join(f'<th scope="col">{escape(c)}</th>' for c in head)
    bodies = []
    for label, *values in rows:
        cells = "".join(
            f'<td data-label="{escape(column)}">{escape(str(value))}</td>'
            for column, value in zip(narrow or head[1:], values, strict=True)
        )
        bodies.append(f'<tr><th scope="row">{escape(label)}</th>{cells}</tr>')
    return f'<div class="table-wrap"><table class="stack"><thead><tr>{headers}</tr></thead><tbody>{"".join(bodies)}</tbody></table></div>'
