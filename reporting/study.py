"""Human and mouse study summaries. Keep estimands and experimental units separate."""
import csv

if __package__:
    from . import mouse, steele
    from .findings import TABS
else:
    import mouse
    import steele
    from findings import TABS

TITLE = "Blood vessel neighborhoods · VesselBiology"
PARTS = (steele, mouse)
SHOTS = (*TABS, "st-evidence", "st-fields", "st-widths", "mouse-geometry", "mouse-matching",
         "mouse-measures", "mouse-sensitivity", "mouse-maps", "mu-balance", "mu-pair", "mu-stains",
         "mu-definitions", "overview", "sources")

HEADER = """<header>
<div class="bar">
  <a class="brand" href="#top">
    <svg viewBox="0 0 40 40" width="37" height="37" fill="none" stroke="currentColor" stroke-linecap="round" aria-hidden="true">
      <path d="M5 34C10 22 21 28 22 15Q22 8 30 4" stroke-width="4.2"/>
      <path d="M14 24Q7 21 7 13M20 20Q26 16 34 19M22 13L15 7M17 24Q25 24 29 33" stroke-width="2.5"/>
      <g fill="currentColor"><circle cx="7" cy="12" r="2"/><circle cx="15" cy="7" r="2"/><circle cx="34" cy="19" r="2"/><circle cx="29" cy="33" r="2"/></g>
    </svg>
    <span>VesselBiology</span></a>
  <h1>Blood vessel neighborhoods</h1>
  <nav aria-label="Study information"><a href="#overview">Overview</a><a href="#sources">Sources</a></nav>
  <span class="access" title="Internal research. Store on authorized systems only.">
    <svg width="15" height="17" viewBox="0 0 16 18" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true">
      <rect x="2" y="7.5" width="12" height="9" rx="2"/><path d="M4.5 7.5V5a3.5 3.5 0 1 1 7 0v2.5M8 11v2"/>
    </svg>Restricted</span>
</div></header>"""


def summary(root):
    with (root / "results/yummer_archive/tumor/contrasts.tsv").open() as f:
        density, = [r for r in csv.DictReader(f, delimiter="\t")
                    if (r["family"], r["scenario"], r["metric"]) == ("pairing", "rna", "profile_mm2")]
    return f"""<details id="overview"><summary>Study overview</summary>
    <p>Stage II uses Xenium spatial transcriptomics to ask which cells and RNA signals distinguish blood vessel
    neighborhoods in human skin and how those neighborhoods differ between two mouse melanoma sections.
    Each study uses its own cell labels and sampling units. No estimate combines species.</p>
    <div class="overview-grid"><div><h3>Human skin</h3>
    <p><a href="#steele">Mural ADRA2B enrichment</a> was the only one of five RNA comparisons to pass correction
    in both cohorts. The Steele atlas also showed <a href="#steele-walls">higher T-cell and F3 fibroblast shares near walls</a>.
    Donor eligibility varies by analysis. Both <a href="#steele-limits">planned clinical questions</a> remain untested.</p></div>
    <div><h3>Mouse melanoma</h3>
    <p>Across <a href="#mouse">{int(float(density["pairs"]))} matched pairs of tumor-rich patches</a>,
    mean wall profile density was {float(density["yummer_tumor"]):.1f} per mm² in sensitive tissue and
    {float(density["yummer_resistance"]):.1f} in resistant tissue. A separate analysis found a
    <a href="#mouse-biology">higher share of division-marker cells</a> farther from walls in resistant tissue.
    One post-treatment section per label leaves variation across animals unknown.</p></div></div>
    <p>Method A connects supported cell outlines. Method H uses images, outlines and cell labels.
    A wall profile is a two-dimensional prediction. Several profiles may belong to one vessel,
    and links between observed cells remain uncertain.</p>
    <p>For YUMMER1.7 the investigator supplied the sensitive and resistant labels. The sections are unmatched.
    Animal identities,
    drug, dose, interval to harvest and response criteria remain unverified. Independent animals with
    documented treatment histories are needed to test response hypotheses.</p></details>"""


SOURCES = """<details id="sources"><summary>Sources and reproducibility</summary>
<p>Keep this page, the in-house tissue images and all downloads on authorized systems.
The <a href="../provenance/README.md">import audit</a> documents the source branches and the adapted code.
Links within the archived editions may require the original checkout.</p>
<ul><li>Human studies · <a href="biology/index.html">Study plan</a> · <a href="vessel_biology.html">Method H neighborhoods</a>
· <a href="vessel_ensembles.html">Replication screen</a> · <a href="../runs/biology/status.md">Measurement status</a></li>
<li>Mouse studies · <a href="yummer.html">Tumor and perivascular results</a> · <a href="cdc42_rhoj.html">Tumor and skin comparison</a>
· <a href="../results/yummer_archive/manifest.json">Recovered table hashes</a></li>
<li>Reproduction · <a href="../README.md">Repository guide</a> · <a href="../provenance/sources.json">Source revisions</a> ·
<a href="../reporting/build.py">HTML generator</a> · <a href="../reporting/README.md">Verification guide</a></li></ul>
<p>All figures and controls work offline. Source links use files in the checkout.</p></details>"""
