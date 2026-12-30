"""Shared definitions for the Cdc42 / Rhoj Xenium study."""
import os
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("XENIUM_DATA", "/share/crsp/lab/xhx/xhx/data/20260916__213735__20260916_0926X-02_GaneA"))
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs/cache/gtpase_skin_tumor"
OUT = ROOT / "results/gtpase_skin_tumor"
GENES = ("Cdc42", "Rhoj")
CODEWORDS = {"Cdc42": 1, "Rhoj": 2}  # gene_panel.json
MIN_TX = 50      # cell-level analyses use cells with at least this many gene transcripts
BLOCK = 250.0    # um, spatial bootstrap block
BIN = 100.0      # um, map bin
SEED = 20261224
# region -> (short label, model group, condition). Names follow the 'rename' column of the two spreadsheets.
SAMPLES = {
    "b16_10724_tumor": ("B16 control A", "B16", "control"),
    "b16_21225_5e_3": ("B16 control B", "B16", "control"),
    "b16_3e_arn22089": ("B16 + ARN22089", "B16", "ARN22089"),
    "yum17_a39_4e_6623": ("Yumm1.7 control", "YUMM", "control"),
    "yumm17_arn22089_6e_10223": ("Yumm1.7 + ARN22089", "YUMM", "ARN22089"),
    "yummer_tumor": ("Yummer1.7 sensitive", "YUMMER", "sensitive"),
    "yummer_resistance": ("Yummer1.7 resistant", "YUMMER", "resistant"),
    "w_v_2e": ("Skin control #1", "Skin", "control"),
    "w_v_skin": ("Skin control #2", "Skin", "control"),
    "w_arn22089": ("Skin + ARN22089 #1", "Skin", "ARN22089"),
    "w_arn22089_6e": ("Skin + ARN22089 #2", "Skin", "ARN22089"),
    "ll37_v": ("Rosacea control #1", "Skin", "LL37 control"),
    "ll37_v_2e": ("Rosacea control #2", "Skin", "LL37 control"),
    "ll37_arn22089": ("Rosacea + ARN22089 #1", "Skin", "LL37 ARN22089"),
    "ll37_arn22089_6e": ("Rosacea + ARN22089 #2", "Skin", "LL37 ARN22089"),
}
# Marker genes confirmed present on the panel. Cdc42 and Rhoj are never used for typing.
MARKERS = {
    "Endothelial": "Pecam1 Cdh5 Kdr Tek Egfl7 Vwf Esam Erg Sox17 Sox18 Tie1 Flt1 Plvap Clec14a Ecscr Podxl Mmrn1 Flt4 Prox1".split(),
    "Mural": "Notch3 Myh11 Abcc9 Kcnj8 Des Mcam Gucy1a1 Cnn1".split(),
    "Fibroblast": "Col1a1 Col1a2 Col5a1 Lum Mfap5 Pdgfra Fbln1 Dpp4 Fbn1 Mmp2 Tnxb".split(),
    "Myeloid": "Cd68 Adgre1 Csf1r Mrc1 Cd163 Cd14 Fcgr3 Ms4a7 Itgam Itgax Csf3r C3ar1".split(),
    "T / NK": "Cd3e Cd3d Cd3g Cd2 Cd8a Cd8b1 Cd4 Gzmb Ncr1 Il2rb Lck Lat".split(),
    "Mast": "Tpsb2 Tpsab1 Hdc Ms4a2 Tph1".split(),
    "Keratinocyte": "Trp63 Dsp Dsc3 Dsg1a Dsc1 Epcam Grhl3 Krt71 Gata3 Itgb4 Serpinb5 Hal Celsr1 Jag2 Tbx1 Lhx2 Sox21".split(),
    "Sebocyte": "Far2 Cidea Cers4 Elovl4 Echdc1 Msmo1".split(),
    "Adipocyte": "Adipoq Plin1 Lep Retn Cyp2e1 Lipe".split(),
    "Muscle": "Ttn Myh4 Myh1 Myh2 Ryr1 Actn2 Trdn Casq1".split(),
    "Melanocytic": "Dct Tyr Tyrp1 Sox10 Slc45a2 Oca2 Mlana Trpm1".split(),
}
# Genes without a plausible source in these tissues; co-enriched in low-content / necrotic B16 areas.
ARTIFACT = "Amy2a5 Defa5 Klra8 Chil3 Scgb1b27 Cyp2g1 Diras1 Arhgap44 Cyp2a5".split()
# Vendor graph clusters (>= MIN_TX cells only) that seed malignant and epithelial sub-profiles. Read from their top genes:
# melanocytic (B16), or cycling / hypoxic / neural-crest-like programs without stromal or immune genes (Yumm, Yummer).
# One profile per cluster, so cycling or hypoxic malignant cells are not pushed into a small unrelated class.
SEEDS = {
    "b16_10724_tumor": {"Tumor": [1, 3, 4, 6, 10]},
    "b16_21225_5e_3": {"Tumor": [3, 4, 5, 7, 8, 9, 10, 11], "Erythroid": [12, 15]},
    "b16_3e_arn22089": {"Tumor": [1, 2, 3, 4, 7, 9]},
    "yum17_a39_4e_6623": {"Tumor": [3, 5, 6, 8]},
    "yumm17_arn22089_6e_10223": {"Tumor": [1, 3, 4, 5, 6, 7, 9]},
    "yummer_tumor": {"Tumor": [1, 2, 3, 4, 6, 7, 8, 9]},
    "yummer_resistance": {"Tumor": [2, 3, 4, 5]},
    "ll37_arn22089": {"Epidermis": [4, 7], "Hair follicle": [3]},
    "ll37_v": {"Epidermis": [4, 5], "Hair follicle": [3, 6, 8]},
    "w_arn22089": {"Epidermis": [3, 4]},
    "w_v_skin": {"Epidermis": [3, 4], "Hair follicle": [6]},
}
# Marker-anchored classes per model group; a class needs >= MIN_ANCHOR anchors or it is dropped (cells fall to Ambiguous/others).
MIN_ANCHOR = 100
GROUP_TYPES = {
    "B16": ["Endothelial", "Mural", "Fibroblast", "Myeloid", "T / NK", "Keratinocyte", "Artifact"],
    "YUMM": ["Endothelial", "Mural", "Fibroblast", "Myeloid", "T / NK", "Mast", "Keratinocyte", "Muscle", "Artifact"],
    "YUMMER": ["Endothelial", "Mural", "Fibroblast", "Myeloid", "T / NK", "Mast", "Keratinocyte", "Artifact"],
    "Skin": ["Sebocyte", "Fibroblast", "Endothelial", "Mural", "Myeloid", "T / NK", "Mast", "Adipocyte", "Muscle"],
}


def folder(region):
    hit = list(DATA.glob(f"output-*__{region}__*"))
    assert len(hit) == 1, (region, hit)
    return hit[0]


# Signaling modules, built only from genes on this panel. Sources:
# MSigDB v2024.1 mouse Hallmark (MH) and human Reactome (C2:CP:REACTOME), bundled with the Claude Science
# expression skill; Reactome symbols are matched to mouse genes by symbol case only (ortholog proxy).
def sets_dir():
    """Folder holding mouse.sets.tsv and human.sets.tsv. Set MSIGDB_SETS to point elsewhere."""
    if os.environ.get("MSIGDB_SETS"):
        return Path(os.environ["MSIGDB_SETS"])
    roots = [Path(os.environ["CS_PLUGINS"])] if os.environ.get("CS_PLUGINS") else []
    roots += [Path.home() / ".claude/plugins/cache", Path.home() / ".claude/plugins/synced"]
    for root in roots:
        for d in sorted(root.glob("**/claude-science*/**/skills/expression"), reverse=True):
            if (d / "mouse.sets.tsv").exists():
                return d
    raise FileNotFoundError("MSigDB set files not found; set MSIGDB_SETS to the folder holding mouse.sets.tsv")
REACTOME = ("REACTOME_CDC42_GTPASE_CYCLE", "REACTOME_RHOJ_GTPASE_CYCLE", "REACTOME_RAC1_GTPASE_CYCLE", "REACTOME_RHOA_GTPASE_CYCLE",
            "REACTOME_RHO_GTPASES_ACTIVATE_PAKS", "REACTOME_RHO_GTPASES_ACTIVATE_FORMINS", "REACTOME_RHO_GTPASES_ACTIVATE_WASPS_AND_WAVES",
            "REACTOME_RHO_GTPASES_ACTIVATE_IQGAPS", "REACTOME_RHO_GTPASES_ACTIVATE_ROCKS", "REACTOME_SEMA4D_INDUCED_CELL_MIGRATION_AND_GROWTH_CONE_COLLAPSE",
            "REACTOME_MAP2K_AND_MAPK_ACTIVATION", "REACTOME_ERK_MAPK_TARGETS", "REACTOME_MAPK_TARGETS_NUCLEAR_EVENTS_MEDIATED_BY_MAP_KINASES",
            "REACTOME_ONCOGENIC_MAPK_SIGNALING", "REACTOME_NEGATIVE_REGULATION_OF_MAPK_PATHWAY", "REACTOME_MTORC1_MEDIATED_SIGNALLING",
            "REACTOME_MTOR_SIGNALLING", "REACTOME_YAP1_AND_WWTR1_TAZ_STIMULATED_GENE_EXPRESSION", "REACTOME_RAF_ACTIVATION")
HALLMARK = ("HALLMARK_MTORC1_SIGNALING", "HALLMARK_PI3K_AKT_MTOR_SIGNALING", "HALLMARK_TNFA_SIGNALING_VIA_NFKB", "HALLMARK_APOPTOSIS",
            "HALLMARK_INFLAMMATORY_RESPONSE", "HALLMARK_INTERFERON_GAMMA_RESPONSE", "HALLMARK_ANGIOGENESIS", "HALLMARK_HYPOXIA",
            "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION", "HALLMARK_G2M_CHECKPOINT", "HALLMARK_E2F_TARGETS", "HALLMARK_MYC_TARGETS_V1",
            "HALLMARK_GLYCOLYSIS", "HALLMARK_P53_PATHWAY", "HALLMARK_APICAL_JUNCTION", "HALLMARK_KRAS_SIGNALING_UP")
# Hand-built modules for steps the collections above do not isolate: the drug's two reported readouts
# (Jahid et al. 2022, doi:10.1016/j.celrep.2022.110641) and the actomyosin arm RhoJ loss is reported to raise.
CUSTOM = {
    "CDC42/RhoJ effectors (direct)": "Pak1 Pak2 Pak3 Wasl Was Baiap2 Cdc42ep4 Cdc42bpb Iqgap1 Iqgap2 Iqgap3 Pard6a Pard6b Pard3 Prkci Prkcz Map3k11 Diaph1 Diaph3 Wipf1 Nck1 Arhgef7 Arhgef6",
    "ERK output genes": "Dusp4 Dusp5 Dusp6 Spry1 Spry2 Spry4 Etv1 Etv4 Etv5 Fosl1 Ccnd1 Egr1 Spred1 Epha2 Myc",
    "mTORC1 / S6 output": "Mtor Rptor Rheb Eif4ebp1 Akt1 Akt3 Ddit4 Trib3 Atf4 Atf5 Psat1 Hk2 Ldha Pfkp Srebf1 Hmgcr",
    "NF-kB and inflammation": "Tnfaip3 Cxcl1 Cxcl2 Ccl2 Relb Nfkb1 Nfkb2 Birc3 Tnf Il1b Ccl5 Icam1 Vcam1 Sele Selp Ptgs2 Nos2 Il1rn Sod2",
    "Apoptosis": "Bcl2l11 Bbc3 Pmaip1 Bax Fas Casp3 Casp8 Bcl2 Bcl2l1 Mcl1 Gadd45a Cdkn1a Bad Trp53 Apaf1",
    "Actomyosin and adhesion": "Limk1 Limk2 Myh9 Myh10 Flna Cttn Pxn Ptk2 Src Vcl Tln1 Zyx Tagln Cnn1 Actg2 Rhoa Rhoc",
    "Tip-cell and sprouting": "Apln Angpt2 Dll4 Kdr Flt1 Pgf Vegfa Nid2 Plvap Cxcr4 Igfbp3 Pdgfb Notch1 Hey1 Sox17",
    "Cell cycle": "Mki67 Top2a Ccnb1 Mcm2 Ccne1 E2f1 Cdk1 Pcna Ccna2 Cenpa Cenpf Aurka Aurkb Plk1 Cdc20 Knl1 Espl1",
}
MIN_SET = 8        # panel genes a module needs
MIN_SET_COUNTS = 2000   # transcripts a module needs in a group before it is scored
# Fine-grained states. Scored within an already assigned coarse type; a cell keeps the best state if it leads.
STATES = {
    "Endothelial": {
        "Arterial / Notch-high": "Gja5 Gja4 Dll4 Sox17 Hey1 Hey2 Efnb2 Notch1 Jag1",
        "Tip / sprouting": "Apln Angpt2 Pgf Adm Igfbp3 Nid2 Cxcr4 Col4a1 Pdgfb",
        "Venous / capillary": "Selp Sele Ackr1 Nr2f2 Vcam1 Icam1 Car4 Rgcc Cd36 Aplnr Lpl Ephb4 Vwf",
        "Lymphatic": "Prox1 Flt4 Lyve1 Ccl21a Ccl21b Pdpn Mmrn1 Reln Hecw2 Itga9 Nrp2",
    },
    "Mural": {"Pericyte": "Kcnj8 Abcc9 Vstm4 Cspg4 Gucy1a1 Atp1b2 Trpc6 Trpc3 Notch3",
              "Smooth muscle": "Myh11 Cnn1 Actg2 Synpo2 Itga8 Itga7 Myocd Ano1 Des Tagln"},
    "Fibroblast": {"Matrix / myofibroblast": "Postn Col12a1 Lrrc15 Tnc Thbs2 Cthrc1 Lox Fap Mmp13 Tagln Col11a1",
                   "Inflammatory / universal": "C3 Cxcl12 Sfrp2 Sfrp1 Dpp4 Cd34 Mfap5 C4b Tnxb Il33 Efemp1 Col14a1 Cxcl14 Prelp C7"},
    "Myeloid": {"Resident / C1q-like macrophage": "Mrc1 Cd163 Lyve1 Folr2 F13a1 Ccl8 Clec10a Cd209d Fcrls Cd209a",
                "Inflammatory / lipid macrophage": "Arg1 Mmp12 Il1rn Msr1 Bcl2a1a Trem2 Lpl Nos2 Mmp9",
                "Interferon-stimulated": "Cxcl9 Cxcl10 Ifit3 Isg15 Gbp2 Ifi204 Acod1 Cd40",
                "Dendritic": "Flt3 Xcr1 Clec9a Ccr7 Cd209a Ciita Fscn1 Batf3 Zbtb46 Cd207 Il12b",
                "Neutrophil": "Csf3r Cxcr2 Ly6g Sell Hdc Alox15"},
    "T / NK": {"Cytotoxic T": "Cd8a Cd8b1 Gzma Prf1 Gzmb Lag3 Tigit Pdcd1 Cxcr6",
               "Helper / regulatory T": "Cd4 Foxp3 Il2ra Ctla4 Icos Cd40lg Il7r Tnfrsf4 Ikzf2",
               "NK": "Ncr1 Klrb1c Klrk1 Klrc1 Eomes Xcl1 Klra8"},
    "Tumor": {"Cycling": "Mki67 Top2a Cenpa Cenpe Cenpf Kif20b Kif20a Knl1 Espl1 Aurka Aurkb Plk1 Bub1b Sgo1 Ccnb1 Cdc20 Ccna2 Mcm2 Dhfr Uhrf1 Hells Dtl E2f1 Fen1",
              "Hypoxic / glycolytic": "Vegfa Ero1l Slc2a1 Bnip3 Pgf Ddit4 Ldha Pfkl Pgk1 Egln1 Hk2 Trib3 Pdk1 Adm Egln3",
              "Interferon-stimulated": "Isg15 Ifit1 Ifit3 Cxcl10 Cxcl9 Usp18 Irf7 Stat1 Gbp2 Zbp1",
              "Neural crest-like": "Dmp1 Nr2f1 Etv1 Jak3 Enpp1 Fam20c Ednra Tbx2 Ngfr Nrn1 Pax3 Sox9",
              "Stress / AP-1": "Fosl1 Hbegf Ereg Il11 Ptgs2 Cxcl1 Mmp3 Nr4a1 Hspa1b Dusp1 Egr1 Hmox1",
              "Pigmented": "Dct Tyr Tyrp1 Oca2 Slc45a2 Gpr143 Mc1r Trpm1 Mitf"},
    "Epidermis": {"Basal / proliferative": "Trp63 Itgb4 Itga6 Itga3 Cdh3 Lamb3 Wnt10a Mki67 Col17a1",
                  "Differentiated": "Dsc1 Krt78 Hal Cgn Btc Ly6m Lipm Grhl3 Klk5 Il1f5 Ppl"},
}


FIX = {"mtorc1": "mTORC1", "mtor": "mTOR", "pi3k": "PI3K", "akt": "AKT", "tnfa": "TNFα", "nfkb": "NF-κB", "g2m": "G2M", "e2f": "E2F",
       "myc": "MYC", "kras": "KRAS", "v1": "", "p53": "p53", "gtpase": "GTPase", "gtpases": "GTPases", "cdc42": "CDC42", "rhoj": "RHOJ",
       "rhoa": "RHOA", "rac1": "RAC1", "paks": "PAKs", "wasps": "WASPs", "waves": "WAVEs", "iqgaps": "IQGAPs", "rocks": "ROCKs",
       "mapk": "MAPK", "map2k": "MAP2K", "erk": "ERK", "yap1": "YAP1", "wwtr1": "WWTR1", "taz": "TAZ", "raf": "RAF", "sema4d": "SEMA4D"}


def pretty(raw, prefix):
    """MSigDB set name to a readable label."""
    w = [FIX.get(x, x) for x in raw.split("_")]
    w = [x for x in w if x]
    if w[0] == raw.split("_")[0]:          # not a fixed-case token, so capitalize it
        w[0] = w[0][0].upper() + w[0][1:]
    return prefix + " ".join(w)


def modules(genes):
    """{module: index array} over `genes`, with Cdc42 and Rhoj always removed."""
    pool, out = set(genes) - set(GENES), {}
    up = {g.upper(): g for g in pool}
    sets = sets_dir()
    for line in (sets / "mouse.sets.tsv").read_text().splitlines():
        f = line.split("\t")
        if f[0] in HALLMARK:
            out[pretty(f[0][9:].lower(), "Hallmark: ")] = [g for g in f[1:] if g in pool]
    for line in (sets / "human.sets.tsv").read_text().splitlines():
        f = line.split("\t")
        if f[0] in REACTOME:
            out[pretty(f[0][9:].lower(), "Reactome: ")] = [up[g] for g in f[1:] if g in up]
    for k, v in CUSTOM.items():
        out[k] = [g for g in dict.fromkeys(v.split()) if g in pool]
    idx = {g: i for i, g in enumerate(genes)}
    return {k: np.array([idx[g] for g in v]) for k, v in out.items() if len(v) >= MIN_SET}
