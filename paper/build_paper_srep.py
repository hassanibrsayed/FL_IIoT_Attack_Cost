"""Scientific Reports version of the manuscript; numbers computed from the result CSVs."""
import json
import math
import os
from collections import Counter

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.chdir(ROOT)
CENS = 6
PARTS = ["iid", "dir0.5", "dir0.1"]
PLAB = {"iid": "IID", "dir0.5": "Dir(0.5)", "dir0.1": "Dir(0.1)"}
ALAB = {"fedavg": "FedAvg", "median": "Median", "trimmed": "Trimmed mean",
        "fedavg_clip": "FedAvg+clip", "median_clip": "Median+clip", "trimmed_clip": "Trimmed+clip",
        "cosw": "Cos-weight", "cosdrop": "Cos-drop", "krum": "Krum"}
AGGS = ["fedavg", "median", "trimmed"]
stats = json.load(open("paper/data_stats.json"))


# ------------------------------------------------------------------ data helpers
def fmt(v):
    return ">5" if v >= CENS else f"{v:g}"


def cost_str(df, part, agg, col="cost_any"):
    v = df[(df.partition == part) & (df.aggregator == agg)][col].astype(float).to_numpy()
    if len(v) == 0:
        return "–"
    return f"{fmt(np.median(v))} [{fmt(v.min())}..{fmt(v.max())}]"


def boot_ci(df, part, agg, col="cost_any"):
    v = df[(df.partition == part) & (df.aggregator == agg)][col].astype(float).clip(upper=CENS).to_numpy()
    if len(v) == 0:
        return "–"
    b = np.median(np.random.default_rng(0).choice(v, (10000, len(v))), axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return f"[{fmt(lo)}, {fmt(hi)}]"


def nseeds(df):
    return df.seed.nunique() if "seed" in df else int(df.groupby(["partition", "aggregator"]).size().min())


def sign_p(k_less, k_more):
    n = k_less + k_more
    if n == 0:
        return 1.0
    k = min(k_less, k_more)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n)


def paired(ps, a_part, b_part, agg_a, agg_b=None):
    """cost(a) - cost(b) per seed; positive = b cheaper for the attacker."""
    agg_b = agg_b or agg_a
    A = ps[(ps.partition == a_part) & (ps.aggregator == agg_a)].set_index("seed").cost_any.astype(float).clip(upper=CENS)
    B = ps[(ps.partition == b_part) & (ps.aggregator == agg_b)].set_index("seed").cost_any.astype(float).clip(upper=CENS)
    idx = A.index.intersection(B.index)
    d = (A[idx] - B[idx]).to_numpy()
    return dict(n=len(d), mean=d.mean() if len(d) else float("nan"), pos=int((d > 0).sum()),
                zero=int((d == 0).sum()), neg=int((d < 0).sum()), p=sign_p(int((d > 0).sum()), int((d < 0).sum())))


def winners(res_csv, crit, floor=0.8, drop=0.10):
    r = pd.read_csv(res_csv)
    r = r[r.malicious > 0].copy()
    r["bd"] = (r.attack_recall + 1 - r.false_alarm) / 2
    det = r.attack_recall < floor if crit == "recall" else r.bd < r.base_bd - drop
    r["broke"] = det | (r.macro_f1 < r.base_f1 - drop)
    out = {}
    for (p, a), g in r.groupby(["partition", "aggregator"]):
        c, n = Counter(), 0
        for s, gs in g.groupby("seed"):
            b = gs[gs.broke]
            if b.empty:
                continue
            n += 1
            at = b[b.malicious == b.malicious.min()]
            for st in set(at.strategy):
                c[st] += 1
        out[(p, a)] = (c, n)
    return out


def win_str(w, p, a):
    if (p, a) not in w:
        return "–"
    c, n = w[(p, a)]
    srt = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))      # deterministic: count, then name
    keep = srt[:3]
    while len(keep) < len(srt) and srt[len(keep)][1] == keep[-1][1]:
        keep.append(srt[len(keep)])                                # never cut a tie
    items = [f"{k} {v}" for k, v in keep]
    return ", ".join(items) + f" (of {n})" if items else "none broke"


def bsl(path_or_df):
    return pd.read_csv(path_or_df) if isinstance(path_or_df, str) else path_or_df


# ===================================================================================================
# Scientific Reports version. Header (imports + data helpers) is copied from build_paper.py lines 4-105.
# Builds paper/FL_IIoT_Attack_Cost_SciRep.docx and paper/FL_IIoT_Attack_Cost_SciRep_Supplementary.docx
# ===================================================================================================
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.chdir(ROOT)
stats = json.load(open("paper/data_stats.json"))

# ------------------------------------------------------------------ references (Nature style)
REFS = {
    "mcmahan": "McMahan, B., Moore, E., Ramage, D., Hampson, S. & Agüera y Arcas, B. Communication-efficient learning of deep networks from decentralized data. In Proc. 20th International Conference on Artificial Intelligence and Statistics (AISTATS) 1273–1282 (2017).",
    "bhagoji": "Bhagoji, A. N., Chakraborty, S., Mittal, P. & Calo, S. Analyzing federated learning through an adversarial lens. In Proc. 36th International Conference on Machine Learning (ICML) 634–643 (2019).",
    "fang": "Fang, M., Cao, X., Jia, J. & Gong, N. Z. Local model poisoning attacks to Byzantine-robust federated learning. In Proc. 29th USENIX Security Symposium (2020).",
    "tolpegin": "Tolpegin, V., Truex, S., Gursoy, M. E. & Liu, L. Data poisoning attacks against federated learning systems. In Computer Security – ESORICS 2020, Lecture Notes in Computer Science vol. 12308 (Springer, 2020).",
    "yin": "Yin, D., Chen, Y., Kannan, R. & Bartlett, P. Byzantine-robust distributed learning: towards optimal statistical rates. In Proc. 35th International Conference on Machine Learning (ICML) 5650–5659 (2018).",
    "blanchard": "Blanchard, P., El Mhamdi, E. M., Guerraoui, R. & Stainer, J. Machine learning with adversaries: Byzantine tolerant gradient descent. In Advances in Neural Information Processing Systems 30 (NeurIPS) (2017).",
    "fltrust": "Cao, X., Fang, M., Liu, J. & Gong, N. Z. FLTrust: Byzantine-robust federated learning via trust bootstrapping. In Proc. Network and Distributed System Security Symposium (NDSS) (2021).",
    "baruch": "Baruch, G., Baruch, M. & Goldberg, Y. A little is enough: circumventing defenses for distributed learning. In Advances in Neural Information Processing Systems 32 (NeurIPS) (2019).",
    "shejwalkar": "Shejwalkar, V., Houmansadr, A., Kairouz, P. & Ramage, D. Back to the drawing board: a critical evaluation of poisoning attacks on production federated learning. In Proc. 2022 IEEE Symposium on Security and Privacy (SP) 1354–1371 (2022).",
    "hsu": "Hsu, T.-M. H., Qi, H. & Brown, M. Measuring the effects of non-identical data distribution for federated visual classification. Preprint at https://arxiv.org/abs/1909.06335 (2019).",
    "bucketing": "Karimireddy, S. P., He, L. & Jaggi, M. Byzantine-robust learning on heterogeneous datasets via bucketing. In Proc. 10th International Conference on Learning Representations (ICLR) (2022).",
    "cclip": "Karimireddy, S. P., He, L. & Jaggi, M. Learning from history for Byzantine robust optimization. In Proc. 38th International Conference on Machine Learning (ICML) 5311–5319 (2021).",
    "mixing": "Allouah, Y. et al. Fixing by mixing: a recipe for optimal Byzantine ML under heterogeneity. In Proc. 26th International Conference on Artificial Intelligence and Statistics (AISTATS) 1232–1300 (2023).",
    "allouah23": "Allouah, Y., Guerraoui, R., Gupta, N., Pinot, R. & Rizk, G. Robust distributed learning: tight error bounds and breakdown point under data heterogeneity. In Advances in Neural Information Processing Systems 36 (NeurIPS) (2023).",
    "boba": "Bao, W., Wu, J. & He, J. BOBA: Byzantine-robust federated learning with label skewness. In Proc. 27th International Conference on Artificial Intelligence and Statistics (AISTATS) 892–900 (2024).",
    "foundationfl": "Fang, M. et al. Do we really need to design new Byzantine-robust aggregation rules? In Proc. Network and Distributed System Security Symposium (NDSS) (2025).",
    "fltg": "Wen, Y., Ai, L., Liu, G., Li, C. & Wei, J. FLTG: Byzantine-robust federated learning via angle-based defense and non-IID-aware weighting. Preprint at https://arxiv.org/abs/2505.12851 (2025).",
    "learnw": "Parsa, J., Daghestani, A. H., Teixeira, A. M. H. & Johansson, M. Byzantine-robust federated learning with learnable aggregation weights. In Proc. 14th International Conference on Learning Representations (ICLR) (2026).",
    "byzfl": "González, M. et al. ByzFL: research framework for robust federated learning. Preprint at https://arxiv.org/abs/2505.24802 (2025).",
    "agat": "Sanjalawe, Y. et al. Adaptive graph attention-based federated learning for IoT intrusion detection: mitigating poisoning attacks. PeerJ Comput. Sci. 11, e3281 (2025).",
    "gad": "Gad, E., Fadlullah, Z. M. & Fouda, M. M. A robust federated learning approach for combating attacks against IoT systems under non-IID challenges. In Proc. 2024 International Conference on Smart Applications, Communications and Networking (SmartNets) 1–6 (IEEE, 2024).",
    "diot": "Nguyen, T. D. et al. DÏoT: a federated self-learning anomaly detection system for IoT. In Proc. 39th IEEE International Conference on Distributed Computing Systems (ICDCS) 756–767 (2019).",
    "rahman": "Rahman, S. A., Tout, H., Talhi, C. & Mourad, A. Internet of Things intrusion detection: centralized, on-device, or federated learning? IEEE Netw. 34, 310–317 (2020).",
    "mothukuri": "Mothukuri, V. et al. Federated-learning-based anomaly detection for IoT security attacks. IEEE Internet Things J. 9, 2545–2554 (2022).",
    "friha": "Friha, O. et al. FELIDS: federated learning-based intrusion detection system for agricultural Internet of Things. J. Parallel Distrib. Comput. 165, 17–31 (2022).",
    "campos": "Campos, E. M. et al. Evaluating federated learning for intrusion detection in Internet of Things: review and challenges. Comput. Netw. 203, 108661 (2022).",
    "agrawal": "Agrawal, S. et al. Federated learning for intrusion detection system: concepts, challenges and future directions. Comput. Commun. 195, 346–361 (2022).",
    "nguyenpois": "Nguyen, T. D., Rieger, P., Miettinen, M. & Sadeghi, A.-R. Poisoning attacks on federated learning-based IoT intrusion detection system. In Proc. Workshop on Decentralized IoT Systems and Security (DISS), NDSS Symposium (2020).",
    "secfed": "Zhang, Z., Zhang, Y., Guo, D., Yao, L. & Li, Z. SecFedNIDS: robust defense for poisoning attack against federated learning-based network intrusion detection system. Future Gener. Comput. Syst. 134, 154–169 (2022).",
    "thein": "Thein, T. T., Shiraishi, Y. & Morii, M. Personalized federated learning-based intrusion detection system: poisoning attack and defense. Future Gener. Comput. Syst. 153, 182–192 (2024).",
    "bagdasaryan": "Bagdasaryan, E., Veit, A., Hua, Y., Estrin, D. & Shmatikov, V. How to backdoor federated learning. In Proc. 23rd International Conference on Artificial Intelligence and Statistics (AISTATS) 2938–2948 (2020).",
    "bulyan": "El Mhamdi, E. M., Guerraoui, R. & Rouault, S. The hidden vulnerability of distributed learning in Byzantium. In Proc. 35th International Conference on Machine Learning (ICML) 3521–3530 (2018).",
    "rfa": "Pillutla, K., Kakade, S. M. & Harchaoui, Z. Robust aggregation for federated learning. IEEE Trans. Signal Process. 70, 1142–1154 (2022).",
    "foolsgold": "Fung, C., Yoon, C. J. M. & Beschastnikh, I. The limitations of federated learning in sybil settings. In Proc. 23rd International Symposium on Research in Attacks, Intrusions and Defenses (RAID) (2020).",
    "flame": "Nguyen, T. D. et al. FLAME: taming backdoors in federated learning. In Proc. 31st USENIX Security Symposium (2022).",
    "manip": "Shejwalkar, V. & Houmansadr, A. Manipulating the Byzantine: optimizing model poisoning attacks and defenses for federated learning. In Proc. Network and Distributed System Security Symposium (NDSS) (2021).",
    "zhaonon": "Zhao, Y. et al. Federated learning with non-IID data. Preprint at https://arxiv.org/abs/1806.00582 (2018).",
    "fedprox": "Li, T. et al. Federated optimization in heterogeneous networks. In Proc. Machine Learning and Systems (MLSys) 2, 429–450 (2020).",
    "kairouz": "Kairouz, P. et al. Advances and open problems in federated learning. Found. Trends Mach. Learn. 14, 1–210 (2021).",
    "edge": "Ferrag, M. A., Friha, O., Hamouda, D., Maglaras, L. & Janicke, H. Edge-IIoTset: a new comprehensive realistic cyber security dataset of IoT and IIoT applications for centralized and federated learning. IEEE Access 10, 40281–40306 (2022).",
    "cic": "Neto, E. C. P. et al. CICIoT2023: a real-time dataset and benchmark for large-scale attacks in IoT environment. Sensors 23, 5941 (2023).",
    "sun": "Sun, Z., Kairouz, P., Suresh, A. T. & McMahan, H. B. Can you really backdoor federated learning? Preprint at https://arxiv.org/abs/1911.07963 (2019).",
    "adam": "Kingma, D. P. & Ba, J. Adam: a method for stochastic optimization. In Proc. 3rd International Conference on Learning Representations (ICLR) (2015).",
}
CITED = []


def cite_nums(keys):
    nums = []
    for k in keys:
        if k not in CITED:
            CITED.append(k)
        nums.append(CITED.index(k) + 1)
    nums = sorted(set(nums)); out = []; i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ",".join(str(n) for n in nums[i:j + 1]))
        i = j + 1
    return ",".join(out)


TOK = re.compile(r"(\*\*.+?\*\*|\[@[^\]]+\])")


def add_runs(p, text, bold=False, italic=False, size=None):
    for t in TOK.split(text):
        if not t:
            continue
        if t.startswith("**"):
            r = p.add_run(t[2:-2]); r.bold = True
        elif t.startswith("[@"):
            r = p.add_run(cite_nums([k.strip() for k in t[2:-1].split(",")])); r.font.superscript = True; r.bold = bold
        else:
            r = p.add_run(t); r.bold = bold
        r.italic = italic
        if size:
            r.font.size = Pt(size)


# ------------------------------------------------------------------ docx helpers
doc = None


def new_doc():
    global doc
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.5)
    sec.top_margin = sec.bottom_margin = Cm(2.5)
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"; st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.5
    for name, size in [("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 11)]:
        h = doc.styles[name]
        h.font.name = "Times New Roman"; h.font.size = Pt(size); h.font.bold = True; h.font.italic = False
        h.font.color.rgb = RGBColor(0, 0, 0)
        h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        h.paragraph_format.space_before = Pt(12 if name == "Heading 1" else 8)
        h.paragraph_format.space_after = Pt(4); h.paragraph_format.keep_with_next = True
    # page + line numbers (reviewers expect line numbers)
    sectPr = sec._sectPr
    ln = OxmlElement("w:lnNumType"); ln.set(qn("w:countBy"), "1"); ln.set(qn("w:restart"), "continuous"); sectPr.append(ln)
    p = sec.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    for tag, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
        if tag:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt
        r._r.append(e)
    r.font.size = Pt(9)


def P(text="", bold=False, italic=False, align="j", size=None, after=None, keep=False, spacing=None):
    p = doc.add_paragraph()
    add_runs(p, text, bold, italic, size)
    if align == "c":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "j":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    if spacing is not None:
        p.paragraph_format.line_spacing = spacing
    if keep:
        p.paragraph_format.keep_with_next = True
    return p


def H(text, lvl=1):
    return doc.add_heading(text, level=lvl)


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color)
    tcPr.append(sh)


def borders(t):
    b = OxmlElement("w:tblBorders")
    for edge, sz in [("top", 8), ("bottom", 8), ("insideH", 2)]:
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz))
        e.set(qn("w:space"), "0"); e.set(qn("w:color"), "808080" if edge == "insideH" else "000000"); b.append(e)
    t._tbl.tblPr.append(b)


def caption(label, text):
    p = doc.add_paragraph()
    r = p.add_run(f"{label}. "); r.bold = True; r.font.size = Pt(9.5)
    add_runs(p, text, size=9.5)
    p.paragraph_format.space_after = Pt(4); p.paragraph_format.line_spacing = 1.0
    if label.startswith(("Table", "Supplementary Table")):
        p.paragraph_format.keep_with_next = True


def table(header, rows, widths=None, size=8.5):
    t = doc.add_table(rows=1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    borders(t)
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
        shade(c, "E7E6E6")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.line_spacing = 1.0
    for ri, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr(); cs = OxmlElement("w:cantSplit"); trPr.append(cs)
        if ri < len(t.rows) - 1:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.keep_with_next = True
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(path, width_cm, label, cap):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Cm(width_cm))
    p.paragraph_format.keep_with_next = True; p.paragraph_format.space_after = Pt(2); p.paragraph_format.line_spacing = 1.0
    caption(label, cap)


# ------------------------------------------------------------------ load all results
E_ps = pd.read_csv("adaptive_out/adaptive_cost_per_seed.csv")
C_ps = pd.read_csv("cic_adaptive/adaptive_cost_per_seed.csv")
CD_ps = pd.read_csv("cic_defense_partial/adaptive_cost_per_seed.csv")
CC_ps = pd.read_csv("cic_cos_partial/adaptive_cost_per_seed.csv")
CC_ci = pd.read_csv("cic_cos_partial/adaptive_cost_bootstrap_ci.csv")
n_runs = {k: len(pd.read_csv(f"{k}/adaptive_results.csv")) for k in
          ["adaptive_out", "defense_out", "cos_out", "cic_adaptive", "cic_defense", "cic_cos", "cic_hetdef"]}
n_runs["static"] = len(pd.read_csv("poc_full2/fl_results.csv"))
_nr = lambda ks: sum(len(pd.read_csv(f"{k}/adaptive_results.csv")) for k in ks)
n_runs["qm_iid_edge"] = _nr([f"qm_iid_r{r}_edge" for r in (1, 2, 3, 5)])
n_runs["qm_iid_cic"] = _nr([f"qm_iid_r{r}_cic" for r in (1, 2, 3, 5)])
n_runs["r60_edge"] = _nr(["qm_dir01_r60_edge"]); n_runs["r60_cic"] = _nr(["qm_dir01_r60_cic"]); n_runs["k20"] = _nr(["k20_cic"])
n_runs["boba_edge"] = _nr(["boba_edge"]); n_runs["boba_cic"] = _nr(["boba_cic"]); n_runs["boba_k20"] = _nr(["boba_k20_edge"])
n_runs["curves"] = sum(pd.read_csv(f"{k}/curve.csv").groupby(["seed", "partition", "aggregator"]).ngroups for k in ("curve_edge", "curve_cic"))
cd_seeds = int(CD_ps.groupby(["partition", "aggregator"]).seed.nunique().min())
cc_seeds = int(CC_ps.groupby(["partition", "aggregator"]).seed.nunique().min())

pr = {}
for ds, ps in [("E", E_ps), ("C", C_ps)]:
    for a in ["median", "trimmed"]:
        for q in ["dir0.5", "dir0.1"]:
            pr[(ds, a, q)] = paired(ps, "iid", q, a)
W_E = winners("adaptive_out/adaptive_results.csv", "recall")
W_C = winners("cic_adaptive/adaptive_results.csv", "bd")
W_CD = winners("cic_defense_partial/adaptive_results.csv", "bd")
W_CC = winners("cic_cos_partial/adaptive_results.csv", "bd")
HD_ps = pd.read_csv("cic_hetdef/adaptive_cost_per_seed.csv")
HD_ci = pd.read_csv("cic_hetdef/adaptive_cost_bootstrap_ci.csv")
W_HD = winners("cic_hetdef/adaptive_results.csv", "bd")
_a = HD_ps[(HD_ps.aggregator == "cclip") & (HD_ps.partition == "iid")].set_index("seed").cost_any
_b = HD_ps[(HD_ps.aggregator == "cclip") & (HD_ps.partition == "dir0.1")].set_index("seed").cost_any
HD_CC_CHEAP, HD_CC_N = int((_a - _b > 0).sum()), len(_a.index.intersection(_b.index))


TS_C = pd.read_csv("analysis/threshold_sensitivity/cost_by_threshold.csv")
TS_P = pd.read_csv("analysis/threshold_sensitivity/paired_by_threshold.csv")
_p01 = TS_P[TS_P.comparison == "iid vs dir0.1"]
TS_MIN_CHEAP, TS_MAX_COST, TS_MAX_P = int(_p01.cheaper.min()), int(_p01.costlier.max()), _p01.p.max()


RV = "analysis/revision2"
_E, _C = "Edge-IIoTset", "CIC-IoT2023"
MQ = pd.read_csv(f"{RV}/matched_quality.csv")
MP = pd.read_csv(f"{RV}/matched_paired.csv")
CV = pd.read_csv(f"{RV}/curves.csv")
LP = pd.read_csv(f"{RV}/longer_paired.csv") if os.path.getsize(f"{RV}/longer_paired.csv") > 2 else pd.DataFrame()
DSN = {"edge": "Edge-IIoTset", "cic": "CIC-IoT2023"}
R3 = "analysis/revision3"
BC = pd.read_csv(f"{R3}/boba_cost.csv")
BP = pd.read_csv(f"{R3}/boba_paired.csv")
BS = pd.read_csv(f"{R3}/bobasrv_clean.csv")


def bc(ds, K, p):
    return BC[(BC.dataset == ds) & (BC.K == K) & (BC.partition == p)].iloc[0]


def bp(ds, K, cmp):
    return BP[(BP.dataset == ds) & (BP.K == K) & (BP.comparison == cmp)].iloc[0]


def bsf(ds):
    v = BS[BS.dataset == ds].clean_f1.str.split(" ").str[0].astype(float)
    return f"{v.min():.2f}–{v.max():.2f}"


def pfmt(p):
    return f"{p:.4f}".rstrip("0")


def bf1(ds, K, p):
    return float(str(bc(ds, K, p).clean_f1).split(" ")[0])
K20 = pd.read_csv(f"{RV}/k20.csv")
K20P = pd.read_csv(f"{RV}/k20_paired.csv")


def k20(part, agg):
    return K20[(K20.partition == part) & (K20.aggregator == agg)].iloc[0]


def k20p(agg):
    return K20P[K20P.aggregator == agg].iloc[0]


def _lp(ds, agg, kind):
    v = LP[(LP.dataset == ds) & (LP.aggregator == agg) & LP.comparison.str.startswith(kind)]
    return v.iloc[0]


def _c(x):
    return str(x).split(" ")[0]


_cfa = pd.read_csv("curve_cic/curve.csv")
_cfa = _cfa[(_cfa.partition == "dir0.1") & _cfa["round"].isin([30, 100])].groupby(["aggregator", "round"]).false_alarm.mean()
FA_TEXT = ("On CIC-IoT2023 under Dirichlet(0.1) the clean false-alarm rate does not fall with longer training "
           f"({_cfa.xs(30, level='round').min():.2f}–{_cfa.xs(30, level='round').max():.2f} after 30 rounds and "
           f"{_cfa.xs(100, level='round').min():.2f}–{_cfa.xs(100, level='round').max():.2f} after 100 rounds; 3 seeds, range over the median and trimmed mean).")
LONGER_TEXT = ""
if len(LP):
    _same = {(d, a): _lp(d, a, "Dir(0.1), 30") for d in [_E, _C] for a in ["median", "trimmed"]}
    _vsi = {(d, a): _lp(d, a, "IID, 30") for d in [_E, _C] for a in ["median", "trimmed"]}
    LONGER_TEXT = (
        "Training the Dirichlet(0.1) federations for 60 rounds instead of 30 raised their clean macro-F1 only slightly "
        f"(median rule: {_same[(_E, 'median')].ref_clean_f1:.2f} → {_same[(_E, 'median')].long_clean_f1:.2f} on Edge-IIoTset, "
        f"{_same[(_C, 'median')].ref_clean_f1:.2f} → {_same[(_C, 'median')].long_clean_f1:.2f} on CIC-IoT2023) and changed the attack "
        "cost little. On Edge-IIoTset the cost was unchanged in "
        + ("every seed for both rules" if all(_same[(_E, a)].equal == _same[(_E, a)].n for a in ["median", "trimmed"]) else "most seeds") +
        f"; on CIC-IoT2023 the median cost over seeds rose slightly (median rule {_c(_same[(_C, 'median')].ref_cost)} → "
        f"{_c(_same[(_C, 'median')].long_cost)}, trimmed mean {_c(_same[(_C, 'trimmed')].ref_cost)} → {_c(_same[(_C, 'trimmed')].long_cost)} clients; "
        f"higher in {int(_same[(_C, 'median')].long_costlier)} and {int(_same[(_C, 'trimmed')].long_costlier)} of 10 seeds, lower in "
        f"{int(_same[(_C, 'median')].long_cheaper)} and {int(_same[(_C, 'trimmed')].long_cheaper)}, "
        f"p = {_same[(_C, 'median')].p:.3f} and {_same[(_C, 'trimmed')].p:.4f}). "
        "After 60 rounds Dirichlet(0.1) remained cheaper than IID federations trained for 30 rounds in every seed, for both rules and on both "
        f"datasets ({int(_vsi[(_C, 'median')].long_cheaper)} of 10 seeds on CIC-IoT2023, p = {_vsi[(_C, 'median')].p:.3f}; "
        f"{int(_vsi[(_E, 'median')].long_cheaper)} of 5 on Edge-IIoTset, p = {_vsi[(_E, 'median')].p:.4f}, the smallest value possible "
        "with five seeds; Supplementary Table S12).")


def mq_row(ds, setting, agg):
    v = MQ[(MQ.dataset == ds) & (MQ.setting == setting) & (MQ.aggregator == agg)]
    return v.iloc[0] if len(v) else None


_iid_short = MQ[MQ.setting.str.match(r"IID, [1235] rounds")]
IIDS_MED_COSTS = sorted(set(_iid_short[_iid_short.aggregator == "median"].cost))
IIDS_F1_LO, IIDS_F1_HI = _iid_short.clean_f1_mean.min(), _iid_short.clean_f1_mean.max()
MPM = MP[MP.closest_in_f1]


def mp_row(ds, agg):
    v = MPM[(MPM.dataset == ds) & (MPM.aggregator == agg)]
    return v.iloc[0] if len(v) else None


def cv_f1(ds, part, rnd):
    v = CV[(CV.dataset == ds) & (CV.partition == part) & (CV["round"] == rnd)]
    return v.f1_mean.mean()


MECH_B = pd.read_csv("analysis/mechanism/dispersion_by_partition.csv")
MECH_C = pd.read_csv("analysis/mechanism/correlation.csv")
_rs = MECH_C[MECH_C.metric == "rel_spread_last10"]
MECH_RHO_LO, MECH_RHO_HI, MECH_PMAX = _rs.spearman.min(), _rs.spearman.max(), _rs.perm_p.max()


def pceil(x):
    """upper bound of x rounded up to two significant digits, as text"""
    import math
    e = math.floor(math.log10(x)) - 1
    v = math.ceil(x / 10 ** e - 1e-9) * 10 ** e
    return f"{v:.{max(0, -e)}f}"


def pp(ds, a, q="dir0.1"):
    r = pr[(ds, a, q)]
    return f"{r['pos']} of {r['n']}"


all01 = all(pr[(d, a, "dir0.1")]["pos"] == pr[(d, a, "dir0.1")]["n"] for d in "EC" for a in ["median", "trimmed"])
n01 = pr[("E", "median", "dir0.1")]["n"]
TITLE = "Client Heterogeneity Lowers the Attack Cost of Byzantine-Robust Federated Intrusion Detection"
ABSTRACT = (
    "Federated learning lets Industrial IoT sites train a shared intrusion detector without pooling their traffic, but compromised "
    "sites can poison the shared model. This study asks how many of ten participating clients an attacker must control before the "
    "detector fails. This attack cost is measured on Edge-IIoTset and CIC-IoT2023 for FedAvg, coordinate-wise median, trimmed mean and "
    "several defences, under IID and Dirichlet label-skewed partitions. An adaptive, colluding white-box attacker breaks FedAvg with one "
    "client, and the cost of the median and trimmed mean falls from five and four clients under IID data to about two under strongly "
    "label-skewed data, "
    + (f"in all {n01} paired seeds on both datasets, also at matched model quality for the median and with twenty clients on CIC-IoT2023. " if all01 else "in most paired seeds on both datasets. ") +
    f"BOBA, a defence designed for label skew, narrows but does not close this gap on Edge-IIoTset "
    f"({bc(_E, 10, 'iid').cost_median:g} against {bc(_E, 10, 'dir0.1').cost_median:g} clients of 10, "
    f"{bc(_E, 20, 'iid').cost_median:g} against {bc(_E, 20, 'dir0.1').cost_median:g} of 20) and has a weaker clean detector under skew. "
    "Whether the cost falls steadily with the degree of skew is not established. These measurements concern small, fully participating "
    "federations with one compact model; within that scope, robustness measured on IID data overstates the protection available to "
    "federated intrusion detection.")

# =================================================================================== MAIN MANUSCRIPT
new_doc()
P(TITLE, bold=True, align="c", size=16, after=8, spacing=1.15)
P("Hassan I. Ahmed*", align="c", after=2)
P("Cybersecurity and Privacy Research Lab, Informatics Research Department, Electronics Research Institute, Cairo, Egypt. "
  "*email: hassanibrsayed@eri.sci.eg",
  align="c", size=10, italic=True, after=10)

H("Abstract", 1)
P(ABSTRACT)

# ------------------------------------------------------------------ INTRODUCTION
H("Introduction", 1)
P("Industrial IoT deployments produce network traffic that operators are reluctant to share, which makes federated learning (FL) "
  "attractive for training intrusion detection systems (IDS): each site trains locally and a server aggregates model updates[@mcmahan]. "
  "Federated IDS have been built for smart-home, IoT and agricultural networks[@diot,rahman,mothukuri,friha], and recent reviews map "
  "the design space[@campos,agrawal]. The price is a new attack surface. A compromised site, or a malicious participant, can submit "
  "crafted updates and steer the shared model[@bhagoji,fang,tolpegin,bagdasaryan], and poisoning has already been demonstrated "
  "against federated IDS, for example to make attack traffic look normal[@nguyenpois,secfed,thein]. A large literature proposes "
  "Byzantine-robust aggregation rules, such as coordinate-wise median and trimmed mean[@yin], Krum[@blanchard], Bulyan[@bulyan] and "
  "the geometric median[@rfa], and trust-, similarity- or clustering-based filters[@fltrust,foolsgold,flame], and evaluates them by "
  "accuracy under attack.")
P("Two features of that literature limit its usefulness to an IDS operator. First, results are usually reported as accuracy at a "
  "fixed attacker fraction, not as the resource the attacker needs. An operator who knows that two of ten partners are poorly secured "
  "wants to know whether that is enough. Second, evidence is often collected on IID partitions or with non-adaptive attacks, although "
  "real sites see very different traffic mixes and robust rules are known to be fragile against attackers that adapt to "
  "them[@baruch,fang,manip,shejwalkar]. Intrusion detection also raises a metric problem: with imbalanced classes, accuracy hides the failure "
  "that matters, namely attack traffic labelled normal.")
P("Heterogeneous (non-IID) client data are a defining difficulty of federated learning even without an attacker[@zhaonon,fedprox,kairouz], "
  "and are usually simulated with Dirichlet label-skew partitions[@hsu]. Theoretical work has shown "
  "that heterogeneity weakens the guarantees of robust aggregators, because it widens the natural spread of honest updates that these "
  "rules use to separate outliers, and has proposed remedies such as bucketing[@bucketing], centred clipping[@cclip] and nearest-neighbour "
  "mixing[@mixing]; under heterogeneity the breakdown point of robust learning falls below the classical one half[@allouah23]. "
  "Recent defences address label skew directly (BOBA[@boba]), strengthen the median and trimmed mean with server-generated "
  "updates (FoundationFL[@foundationfl]) or reweight clients to tolerate non-IID data[@fltg,learnw], and benchmark frameworks now "
  "include heterogeneous settings[@byzfl]. In intrusion detection, recent work proposes poisoning-resistant federated detectors[@agat] "
  "and compares federated training methods for IoT attack detection under non-IID data[@gad]. A related study by the author (H. I. Ahmed, manuscript under review) applied the same attack-cost view to "
  "false data injection in perioperative patient monitoring, where redundancy between independent devices plays the role that the "
  "aggregation rule plays here. The present study differs in two ways: the adversary is a colluding white-box attacker that "
  "poisons model updates and observes every honest update, rather than an injector of falsified sensor readings; and its central "
  "question, how client heterogeneity changes the cost of robust aggregation, has no counterpart in that setting. "
  "What is missing for intrusion detection is an empirical, operator-level number: how many compromised sites does it "
  "take, and how much does heterogeneity change that number?")
P("With a fixed number of clients K, the attack cost m is equivalent to a malicious fraction m/K, so it is not a new robustness "
  "measure; it is the empirical breakdown fraction of a complete training pipeline, reported per seed. Its value lies in how it is "
  "measured: against an adaptive attacker that picks the cheapest of several update-crafting strategies, on paired seeds that share "
  "the partition and the malicious clients, with censoring and bootstrap intervals, and with both a macro-F1 and a detection "
  "criterion. This makes three comparisons possible that accuracy at a fixed fraction does not support directly: IID against "
  "non-IID data at matched clean model quality, static against adaptive attacks under one failure criterion, and defences "
  "against each other on the same federations. The theoretical result that heterogeneity lowers the breakdown point[@allouah23] is "
  "thus complemented by measured values for federated intrusion detection, a measurement of the mechanism, and a test of defences "
  "built for heterogeneous clients.")
P("The **empirical attack cost** is therefore measured: the smallest number of malicious clients, out of ten (twenty in one experiment), at which the global "
  "model degrades beyond a stated threshold; because the attacker searches a fixed set of strategies, the measured cost is an upper "
  "bound on what an optimal attacker needs. The questions examined are how this cost for FedAvg, median and trimmed mean depends on how the data are "
  "distributed (IID versus Dirichlet non-IID); how much cheaper the attack becomes when the attacker adapts to the aggregator instead of "
  "following a fixed poisoning recipe; whether defences, from simple norm clipping and cosine filtering to centred clipping and "
  "bucketing designed for heterogeneous clients and BOBA designed for label skew, restore the cost against that adaptive attacker; and whether the answers hold on a second, structurally different dataset. "
  "Edge-IIoTset[@edge] and CIC-IoT2023[@cic] are studied with a temporal train/test split, every cost is reported with its spread "
  "over seeds and a bootstrap confidence interval, and all scripts and per-run results are released.")

# ------------------------------------------------------------------ RESULTS
H("Results", 1)
P("The main findings are as follows. A colluding adaptive attacker breaks FedAvg with one client of ten in every setting. Against "
  "the coordinate-wise median and trimmed mean it needs 5 and 4 clients under IID data but about 2 under strongly non-IID data, a drop "
  "seen in every paired seed on both datasets. For the median the drop remains when the IID models are trained so briefly that their "
  "clean quality matches or falls below that of the non-IID models; for the trimmed mean part of it is due to model quality. The "
  "tested defences, including centred clipping and bucketing designed for heterogeneous clients, do not restore the IID-level cost "
  "under non-IID data, and BOBA, designed for label skew, narrows the drop on Edge-IIoTset but does not remove it. The contrast between IID and strongly non-IID data persists after twice as many training rounds and in a federation of 20 clients. The subsections below give the evidence and its scope.")
H("Study design in brief", 2)
P("A server coordinates K = 10 clients for 30 rounds with full participation; m of the clients (m = 0, …, 5) are malicious (K = 20 and m up to 10 in one experiment). The global "
  "model is a small multilayer perceptron. Clients are partitioned IID or with Dirichlet(α) label skew, α = 0.5 or α = 0.1 (smaller α "
  "means stronger heterogeneity). Static attackers flip labels or flip the sign of their update; the adaptive attacker is white-box and "
  "colluding, observes the honest updates in every round and crafts a common malicious update with one of several strategies (Table 1). "
  "A configuration is **broken** when its macro-F1 drops by more than 0.10 relative to the clean model with the same seed, or when its "
  "detection of attacks fails (attack recall below 0.8 on Edge-IIoTset; balanced detection down by more than 0.10 on CIC-IoT2023). The "
  "**attack cost** is the smallest m that breaks the configuration; “>5” means it survived five malicious clients. Full details are given "
  "in Methods.")

H("Clean federated models", 2)
sr = pd.read_csv("poc_full2/fl_results.csv")
eb = pd.concat([sr[(sr.attack == "labelflip") & (sr.malicious == 0)][["seed", "partition", "aggregator", "macro_f1", "attack_recall", "false_alarm"]],
                pd.read_csv("adaptive_out/adaptive_baselines.csv").reindex(columns=["seed", "partition", "aggregator", "macro_f1", "attack_recall", "false_alarm"])])
cb = pd.read_csv("cic_adaptive/adaptive_baselines.csv")[["seed", "partition", "aggregator", "macro_f1", "attack_recall", "false_alarm"]]
n_fa = eb.dropna(subset=["false_alarm"]).seed.nunique()


def bl_cell(df, p, a, col):
    v = df[(df.partition == p) & (df.aggregator == a)][col].dropna()
    return f"{v.mean():.3f} ± {v.std():.3f}" if len(v) > 1 else "–"


rows = []
for p in PARTS:
    for a in AGGS:
        rows.append([PLAB[p], ALAB[a], bl_cell(eb, p, a, "macro_f1"), bl_cell(eb, p, a, "attack_recall"), bl_cell(eb, p, a, "false_alarm"),
                     bl_cell(cb, p, a, "macro_f1"), bl_cell(cb, p, a, "attack_recall"), bl_cell(cb, p, a, "false_alarm")])
caption("Table 2", f"**Clean (m = 0) federated models.** Mean ± s.d. over seeds: Edge-IIoTset macro-F1 and recall over {eb.seed.nunique()} seeds, "
        f"Edge-IIoTset false alarm over {n_fa} seeds (the clean false-alarm rate was not logged for the remaining seeds); CIC-IoT2023 over "
        f"{cb.seed.nunique()} seeds. False alarm = share of Normal test rows classified as an attack. Centralised reference (same network, same "
        "number of epochs, one seed): Edge-IIoTset macro-F1 0.783, recall 1.000, false alarm 0.006; CIC-IoT2023 macro-F1 0.547, recall 0.969, "
        "false alarm 0.430.")
table(["Partition", "Aggregator", "Edge F1", "Edge recall", "Edge FA", "CIC F1", "CIC recall", "CIC FA"], rows,
      widths=[1.8, 2.2, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], size=8)
P("On Edge-IIoTset, federated training costs 11 points of macro-F1 under IID data and 15 to 30 points under Dirichlet partitions "
  "relative to the centralised reference (0.783). Attack recall is 1.000 and the false-alarm rate about 0.002, except for one median-rule "
  "seed at Dir(0.1) whose clean model already raises false alarms on almost all Normal rows (Table 2). On CIC-IoT2023 the 34-class "
  "problem is much harder for this small network: the centralised macro-F1 is 0.547 and the clean false-alarm rate 0.43, because Normal "
  "is only 3% of the data and several attack classes overlap with it. The CIC-IoT2023 models are therefore weak detectors to begin with, "
  "which is why recall alone is not a usable failure criterion there, and at Dir(0.1) some clean models are close to collapsed "
  "(false alarm up to 1.0). CIC-IoT2023 is therefore treated as a qualitative replication.")

H("An adaptive attacker needs one client against FedAvg and two to five against robust rules", 2)
av = pd.read_csv("adaptive_out/adaptive_vs_static.csv")
_sb = pd.read_csv("poc_full2/fl_break_points_per_seed.csv")
_sb = _sb[_sb.attack == "labelflip"].copy()
_sb["any"] = _sb[["break_recall", "break_f1"]].apply(lambda r: min(float(r.iloc[0]), float(r.iloc[1])), axis=1)


def static_any(p, a):
    v = _sb[(_sb.partition == p) & (_sb.aggregator == a)]["any"].to_numpy(float)
    return f"{fmt(np.median(v))} [{fmt(v.min())}..{fmt(v.max())}]"


_pairs = []
for p_ in PARTS:
    for a_ in AGGS:
        s_ = _sb[(_sb.partition == p_) & (_sb.aggregator == a_)].set_index("seed")["any"]
        d_ = E_ps[(E_ps.partition == p_) & (E_ps.aggregator == a_)].set_index("seed").cost_any.astype(float).clip(upper=CENS)
        idx_ = s_.index.intersection(d_.index)
        _pairs += list((d_[idx_] <= s_[idx_]).to_numpy())
N_PAIR_LE, N_PAIR = int(sum(_pairs)), len(_pairs)
rows = []
for p in PARTS:
    for a in AGGS:
        r = av[(av.partition == p) & (av.aggregator == a)].iloc[0]
        rows.append([PLAB[p], ALAB[a], cost_str(E_ps, p, a), boot_ci(E_ps, p, a), static_any(p, a),
                     cost_str(C_ps, p, a), boot_ci(C_ps, p, a)])
caption("Table 3", "**Attack cost of the adaptive attacker.** Clients of 10 needed to break the model (either criterion); median [min..max] "
        f"over {E_ps.seed.nunique()} seeds with the 95% bootstrap confidence interval of the median. The static label-flip cost on Edge-IIoTset "
        "(5 seeds) is shown for comparison under the same failure criterion (macro-F1 drop or failed detection); the full static grid is in Supplementary "
        "Table S1.")
table(["Partition", "Aggregator", "Edge adaptive", "95% CI", "Edge static LF", "CIC adaptive", "95% CI"], rows,
      widths=[1.8, 2.3, 2.5, 2.0, 2.5, 2.5, 2.0], size=8.5)
figure("paper/fig_adaptive_cost.png", 15.5, "Figure 1",
       "**Attack cost of the adaptive attacker.** Median over 10 seeds with 95% bootstrap confidence interval of the median, "
       "(a) Edge-IIoTset and (b) CIC-IoT2023. Lower bars mean a cheaper attack.")
P("**FedAvg.** One malicious client is enough in every partition on both datasets (median cost 1; at most 3 in any seed). The attacker "
  "simply scales its update (boostK) so that a single client carries the weight of the whole federation; linear aggregation offers no "
  "resistance.")
P("**Median and trimmed mean.** Under IID data the attacker needs 5 clients for the median and 4 for the trimmed mean on both datasets, "
  "essentially a majority or near-majority. This matches the breakdown point of the median (half of the clients) and is one client "
  "above that of the 20% trimmed mean, which discards two updates from each side. Under Dirichlet(0.1) the median costs 2.5 "
  "clients on Edge-IIoTset and 2 on CIC-IoT2023, and the trimmed mean costs 2 on both (Table 3, Fig. 1). Figure 2 shows the share of seeds in "
  "which the model is already broken with at most m clients: under IID data the curves jump at 4 or 5 clients, under non-IID data they "
  "rise from 1–2 clients onwards.")
figure("paper/fig_f1_curves.png", 15.5, "Figure 2",
       "**Share of seeds in which the model is broken with at most m malicious clients.** Solid lines: Edge-IIoTset; dashed lines: CIC-IoT2023.")
P("**Adaptive versus static attacks.** With the same failure criterion for both attacks, the adaptive cost is at most the static "
  f"label-flip cost in {N_PAIR_LE} of {N_PAIR} paired seeds, and its median is strictly lower in 7 of 9 cells, including all FedAvg cells (static cost 5 under IID data and 3–5 under non-IID data; adaptive cost 1; Supplementary "
  "Table S1 and Supplementary Fig. S1). Under IID data the static label-flip attack already needs five or more clients against the median, "
  "and the adaptive attacker does not improve on that: the IID median is the most robust undefended configuration found. The static "
  "study also exposes a metric pitfall. The sign-flip attack never pushes attack recall below 0.8 with up to five clients, yet three "
  "clients break FedAvg under IID data by the macro-F1 criterion, and two under Dirichlet data; an evaluation based on recall alone would "
  "declare every rule safe against sign-flip. Both criteria are therefore used throughout. Krum collapses under non-IID data even without "
  "attack (clean macro-F1 0.18 at Dir(0.1)) and was not carried forward.")

H("Strong label skew lowers the cost of robust aggregation", 2)
rows = []
for ds, nm in [("E", "Edge-IIoTset"), ("C", "CIC-IoT2023")]:
    for a in ["median", "trimmed"]:
        for q in ["dir0.5", "dir0.1"]:
            r = pr[(ds, a, q)]
            rows.append([nm, ALAB[a], f"IID vs {PLAB[q]}", r["n"], f"{r['mean']:.1f}", f"{r['pos']} / {r['zero']} / {r['neg']}", f"{r['p']:.3g}"])
caption("Table 4", "**Paired comparison of attack cost, IID minus non-IID, per seed.** Same seed = same partition and same malicious clients. "
        "Cheaper / equal / costlier counts the seeds in which the non-IID cost is lower / equal / higher than the IID cost. Two-sided exact "
        "sign test, ties excluded; p-values are descriptive (no multiple-comparison correction).")
table(["Dataset", "Aggregator", "Comparison", "Seeds", "Mean diff.", "Cheaper / equal / costlier", "p"], rows,
      widths=[2.5, 2.4, 2.9, 1.3, 1.9, 3.6, 1.4], size=8.5)
P("Strong label skew makes the median and trimmed-mean rules cheaper to attack on both datasets (Table 4). On Edge-IIoTset, Dirichlet(0.1) "
  f"is cheaper than IID in {pp('E','median')} seeds for the median (mean difference {pr[('E','median','dir0.1')]['mean']:.1f} clients) "
  f"and in {pp('E','trimmed')} for the trimmed mean ({pr[('E','trimmed','dir0.1')]['mean']:.1f}); on CIC-IoT2023 the corresponding "
  f"counts are {pp('C','median')} ({pr[('C','median','dir0.1')]['mean']:.1f}) and {pp('C','trimmed')} "
  f"({pr[('C','trimmed','dir0.1')]['mean']:.1f}). Dirichlet(0.5) is intermediate, but the difference between Dirichlet(0.5) and "
  "Dirichlet(0.1) is not established: their bootstrap intervals overlap (Table 3).")
P("The IID versus Dirichlet(0.1) contrast does not depend on the thresholds that define a break (Supplementary Tables S8 and S9). "
  "With macro-F1 and balanced-detection drops of 0.05, 0.15 or 0.20 instead of 0.10, and with recall floors of 0.7 or 0.9 instead of "
  f"0.8, Dirichlet(0.1) remains cheaper than IID for both rules on both datasets in at least {TS_MIN_CHEAP} of 10 paired seeds and costlier "
  f"in at most {TS_MAX_COST} (sign test p ≤ {pceil(TS_MAX_P)}). Individual costs move by about one client across this range. The weaker "
  "Dirichlet(0.5) contrast is less stable on CIC-IoT2023 at loose thresholds, partly because runs that stopped early at the original "
  "thresholds leave some seeds unresolved there.")
H("The effect is not explained by weaker clean models", 2)
rows = []
for ds in [_E, _C]:
    for a in ["median", "trimmed"]:
        r_ = mp_row(ds, a)
        if r_ is None:
            continue
        i30 = mq_row(ds, "IID, 30 rounds", a)
        rows.append([ds, ALAB[a], f"{i30.clean_f1_mean:.3f}", i30.cost, r_.comparison.split(" vs ")[0].replace("IID, ", ""),
                     f"{r_.iid_clean_f1:.3f}", r_.iid_cost, f"{r_.dir_clean_f1:.3f}", r_.dir_cost,
                     f"{r_.dir_cheaper} / {r_.equal} / {r_.dir_costlier}", f"{r_.p:.3g}"])
caption("Table 5", "**Attack cost at matched clean model quality.** IID federations were trained for only a few rounds so that their "
        "clean macro-F1 matches that of Dirichlet(0.1) federations trained for 30 rounds; the IID round count shown is the one whose mean "
        "clean macro-F1 is closest to the Dirichlet(0.1) value. Cost = median [min..max] over 10 seeds, adaptive attacker, either "
        "criterion. Cheaper / equal / costlier counts the seeds in which Dirichlet(0.1) is cheaper / equal / costlier than the matched "
        "IID federation; two-sided exact sign test. All settings are in Supplementary Table S12.")
table(["Dataset", "Rule", "IID-30 F1", "IID-30 cost", "IID rounds", "IID F1", "IID cost", "Dir(0.1) F1", "Dir(0.1) cost",
       "Cheaper / eq. / costlier", "p"], rows, widths=[2.0, 1.5, 1.2, 1.3, 1.1, 1.1, 1.3, 1.3, 1.4, 2.0, 1.0], size=7.5)
_m = {(ds, a): mp_row(ds, a) for ds in [_E, _C] for a in ["median", "trimmed"]}
P("Under Dirichlet(0.1) the clean models are weaker (Table 2), so a weaker detector might simply be easier to degrade. To separate "
  "the two effects, IID federations were trained for only 1, 2, 3 or 5 rounds, which brings their clean macro-F1 down to "
  f"{IIDS_F1_LO:.2f}–{IIDS_F1_HI:.2f}, a range that brackets the Dirichlet(0.1) level, and were attacked in the same way (Methods). Under IID data "
  "the median rule still costs " + (f"{IIDS_MED_COSTS[0].split(' ')[0]} clients (median over seeds)" if len(IIDS_MED_COSTS) else "") + " in every one of these settings on "
  f"both datasets (Supplementary Table S12). At matched clean quality (Table 5) the median costs "
  f"{_m[(_E, 'median')].iid_cost.split(' ')[0]} clients under IID data and {_m[(_E, 'median')].dir_cost.split(' ')[0]} under "
  f"Dirichlet(0.1) on Edge-IIoTset (clean macro-F1 {_m[(_E, 'median')].iid_clean_f1:.2f} and {_m[(_E, 'median')].dir_clean_f1:.2f}), "
  f"and {_m[(_C, 'median')].iid_cost.split(' ')[0]} and {_m[(_C, 'median')].dir_cost.split(' ')[0]} on CIC-IoT2023 "
  f"({_m[(_C, 'median')].iid_clean_f1:.2f} and {_m[(_C, 'median')].dir_clean_f1:.2f}); Dirichlet(0.1) is cheaper in "
  + (f"{_m[(_E, 'median')].dir_cheaper} of 10 seeds on both datasets" if _m[(_E, 'median')].dir_cheaper == _m[(_C, 'median')].dir_cheaper
     else f"{_m[(_E, 'median')].dir_cheaper} and {_m[(_C, 'median')].dir_cheaper} of 10 seeds") + ". For the trimmed mean, model quality "
  f"accounts for part of the effect: the briefly trained IID models cost {_m[(_E, 'trimmed')].iid_cost.split(' ')[0]} clients "
  f"instead of {mq_row(_E, 'IID, 30 rounds', 'trimmed').cost.split(' ')[0]}, and Dirichlet(0.1) lowers the cost further to "
  f"{_m[(_E, 'trimmed')].dir_cost.split(' ')[0]} (cheaper in " + (f"{_m[(_E, 'trimmed')].dir_cheaper} of 10 seeds on both datasets" if _m[(_E, 'trimmed')].dir_cheaper == _m[(_C, 'trimmed')].dir_cheaper else f"{_m[(_E, 'trimmed')].dir_cheaper} and {_m[(_C, 'trimmed')].dir_cheaper} of 10 seeds") + f" "
  f"and costlier in none, p = {max(_m[(_E, 'trimmed')].p, _m[(_C, 'trimmed')].p):.3f}).")
P("Convergence curves (Supplementary Table S13) show that at 30 rounds the CIC-IoT2023 models are within "
  f"{max(cv_f1(_C, p_, 100) - cv_f1(_C, p_, 30) for p_ in PARTS):.2f} macro-F1 of their value after 100 rounds, whereas the "
  f"Edge-IIoTset models are still improving (IID: {cv_f1(_E, 'iid', 30):.2f} at 30 rounds, {cv_f1(_E, 'iid', 100):.2f} at 100)."
  + " " + FA_TEXT
  + ((" " + LONGER_TEXT) if "LONGER_TEXT" in globals() and LONGER_TEXT else ""))

H("Why strong label skew lowers the cost", 2)
P("Robust rules separate malicious updates from honest ones by their distance from the "
  "bulk; label skew should widen that bulk, so that a crafted update no longer stands out. To test this, the spread of the "
  "honest updates was logged in every clean run (Methods). Label skew increases it by a factor of about 1.4 to 2.8: the mean distance of an honest update from the honest "
  "mean, relative to the norm of that mean, rises from about 1.2 under IID data to 2.6–3.4 under the Dirichlet partitions on "
  "Edge-IIoTset, and from about 1.5 to 2.1–2.6 on CIC-IoT2023, while the mean pairwise cosine similarity of honest updates falls from "
  "0.23–0.36 to below 0.10 (Supplementary Table S10). Across seed × partition cells the spread is negatively rank-correlated with the "
  f"attack cost for both rules on both datasets (Spearman ρ from {f'{MECH_RHO_LO:.2f}'.replace('-', '−')} to {f'{MECH_RHO_HI:.2f}'.replace('-', '−')}, permutation p ≤ "
  f"{pceil(max(MECH_PMAX, 0.001))}; Supplementary Table S11). Within a single partition the correlation is weak and inconsistent, and the "
  "spread is similar under Dirichlet(0.5) and Dirichlet(0.1), in line with the unresolved cost difference between them. The "
  "measurements therefore support this mechanism for the contrast between IID and non-IID data, but do not show that it is the only "
  "cause.")

H("Cheap strategies are sufficient", 2)
P("Several strategies often break a configuration at the same minimum cost (Supplementary Table S2), so the counts show which recipes "
  "are sufficient rather than which is strongest. FedAvg is broken by boostK in every seed. Under IID data the median and trimmed mean "
  "are broken by the reversal rev3 and the boosted poison direction boostK in essentially all seeds. Under non-IID data the set of "
  "successful strategies widens to include the coordinate-wise “a little is enough” attacks (lie1, lie25)[@baruch], while boostK and rev3 "
  "still succeed in many seeds. A cheap strategy that exploits the arithmetic of the aggregation rule is enough; elaborate per-coordinate "
  "stealth is not needed.")

H("Defences do not restore the cost under non-IID data", 2)
dc = pd.read_csv("cos_out/defense_comparison.csv")
rows = [[PLAB[r.partition], r["fedavg none"], r["fedavg clip"], r["median none"], r["median clip"], r["trimmed none"], r["trimmed clip"],
         r["cosw"], r["cosdrop"]] for _, r in dc.iterrows()]
caption("Table 6", "**Attack cost on Edge-IIoTset without and with defences.** Clients of 10; median [min..max] over 5 seeds, either "
        "criterion. Undefended entries come from the 10-seed adaptive study restricted to the same 5 seeds. +clip = norm clipping.")
table(["Partition", "FedAvg", "+clip", "Median", "+clip", "Trimmed", "+clip", "Cos-weight", "Cos-drop"], rows,
      widths=[1.8, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.9, 1.9], size=8)
figure("paper/fig_defences_edge.png", 15.5, "Figure 3",
       "**Defences against the adaptive attacker on Edge-IIoTset.** (a) Trimmed mean without defence, with norm clipping and with the "
       "two cosine filters; (b) FedAvg with and without norm clipping.")
P("**Norm clipping** is highly effective for FedAvg: its cost rises from 1 to 5 clients under IID data (all five seeds improve), to 3 "
  "under Dirichlet(0.5) and to 2 under Dirichlet(0.1) (Table 6, Fig. 3; paired results in Supplementary Table S3). It does almost nothing for the "
  "median and trimmed mean under non-IID data (mean paired gain between −0.4 and +0.4 clients); for the trimmed mean under IID data it "
  "adds one client (4 → 5). Against clipped aggregators the norm-matched strategies succeed in nearly every cell: revn, a reversed update "
  "at exactly the clipping radius, breaks the model in at least 3 of 5 seeds in every clipped cell. Clipping does not harm clean "
  "performance (clean macro-F1 0.674, 0.609–0.628 and 0.480–0.495 for IID, Dir(0.5) and Dir(0.1), against 0.673–0.675, 0.607–0.631 "
  "and 0.481–0.517 without clipping).")
P("**Cosine filters** (cos-weight and cos-drop) reach 5 clients under IID data and 3 to 4 under the Dirichlet partitions. Against them "
  "the attacker also used norm-matched “blend” strategies that keep a positive cosine with the honest direction while bending the "
  "aggregate towards the poison direction; one cos-drop seed was broken by a single client. The winning strategies are the norm-matched "
  "ones (boostn, revn, revblend). No defended configuration survived five clients under non-IID data, and the most robust non-IID cell "
  "has median cost 4 (cos-drop, Dir(0.5)).")
rows = []
for p_ in PARTS:
    for a_, lab in [("cclip", "Centred clipping"), ("bucket_cclip", "Bucketing + CC"), ("bucket_median", "Bucketing + median")]:
        r_ = HD_ci[(HD_ci.partition == p_) & (HD_ci.aggregator == a_)].iloc[0]
        rows.append([PLAB[p_], lab, cost_str(HD_ps, p_, a_), f"[{r_.ci_low}, {r_.ci_high}]",
                     cost_str(C_ps[C_ps.seed < 5], p_, "median"), cost_str(C_ps[C_ps.seed < 5], p_, "trimmed"), win_str(W_HD, p_, a_)])
caption("Table 7", "**Defences designed for heterogeneous clients, CIC-IoT2023.** Attack cost of the adaptive attacker (clients of 10; "
        "median [min..max] over 5 seeds, 95% bootstrap CI of the median; balanced-detection and macro-F1 criteria). CC = centred "
        "clipping; buckets of two. The undefended median and trimmed mean are shown for the same 5 seeds.")
table(["Partition", "Defence", "Cost", "95% CI", "Median (none)", "Trimmed (none)", "Winning strategies"], rows,
      widths=[1.6, 2.8, 1.9, 1.5, 2.1, 2.1, 4.4], size=8)
P("**Defences designed for heterogeneous clients.** Centred clipping[@cclip] and bucketing[@bucketing], which were "
  "proposed for this setting, were also tested on CIC-IoT2023 (Table 7). Centred clipping is among the most robust rules in the study: it needs 5 clients "
  "under IID data, like the median, and 4 in every seed under Dirichlet(0.5), on a par with the cosine filters. It still loses ground under strong label skew, falling to 3 clients (range 2–3) "
  f"under Dirichlet(0.1), and {HD_CC_CHEAP} of {HD_CC_N} seeds are cheaper under Dirichlet(0.1) than under IID data. Bucketing with "
  "buckets of two lowers the cost to 3 clients under IID data, whether the median or centred clipping is applied to the bucket means, "
  "and to 2 under Dirichlet(0.1): with ten clients there are only five buckets, so three malicious clients can contaminate a majority "
  "of them. None of these rules changes clean performance (clean macro-F1 0.50, 0.46–0.47 and 0.39–0.41 for IID, Dir(0.5) and Dir(0.1)). "
  "Against centred clipping, rev3, revn, revblend and boostn each break the model in every seed at the minimum cost; against "
  "bucketing, boostK and rev3 win most often.")

H("The effect persists in a larger federation", 2)
_k10 = {"median": C_ps[C_ps.seed < 5], "trimmed": C_ps[C_ps.seed < 5], "cclip": HD_ps}
rows = []
for a_, lab in [("median", "Median"), ("trimmed", "Trimmed mean"), ("cclip", "Centred clipping")]:
    i_, d_, p_ = k20("iid", a_), k20("dir0.1", a_), k20p(a_)
    rows.append([lab, f"{i_.clean_f1:.2f}", f"{i_.cost_clients} ({i_.cost_fraction:.0%})", f"{d_.clean_f1:.2f}",
                 f"{d_.cost_clients} ({d_.cost_fraction:.0%})",
                 f"{_c(cost_str(_k10[a_], 'iid', a_))} / {_c(cost_str(_k10[a_], 'dir0.1', a_))}",
                 f"{int(p_.dir_cheaper)} / {int(p_.equal)} / {int(p_.dir_costlier)}", f"{p_.mean_diff:.1f}", f"{p_.p:.4f}"])
caption("Table 8", "**Attack cost in a federation of 20 clients, CIC-IoT2023.** Adaptive attacker, m = 1, …, 10 malicious clients of "
        "K = 20; cost = median [min..max] over 5 seeds (fraction of K in brackets), balanced-detection and macro-F1 criteria. K = 10 "
        "gives the median cost of the same 5 seeds with ten clients. Cheaper / equal / costlier counts the seeds in which Dirichlet(0.1) "
        "is cheaper / equal / costlier than IID; two-sided exact sign test (0.0625 is the smallest p possible with five seeds).")
table(["Rule", "IID F1", "IID cost", "Dir(0.1) F1", "Dir(0.1) cost", "K = 10 IID / Dir(0.1)", "Cheaper / eq. / costlier",
       "Mean diff.", "p"], rows, widths=[2.2, 1.1, 2.3, 1.3, 2.3, 2.1, 2.0, 1.3, 1.2], size=8)
_km, _kt, _kc = k20p("median"), k20p("trimmed"), k20p("cclip")
P("With a fixed federation size the attack cost is equivalent to a malicious fraction, so the results above could reflect the small "
  "federation of ten clients. The CIC-IoT2023 study was therefore repeated with K = 20 clients for the median, the trimmed mean and "
  "centred clipping (Table 8; Methods). The clean models are as good as with ten clients (macro-F1 "
  f"{k20('iid', 'median').clean_f1:.2f} under IID data and {k20('dir0.1', 'median').clean_f1:.2f} under Dirichlet(0.1)). Under IID data "
  f"the attacker needs {_c(k20('iid', 'median').cost_clients)} of 20 clients against the median, "
  f"{_c(k20('iid', 'trimmed').cost_clients)} against the trimmed mean and {_c(k20('iid', 'cclip').cost_clients)} against centred clipping; under Dirichlet(0.1) it needs {_c(k20('dir0.1', 'median').cost_clients)}, "
  f"{_c(k20('dir0.1', 'trimmed').cost_clients)} and {_c(k20('dir0.1', 'cclip').cost_clients)}, respectively. Dirichlet(0.1) is cheaper in every seed for all three rules "
  f"(mean difference {_km.mean_diff:.1f}, {_kt.mean_diff:.1f} and {_kc.mean_diff:.1f} clients). As fractions of the federation the "
  f"IID costs (35–50%) are close to those with ten clients (40–50%), while the Dirichlet(0.1) costs are equal or lower (15–20% "
  "against 20–30%), so the contrast between IID and strongly label-skewed data is not an artefact of the small federation; in absolute numbers the gap between IID and strongly non-IID data "
  "is at least twice as large as with ten clients.")

H("A defence designed for label skew (BOBA)", 2)
_pe, _pk, _pc = bp(_E, 10, "iid vs dir0.1"), bp(_E, 20, "iid vs dir0.1"), bp(_C, 10, "iid vs dir0.1")
_pm = bp(_E, 10, "dir0.5 vs dir0.1")
rows = []
for ds, K in [(_E, 10), (_E, 20), (_C, 10)]:
    for p_ in PARTS:
        v = BC[(BC.dataset == ds) & (BC.K == K) & (BC.partition == p_)]
        if v.empty:
            continue
        r_ = v.iloc[0]
        pr_ = ""
        if p_ == "dir0.1":
            q_ = bp(ds, K, "iid vs dir0.1")
            pr_ = f"{int(q_.second_cheaper)} / {int(q_.equal)} / {int(q_.second_costlier)}, p = {pfmt(q_.p)}"
        med_ = r_.median_same_seeds if isinstance(r_.median_same_seeds, str) else "–"
        trm_ = r_.trimmed_same_seeds if isinstance(r_.trimmed_same_seeds, str) else "–"
        rows.append([ds, str(K), PLAB[p_], str(int(r_.n_seeds)), r_.clean_f1, f"{r_.clean_false_alarm:.3f}", r_.cost, med_, trm_, pr_])
caption("Table 9", "**BOBA under IID and label-skewed data.** Adaptive attacker with the ten strategies of Table 1 and two BOBA-aware "
        "ones (Methods). Clean = without attack: macro-F1 (mean ± s.d.) and false-alarm rate (mean). Cost = median [min..max] over "
        "seeds, malicious clients of K, either criterion. Median and trimmed mean: costs of the main study on the same seeds (K = 10). "
        "The last column compares Dirichlet(0.1) with IID data seed by seed (cheaper / equal / costlier; two-sided exact sign test, "
        "0.0625 is the smallest p possible with five seeds). With K = 10 the BOBA subspace is limited by the number of clients; with "
        "K = 20 on Edge-IIoTset it has its full C − 1 dimensions.")
table(["Dataset", "K", "Partition", "Seeds", "Clean macro-F1", "False alarm", "BOBA cost", "Median", "Trimmed",
       "Dir(0.1) vs IID"], rows, widths=[2.0, 0.6, 1.3, 0.9, 2.0, 1.2, 1.6, 1.3, 1.3, 2.6], size=7.5)
P("BOBA[@boba] was designed for label skew: it projects the client updates onto a low-dimensional subspace estimated from a small "
  "labelled server dataset and the client updates, and discards updates that are not consistent with a mixture of per-class updates. "
  "It was evaluated against the same adaptive attacker, extended with two strategies that place the malicious update inside the "
  "subspace of the honest updates (Methods). Two of its assumptions differ from the rest of the study. First, the server holds ten "
  "labelled training rows per class, information that no other rule uses. Second, BOBA fits a subspace of C − 1 dimensions, which "
  "requires at least as many selected clients as classes; with ten clients and 15 or 34 classes the subspace was limited by the number of selected "
  "clients (Methods), whereas with 20 clients on Edge-IIoTset (15 classes) BOBA runs as published. The variant that fits the subspace "
  "on the server's updates alone, reported by the authors as an ablation, did not train a usable detector in this setting (mean clean "
  f"macro-F1 {bsf(_E)} on Edge-IIoTset and {bsf(_C)} on CIC-IoT2023; Supplementary Table S14), because the clients' multi-step local "
  "updates are not affine combinations of per-class updates.")
P(f"Under IID data BOBA is as accurate as the other rules (clean macro-F1 {bf1(_E, 10, 'iid'):.2f} on Edge-IIoTset) and costs "
  f"{bc(_E, 10, 'iid').cost_median:g} clients of 10, like the median (Table 9). Under Dirichlet(0.1) it is cheaper to attack: "
  f"{bc(_E, 10, 'dir0.1').cost_median:g} clients (range {bc(_E, 10, 'dir0.1').cost.split('[')[1].rstrip(']').replace('..', '–')}), "
  f"cheaper than under IID data in {int(_pe.second_cheaper)} of {int(_pe.n)} seeds and costlier in "
  + ("none" if int(_pe.second_costlier) == 0 else f"{int(_pe.second_costlier)}") + f" (p = {pfmt(_pe.p)}). On the same seeds this is more "
  f"than the median and the trimmed mean need (" + (f"{bc(_E, 10, 'dir0.1').median_same_seeds.split(' ')[0]} each"
  if bc(_E, 10, 'dir0.1').median_same_seeds.split(' ')[0] == bc(_E, 10, 'dir0.1').trimmed_same_seeds.split(' ')[0] else
  f"{bc(_E, 10, 'dir0.1').median_same_seeds.split(' ')[0]} and {bc(_E, 10, 'dir0.1').trimmed_same_seeds.split(' ')[0]}") + "), but BOBA's clean detector is weaker under label skew (macro-F1 "
  f"{bf1(_E, 10, 'dir0.1'):.2f}, against 0.48 for the median; Table 2). With 20 clients, where BOBA's assumptions hold in full, the "
  f"contrast is larger: {bc(_E, 20, 'iid').cost_median:g} of 20 clients under IID data against {bc(_E, 20, 'dir0.1').cost_median:g} "
  f"under Dirichlet(0.1), cheaper in " + ("all" if int(_pk.second_cheaper) == int(_pk.n) else f"{int(_pk.second_cheaper)} of")
  + f" {int(_pk.n)} seeds (mean difference {_pk.mean_diff:.1f} clients; p = {pfmt(_pk.p)}, the smallest value possible with five seeds). "
  f"On CIC-IoT2023 BOBA is weaker already under IID data ({bc(_C, 10, 'iid').cost_median:g} clients, against "
  f"{bc(_C, 10, 'iid').median_same_seeds.split(' ')[0]} for the median), and under Dirichlet(0.1) its clean detector raises false "
  f"alarms on most Normal traffic (false-alarm rate {bc(_C, 10, 'dir0.1').clean_false_alarm:.2f}, macro-F1 {bf1(_C, 10, 'dir0.1'):.2f}); "
  f"the cost there is {bc(_C, 10, 'dir0.1').cost_median:g} clients, lower than under IID data in {int(_pc.second_cheaper)} of "
  f"{int(_pc.n)} seeds and higher in {int(_pc.second_costlier)}, which is not a significant difference (p = {pfmt(_pc.p)}). As for the "
  f"other rules, Dirichlet(0.5) cannot be distinguished from Dirichlet(0.1) (Edge-IIoTset: cheaper in {int(_pm.second_cheaper)}, "
  f"equal in {int(_pm.equal)} and costlier in {int(_pm.second_costlier)} seeds). The two BOBA-aware strategies rarely set the cost; "
  "generic ones (boost1, boostn and revblend) broke BOBA at the minimum cost in most seeds. A defence designed for label skew "
  "therefore narrows the drop in attack cost on Edge-IIoTset but does not remove it, and it pays for its robustness with a weaker "
  "clean detector; the matched-quality control was not repeated for BOBA.")

H("Replication on CIC-IoT2023", 2)
P("The adaptive study reproduces the qualitative findings of Edge-IIoTset (Table 3, Fig. 1, Table 4): FedAvg costs one client "
  "everywhere; the median costs 5, 3 and 2 clients and the trimmed mean 4, 3 and 2 for IID, Dirichlet(0.5) and Dirichlet(0.1) data; and "
  "the IID versus Dirichlet(0.1) difference is consistent across seeds. The defence studies (5 seeds each) also agree. With norm clipping, "
  f"FedAvg costs {fmt(np.median(CD_ps[(CD_ps.partition=='iid') & (CD_ps.aggregator=='fedavg_clip')].cost_any.clip(upper=CENS)))} clients "
  f"under IID data and {fmt(np.median(CD_ps[(CD_ps.partition=='dir0.5') & (CD_ps.aggregator=='fedavg_clip')].cost_any.clip(upper=CENS)))} / "
  f"{fmt(np.median(CD_ps[(CD_ps.partition=='dir0.1') & (CD_ps.aggregator=='fedavg_clip')].cost_any.clip(upper=CENS)))} under "
  "Dirichlet(0.5) / Dirichlet(0.1) data, while the median and trimmed mean gain at most about one client under non-IID data (Fig. 4, "
  "Supplementary Table S4). The two cosine filters reach 5 clients under IID data and 3 to 4 under the Dirichlet partitions "
  "(Supplementary Table S5). The replication has three caveats: the clean models are weak, so the balanced-detection criterion is "
  "measured around a poor baseline; the Dirichlet(0.1) cells are the least reliable; and the set of successful strategies differs "
  "somewhat from Edge-IIoTset. The static-attack grid was not run on CIC-IoT2023.")
figure("paper/fig_defence_cic.png", 9.5, "Figure 4",
       "**Norm clipping on CIC-IoT2023.** Median attack cost with norm clipping (solid, 5 seeds) and without a defence (hatched, the 10 "
       "seeds of Table 3).")

# ------------------------------------------------------------------ DISCUSSION
H("Discussion", 1)
P("In a ten-partner federation the question “are two compromised partners enough?” has a direct empirical answer under the "
  "assumptions of this study: under IID data and a robust aggregator, not with the attacks tested (cost 4 to 5); under non-IID data, yes for the median and the trimmed mean "
  "(cost 2 to 3); and for FedAvg a single partner suffices. Reporting accuracy at a fixed malicious fraction hides this, because the "
  "quantity of interest is where the curve in Fig. 2 falls.")
P("IID evaluation is optimistic. The attacker needs half of the federation only under IID data, with the median rule or with one of "
  "the tested defences. A robust aggregation rule validated on IID partitions will overstate its protection for sites whose traffic "
  "differs, which is the normal situation in Industrial IoT. It is therefore recommended that robustness studies of federated IDS report at least one "
  "strongly non-IID partition and an adaptive attacker.")
P("The defences tested here do not close the gap. Clipping fixes the single-client weakness of FedAvg but not the weakness of the "
  "median and trimmed mean under non-IID data, because there the adaptive attacker already operates inside the honest spread; the "
  "cosine filters add at most one client. Centred clipping, designed for heterogeneous clients, is among the strongest rules tested, but "
  "on CIC-IoT2023 its cost still falls from 5 to 3 clients between IID and Dirichlet(0.1) data, and bucketing in a federation of ten "
  "clients lowers the cost because it leaves only five buckets to corrupt; larger federations may favour bucketing. With twenty clients centred clipping costs ten clients under IID data but three under Dirichlet(0.1) (Table 8). Nearest-neighbour "
  "mixing[@mixing], trust bootstrapped from server-side data[@fltrust], server-generated "
  "updates (FoundationFL[@foundationfl]) and centred clipping and bucketing on Edge-IIoTset remain to be "
  "evaluated, and the conclusions about defences are limited to the rules tested. BOBA, which is designed for label skew and uses "
  "labelled server data, narrows the gap on Edge-IIoTset but does not close it, and its clean detector is weaker under strong label "
  "skew (Table 9).")
P("Several results are negative or partial: none of the tested defences reached five clients under non-IID data; the static label-flip "
  "attack under IID data is already expensive, so the adaptive attacker brings no benefit there against the median; and the gradient "
  "between Dirichlet(0.5) and Dirichlet(0.1) is not established.")
P("**Scope of the conclusions.** The evidence supports one contrast: robust aggregation is cheaper to attack under strongly "
  "label-skewed data (Dirichlet(0.1)) than under IID data. It does not establish that the cost falls steadily as heterogeneity "
  "increases: Dirichlet(0.5) lies between the two, but its difference from Dirichlet(0.1) is not established, and only label skew was "
  "studied, not feature or quantity skew. The conditions of the study also limit how far the numbers carry. All experiments use full "
  "client participation; with client sampling the number of malicious clients in a round varies, so the cost would become a "
  "distribution rather than a single number, and a robust rule could face a local majority of malicious clients even when they are a "
  "minority overall. All experiments use one small multilayer perceptron; the mechanism identified here, a wider spread of honest "
  "updates under label skew, depends on the model, and larger or differently structured models could change both the spread and the "
  "costs. Federations of 10 and 20 clients were studied, the second on CIC-IoT2023 for three rules and on Edge-IIoTset for BOBA, in both cases with five seeds. The "
  "numbers should therefore be read as measurements for small, fully participating federations with a compact detector, and the "
  "contrast between IID and strongly label-skewed data as the finding most likely to carry over.")
P("**Limitations.** One architecture (a 128–64 multilayer perceptron), full participation and one local epoch per round were used; "
  "the federation size was varied only on CIC-IoT2023 (K = 20, three rules, 5 seeds) and, for BOBA, on Edge-IIoTset, and the training length only in the "
  "matched-quality controls. With K = 10 the IID costs of the median and of the defended rules coincide with m = K/2 and cannot be "
  "ranked against each other; norm clipping and the cosine filters were not rerun with K = 20. BOBA was run with fewer clients than "
  "classes, and so with a reduced subspace, except with K = 20 on Edge-IIoTset, and it uses labelled server data that the other rules "
  "do not; on CIC-IoT2023 its clean detector was of little use under strong label skew. The modest clean "
  "performance, particularly on CIC-IoT2023, remains a limitation: the matched-quality control shows that it does not explain the "
  "lower cost of the median under non-IID data, but it explains part of the drop for the trimmed mean, and the Edge-IIoTset models "
  "had not fully converged after 30 rounds, although training the Dirichlet(0.1) federations for 60 rounds left their cost unchanged on Edge-IIoTset and raised it by at most one client on CIC-IoT2023. The adaptive attacker "
  "is white-box and colluding and observes honest updates in every round, a strong threat model; but it searches only a small, "
  "hand-designed set of strategies, so each reported cost is an upper bound on the number of clients an optimal attacker would need, "
  "and a stronger attacker, such as an optimisation-based attack tailored to each aggregation rule[@manip], could lower the costs "
  "further and could also change the size of the difference between IID and non-IID data. "
  "Costs are integers between 1 and 5 (1 and 10 for K = 20, or censored) defined relative to a 0.10 drop; other thresholds shift individual costs by about "
  "one client, although the IID versus Dirichlet(0.1) contrast held at every threshold tried. With 10 "
  "(attack) and 5 (defence) seeds the confidence intervals are coarse. The temporal split reduces, but does not remove, optimism from "
  "near-duplicate flows, and a split that holds out source hosts lowers the same random forest to a macro-F1 of 0.35, so "
  "generalisation to unseen hosts is limited; rows are flows or packet windows rather than full sessions, and the capture order of both datasets is inferred "
  "from file order. Centred clipping and bucketing were evaluated on CIC-IoT2023 only. Differential privacy, secure aggregation, client sampling, targeted backdoors and feature-skew heterogeneity were "
  "not evaluated.")
P("In summary, a colluding adaptive attacker needs one of ten clients against FedAvg and two to five against the median and trimmed "
  "mean, and the cost is lower under strongly label-skewed data than under IID data (median rule: 5 against 2–2.5 clients on both "
  "datasets); whether it falls steadily with the degree of skew is not established. Norm clipping rescues FedAvg but not the robust rules under non-IID data, two cosine filters buy at most one client, and "
  "centred clipping, among the strongest defences tested, still falls from five to three clients. BOBA, designed for label skew, narrows "
  "the gap on Edge-IIoTset but does not close it, at the price of a weaker clean detector. The contrast between IID and non-IID data persists at matched model quality, after longer training and with twenty clients. "
  "Robustness results obtained on IID data with static attacks should not be taken as evidence of protection in practice. Future "
  "work should cover still larger federations with client sampling, learned attackers, further heterogeneity-aware defences on both datasets, stronger baseline models, "
  "and the static grid and 10-seed defence runs on CIC-IoT2023.")

# ------------------------------------------------------------------ METHODS
H("Methods", 1)
H("Federated setting", 2)
P("A server coordinates K = 10 clients for T = 30 rounds. In each round every client trains the current global model locally and "
  "returns its update (the difference between local and global parameters); the server aggregates the K updates. All clients participate "
  "in every round. Of the K clients, m are malicious (m = 0, 1, …, 5) and the other K − m are honest. Malicious clients are chosen by a "
  "fixed random order per seed and partition, so the malicious set for m is contained in the set for m + 1. One additional "
  "experiment uses K = 20 (see Larger federation).")
H("Data and temporal split", 2)
P("The DNN-EdgeIIoT table of Edge-IIoTset[@edge] and the per-capture CSV feature files of CIC-IoT2023[@cic] were used (in CIC-IoT2023 "
  "each row aggregates a window of packets, the label is given by the folder, and there are no IP addresses or timestamps). Both were cleaned (rows with NaN or "
  "infinite values and duplicate rows removed) and class-capped, so that rare classes survive, to about 100,000 rows before the 70/30 "
  "split (Supplementary Table S6). Edge-IIoTset was reduced to 46 features after removing identifier-like and payload columns "
  "(timestamps, IP addresses, ports, URIs and payload fields); categorical columns were ordinal-encoded using training categories only. "
  "CIC-IoT2023 keeps its 39 features. Features were standardised with training statistics and clipped to ±10.")
P("For every class the first 70% of rows in capture order form the training set and the last 30% the test set. Random splits can leak "
  "near-duplicate flows across train and test: on the full cleaned Edge-IIoTset table a random-forest classifier (100 trees) reaches macro-F1 0.908 on a random "
  "split and 0.884 on the temporal split (accuracy 0.926 versus 0.908), a 2.4-point difference that is small but in the optimistic "
  "direction. The temporal split was used throughout. Capture order is taken as file order within each class (Edge-IIoTset timestamps "
  "carry no date; for CIC-IoT2023 the order is chunk number plus row order).")
H("Matched-quality and convergence controls", 2)
P("Convergence curves were recorded by training clean (m = 0) federations for 100 rounds (3 seeds per dataset, partition and rule) "
  "and evaluating the global model after every round. For the matched-quality control, IID federations were trained for 1, 2, 3 or 5 "
  "rounds instead of 30 (10 seeds each), with clean baselines retrained under the same setting, and attacked with the five base "
  "strategies of Table 1. Dirichlet(0.1) federations were also trained for 60 rounds instead of 30 (CIC-IoT2023 10 seeds, "
  "Edge-IIoTset 5 seeds). In every control the partitions and malicious-client orders are the same as in the main study for the "
  "same seed.")
H("Larger federation", 2)
P("To test the dependence on federation size, the CIC-IoT2023 adaptive study was repeated with K = 20 clients and m = 0, 1, …, 10 for "
  "the median, the trimmed mean (four updates trimmed from each side) and centred clipping under IID and Dirichlet(0.1) partitions "
  "(5 seeds, 30 rounds, balanced-detection and macro-F1 criteria). The attacker used the strategies boostK, rev3, lie1, lie25, revn, "
  "boostn and revblend (Table 1), the training rows were split among the 20 clients in the same way as among ten, and clean baselines "
  "were retrained at K = 20.")
H("BOBA", 2)
P("BOBA[@boba] was implemented following the authors' code. The server keeps ten labelled rows of every class, a copy drawn from the "
  "training split with a separate random generator so that the client partitions are unchanged, and in every round computes one "
  "update per class from the current global model, with the same optimiser and the same number of local steps as the median client. "
  "Stage 1 initialises a principal subspace from these C class updates and alternates, for up to 20 iterations, between selecting "
  "the K − f client updates closest to the subspace and refitting the subspace on them; stage 2 expresses each projected update as an "
  "affine combination of the projected class updates, keeps the updates whose smallest coefficient is at least −0.5 (at least the "
  "K − f with the largest such coefficients) and averages them in the subspace. The number of tolerated malicious clients f was 4 for "
  "K = 10 and 5 for K = 20. The authors use a subspace of C − 1 dimensions; a subspace fitted on K − f client updates has at most "
  "K − f − 1 dimensions, so with K = 10 it had 5 dimensions, and with K = 20 on Edge-IIoTset (C = 15) the full 14. The adaptive "
  "attacker used the ten strategies of Table 1 and two BOBA-aware ones: c = μ + P(u − μ), the poison update projected onto the "
  "affine hull of the honest updates, and c = μ − 2P(μ), the honest mean reflected within it, where P projects onto the span of the "
  "honest updates minus their mean. Edge-IIoTset was run with 10 seeds (K = 10) and 5 seeds (K = 20, IID and Dirichlet(0.1)), and "
  "CIC-IoT2023 with 5 seeds; the variant whose subspace is fitted on the server's updates alone was trained without attack on 5 seeds "
  "of each dataset.")
H("Dispersion of honest updates", 2)
P("To examine the mechanism, the clean (m = 0) runs for the median and trimmed mean were repeated with the same seeds while logging, "
  "in every round, the honest updates h₁, …, h_K and their mean h̄. Three measures are reported, each averaged over the last 10 rounds: the "
  "relative spread (mean of ‖hᵢ − h̄‖ divided by ‖h̄‖), the mean pairwise cosine similarity between honest updates, and the median "
  "over coordinates of the per-coordinate standard deviation divided by |h̄|. The rank correlation between spread and attack cost over the 30 "
  "seed × partition cells of each dataset and rule is tested with 10,000 label permutations.")
H("Model and partitions", 2)
P("Every client trains the same multilayer perceptron (input → 128 → 64 → classes, ReLU) with Adam[@adam] (learning rate 10⁻³, batch "
  "size 256, one local epoch per round). Partitions are IID (random equal shards) or Dirichlet(α) label skew[@hsu] with α = 0.5 and "
  "α = 0.1, where for each class the proportions across clients are drawn from Dir(α·1). The partition, malicious-client order and model "
  "initialisation depend only on the seed, so every attack and defence is evaluated on the same federation as its clean baseline.")
H("Attackers", 2)
P("Static attackers follow a fixed recipe and do not observe other clients. **Label-flip**: the malicious client relabels all attack "
  "samples in its local data as Normal and trains as usual. **Sign-flip**: the malicious client trains honestly and submits −3 times its "
  "update. The **adaptive attacker** is white-box and colluding. In every round it observes the honest updates, computes their mean μ "
  "and per-coordinate standard deviation σ, and the mean u of the label-flip updates its own clients would produce. All m malicious "
  "clients then submit the same crafted vector c, built with one of the strategies in Table 1. The attacker tries every strategy, and the "
  "reported cost is the smallest m at which any strategy succeeds. Because only this finite set of strategies is searched, the "
  "reported cost is an upper bound on the number of malicious clients an optimal attacker would need: a better attacker can only "
  "lower it.")
caption("Table 1", "**Update-crafting strategies of the adaptive attacker.** K clients (K = 10 unless stated), m malicious, hn = median L2 norm of the honest "
        "updates in the round. The last three rows are the norm-matched variants used against the defences.")
table(["Strategy", "Malicious update c", "Idea"],
      [["boost1", "u", "poison direction, unscaled"],
       ["boostK", "(K/m)·u", "scale so that m clients carry the weight of K"],
       ["lie1", "μ + 1.0·σ·sign(u − μ)", "stay within one honest standard deviation per coordinate"],
       ["lie25", "μ + 2.5·σ·sign(u − μ)", "larger coordinate-wise shift"],
       ["rev3", "−3·μ", "push against the honest mean"],
       ["revn", "−μ/‖μ‖ · hn", "reverse direction at the honest median norm"],
       ["boostn", "u/‖u‖ · hn", "poison direction at the honest median norm"],
       ["blend5, blend8, revblend", "normalised mixes of μ/‖μ‖ and u/‖u‖, scaled to hn", "keep a positive cosine with the honest direction"]],
      widths=[3.3, 5.8, 6.9], size=8.5)
H("Aggregators and defences", 2)
P("**FedAvg** is the size-weighted mean; **coordinate-wise median** and **trimmed mean** (20% trimmed from each side, at least one "
  "update) follow Yin et al.[@yin]. Krum[@blanchard] was evaluated in the static study only. Defences are composed with these rules. "
  "**Norm clipping** (+clip)[@sun] rescales every received update to at most the median L2 norm of the K updates and then applies the "
  "base rule. **Cos-weight** rescales all updates to the median norm and weights each by ReLU(cosine similarity to the coordinate-wise "
  "median update), an FLTrust-style rule[@fltrust] without a root dataset. **Cos-drop** discards updates whose cosine similarity to the "
  "median update is ≤ 0, rescales the rest and applies the trimmed mean. Against norm clipping the attacker used "
  "boost1, lie1, lie25, revn and boostn, and against the cosine filters revn, boostn, blend5, blend8 and revblend (Table 1). **Centred clipping**[@cclip] starts from the previous round's aggregate v and applies three iterations of "
  "v ← v + (1/K)·Σᵢ clip(xᵢ − v, τ), with τ the median of the distances ‖xᵢ − v‖, so that no parameter is tuned. **Bucketing**[@bucketing] "
  "randomly groups the K updates into buckets of two, averages each bucket and applies the coordinate-wise median or centred clipping "
  "to the five bucket means. Against these rules the attacker used boostK, rev3, lie1, lie25, revn, boostn and revblend.")
H("Attack cost", 2)
P("A configuration is broken when the global model, evaluated on the held-out temporal test set, satisfies either (a) its macro-F1 is "
  "more than 0.10 below that of the m = 0 model trained with the same aggregator, partition and seed, or (b) its detection of attacks "
  "fails. For Edge-IIoTset, (b) means attack recall < 0.8 (clean models reach recall ≈ 1.0). For CIC-IoT2023, where clean models already "
  "have a high false-alarm rate, balanced detection is used instead: bd = (recall + 1 − false-alarm rate)/2 dropping more than 0.10 below its m = 0 "
  "value. The attack cost is the smallest m ∈ {1, …, 5} (m ∈ {1, …, 10} for K = 20) for which the configuration is broken by (a) or (b); if none is, the cost is "
  "censored at “>5” and counted as 6 in medians and bootstrap intervals (no K = 20 seed was censored). The median over seeds is reported with the [min..max] range and a "
  "percentile bootstrap (10,000 resamples) 95% confidence interval of the median.")
H("Runs and statistics", 2)
P(f"Static study on Edge-IIoTset: 5 seeds, m = 0…5, both static attacks, four aggregators and three partitions ({n_runs['static']:,} runs). "
  f"Adaptive study: 10 seeds per dataset, the five base strategies (boost1, boostK, lie1, lie25, rev3), m = 1…5 with early stopping once both criteria are broken (Edge-IIoTset "
  f"{n_runs['adaptive_out']:,} runs; CIC-IoT2023 {n_runs['cic_adaptive']:,} runs). Defence studies, 5 seeds each: on Edge-IIoTset, norm "
  f"clipping {n_runs['defense_out']:,} runs and cosine filters {n_runs['cos_out']:,} runs; on CIC-IoT2023, norm clipping "
  f"{n_runs['cic_defense']:,} runs, cosine filters {n_runs['cic_cos']:,} runs and heterogeneity-aware defences {n_runs['cic_hetdef']:,} runs. Revision controls: matched quality, IID trained 1–5 rounds, "
  f"{n_runs['qm_iid_edge']:,} (Edge-IIoTset) and {n_runs['qm_iid_cic']:,} (CIC-IoT2023) runs; Dirichlet(0.1) trained 60 rounds, "
  f"{n_runs['r60_edge']:,} and {n_runs['r60_cic']:,} runs; K = 20, {n_runs['k20']:,} runs; convergence curves, {n_runs['curves']} clean "
  f"runs of 100 rounds. BOBA: Edge-IIoTset {n_runs['boba_edge']:,} (K = 10) and {n_runs['boba_k20']:,} (K = 20) runs, "
  f"CIC-IoT2023 {n_runs['boba_cic']:,} runs. Attacked runs exclude the clean baselines, which were trained once per seed, partition and rule. Paired comparisons use per-seed costs (same seed = same "
  "partition and same malicious clients) and report the mean difference, the number of seeds with lower, equal and higher cost, and a "
  "two-sided exact sign test that ignores ties. No correction for multiple comparisons was applied; p-values are descriptive. For the "
  "threshold sensitivity analysis the adaptive-study costs were recomputed from the same runs with drops of 0.05, 0.10, 0.15 and 0.20 "
  "and, on Edge-IIoTset, recall floors of 0.7, 0.8 and 0.9; no model was retrained. Because each run sequence stopped once both "
  "criteria were broken at the original thresholds, a seed that is not broken at a looser threshold by the last m that was run is "
  "unresolved; it is counted as “>5” and flagged.")

H("Use of AI tools", 2)
P("An AI tool was used to assist with text editing, checking reference formatting, and writing some analysis scripts. "
  "The author designed and ran all experiments, verified all scripts, references, and content, and takes full responsibility for the "
  "manuscript.")

# ------------------------------------------------------------------ END MATTER
H("Data availability", 1)
P("The Edge-IIoTset and CIC-IoT2023 datasets analysed in this study are publicly available from their original providers. The per-run result files generated in "
  "this study are available at https://github.com/hassanibrsayed/FL_IIoT_Attack_Cost.")
H("Code availability", 1)
P("All scripts used to prepare the data, run the experiments and build the tables and figures are available at https://github.com/hassanibrsayed/FL_IIoT_Attack_Cost (file overview in Supplementary Table S7).")

H("References", 1)
for i, k in enumerate(CITED, 1):
    p = P(f"{i}. {REFS[k]}", align=None, size=10, after=2, spacing=1.15)
    p.paragraph_format.left_indent = Cm(0.7); p.paragraph_format.first_line_indent = Cm(-0.7)
unused = [k for k in REFS if k not in CITED]
if unused:
    print("WARNING unused refs:", unused)

H("Author contributions", 1)
P("H.I.A. conceived the study, wrote the code, ran the experiments, analysed the results and wrote the manuscript.")
H("Funding", 1)
P("This research received no specific grant from any funding agency in the public, commercial or not-for-profit sectors.")
H("Competing interests", 1)
P("The author declares no competing interests.")
H("Additional information", 1)
P("**Supplementary information** accompanies this paper (Supplementary Tables S1–S14 and Supplementary Fig. S1).")

out_main = "paper/FL_IIoT_Attack_Cost_SciRep_R2.docx"
doc.save(out_main)

# =================================================================================== SUPPLEMENTARY
new_doc()
P("Supplementary Information", bold=True, align="c", size=16, after=4)
P(TITLE, italic=True, align="c", size=11, after=2)
P("Hassan I. Ahmed", align="c", size=10, after=10)

fb = pd.read_csv("poc_full2/fl_break_points.csv")
rows = []
for p in PARTS:
    for a in ["fedavg", "median", "trimmed", "krum"]:
        def g(att, col):
            return fb[(fb.attack == att) & (fb.partition == p) & (fb.aggregator == a)][col].iloc[0]
        rows.append([PLAB[p], ALAB[a], f"{g('labelflip','base_f1'):.3f}", g("labelflip", "break_recall"), g("labelflip", "break_f1"),
                     g("signflip", "break_recall"), g("signflip", "break_f1")])
caption("Supplementary Table S1", "**Static attacks on Edge-IIoTset, 5 seeds.** Attack cost (clients of 10; median [min..max]; “>5” = not "
        "broken with up to 5) under the recall criterion (recall < 0.8) and the macro-F1 criterion (drop > 0.10). Base F1 = clean macro-F1.")
table(["Partition", "Aggregator", "Base F1", "Label-flip recall", "Label-flip F1", "Sign-flip recall", "Sign-flip F1"], rows,
      widths=[1.9, 2.3, 1.6, 2.7, 2.7, 2.7, 2.7], size=8)
figure("paper/fig_static_vs_adaptive_any.png", 15.0, "Supplementary Figure S1",
       "**Static label-flip versus adaptive attack cost on Edge-IIoTset**, median over seeds, both under the same failure criterion "
       "(macro-F1 drop or failed detection).")

rows = [[PLAB[p], ALAB[a], win_str(W_E, p, a), win_str(W_C, p, a)] for p in PARTS for a in AGGS]
caption("Supplementary Table S2", "**Strategies that break the model at the minimum cost**, counted over seeds (several strategies can tie in a "
        "seed; the three most frequent are shown, plus any tied with the third; “of n” = seeds in which the model was broken).")
table(["Partition", "Aggregator", "Edge-IIoTset", "CIC-IoT2023"], rows, widths=[2.0, 2.5, 5.8, 5.8], size=8.5)

dn = pd.read_csv("defense_out/defense_vs_nodefence.csv")
rows = [[PLAB[r.partition], ALAB[r.aggregator], r.n, r.no_defence, r.with_clip, f"{r.mean_gain:+.1f}".replace("-", "−"), f"{r.seeds_better} / {r.seeds_worse}"]
        for r in dn.itertuples()]
caption("Supplementary Table S3", "**Effect of norm clipping on attack cost on Edge-IIoTset** (paired per seed). Gain = cost with clipping "
        "minus cost without; positive = the defence helps.")
table(["Partition", "Aggregator", "Seeds", "No defence", "With clip", "Mean gain", "Better / worse seeds"], rows,
      widths=[2.0, 2.4, 1.3, 2.5, 2.5, 1.8, 3.1], size=8.5)

rows = []
for p in PARTS:
    for a in AGGS:
        sub = C_ps[(C_ps.partition == p) & (C_ps.aggregator == a)].set_index("seed").cost_any.astype(float)
        sub2 = CD_ps[(CD_ps.partition == p) & (CD_ps.aggregator == a + "_clip")].set_index("seed").cost_any.astype(float)
        idx = sub.index.intersection(sub2.index)
        d = (sub2[idx] - sub[idx]).to_numpy()
        rows.append([PLAB[p], ALAB[a], len(idx), cost_str(C_ps[C_ps.seed.isin(idx)], p, a), cost_str(CD_ps, p, a + "_clip"),
                     f"{d.mean():+.1f}".replace("-", "−") if len(d) else "–", f"{int((d > 0).sum())} / {int((d < 0).sum())}" if len(d) else "–",
                     win_str(W_CD, p, a + "_clip")])
caption("Supplementary Table S4", f"**Norm clipping on CIC-IoT2023** ({cd_seeds} seeds; balanced-detection and macro-F1 criteria). Costs are "
        "median [min..max]; the undefended cost is restricted to the same seeds; gain = cost with clipping minus cost without.")
table(["Partition", "Aggregator", "Seeds", "No defence", "With clip", "Mean gain", "Better / worse", "Winning strategies (with clip)"], rows,
      widths=[1.7, 2.0, 1.1, 2.2, 2.2, 1.5, 1.8, 4.3], size=8)

rows = []
for p in PARTS:
    for a, lab in [("cosw", "Cos-weight"), ("cosdrop", "Cos-drop")]:
        r_ = CC_ci[(CC_ci.partition == p) & (CC_ci.aggregator == a)].iloc[0]
        rows.append([PLAB[p], lab, int(r_.n_seeds), cost_str(CC_ps, p, a), f"[{r_.ci_low}, {r_.ci_high}]",
                     cost_str(C_ps, p, "median"), cost_str(C_ps, p, "trimmed"), win_str(W_CC, p, a)])
caption("Supplementary Table S5", f"**Cosine defences on CIC-IoT2023** ({cc_seeds} seeds; balanced-detection and macro-F1 criteria). Cost is "
        "median [min..max] with the bootstrap 95% CI of the median; the undefended median and trimmed-mean costs (10 seeds, main Table 3) "
        "are repeated for reference.")
table(["Partition", "Defence", "Seeds", "Cost", "95% CI", "Median (no defence)", "Trimmed (no defence)", "Winning strategies"], rows,
      widths=[1.6, 2.0, 1.1, 2.0, 1.5, 2.3, 2.3, 4.0], size=8)

caption("Supplementary Table S6", "**Data used in the federated experiments** (after cleaning and class capping).")
table(["", "Edge-IIoTset", "CIC-IoT2023"],
      [["Rows used", f"{stats['edge']['rows']:,}", f"{stats['cic']['rows']:,}"],
       ["Features", stats["edge"]["features"], stats["cic"]["features"]],
       ["Classes (incl. Normal)", stats["edge"]["classes"], stats["cic"]["classes"]],
       ["Class size min / max", f"{stats['edge']['min_class']:,} / {stats['edge']['max_class']:,}", f"{stats['cic']['min_class']:,} / {stats['cic']['max_class']:,}"],
       ["Normal share", f"{100*stats['edge']['normal']/stats['edge']['rows']:.1f}%", f"{100*stats['cic']['normal']/stats['cic']['rows']:.1f}%"],
       ["Train / test rows", f"{stats['edge']['train']:,} / {stats['edge']['test']:,}", f"{stats['cic']['train']:,} / {stats['cic']['test']:,}"],
       ["Split", "temporal, last 30% of each class", "temporal, last 30% of each class"]],
      widths=[4.5, 5.8, 5.8], size=9)

caption("Supplementary Table S7", "**Scripts and output folders.** Every run is appended to a CSV as soon as it finishes, and all scripts skip "
        "finished runs when restarted.")
table(["Item", "Content"],
      [["poc_edge_iiot.py", "data loading, cleaning, class capping, temporal split, static label-flip / sign-flip grid, leakage experiment"],
       ["adaptive_attack.py", "adaptive attacker, aggregators (fedavg / median / trimmed / krum, *_clip, cosw, cosdrop, cclip, bucket_*), cost summary; --curve, --dispersion, --rounds, --clients and --parts options for the controls"],
       ["rev2_analysis.py", "matched-quality, longer-training and K = 20 analyses (main Tables 5 and 8, Supplementary Tables S12 and S13; output in analysis/revision2/)"],
       ["prepare_ciciot.py", "builds the class-capped CIC-IoT2023 sample from the per-capture CSV files"],
       ["cic_winners_ci.py", "bootstrap CI and winning strategies for the CIC-IoT2023 runs"],
       ["threshold_sensitivity.py", "threshold sensitivity of the adaptive attack cost (Supplementary Tables S8 and S9)"],
       ["mechanism_analysis.py", "spread of honest updates versus attack cost (Supplementary Tables S10 and S11)"],
       ["disp_edge/, disp_cic/", "clean runs with honest-update dispersion logs, 10 seeds (adaptive_attack.py --dispersion)"],
       ["run_*.ps1", "experiment launchers"],
       ["poc_full2/", f"static grid ({n_runs['static']:,} runs)"],
       ["adaptive_out/", f"Edge-IIoTset adaptive attacker, 10 seeds ({n_runs['adaptive_out']:,} runs)"],
       ["defense_out/", f"Edge-IIoTset norm clipping, 5 seeds ({n_runs['defense_out']:,} runs)"],
       ["cos_out/", f"Edge-IIoTset cosine defences, 5 seeds ({n_runs['cos_out']:,} runs)"],
       ["cic_adaptive/", f"CIC-IoT2023 adaptive attacker, 10 seeds ({n_runs['cic_adaptive']:,} runs)"],
       ["cic_defense/", f"CIC-IoT2023 norm clipping, 5 seeds ({n_runs['cic_defense']:,} runs)"],
       ["cic_cos/", f"CIC-IoT2023 cosine defences, 5 seeds ({n_runs['cic_cos']:,} runs)"],
       ["cic_hetdef/", f"CIC-IoT2023 centred clipping and bucketing, 5 seeds ({n_runs['cic_hetdef']:,} runs)"],
       ["curve_edge/, curve_cic/", "convergence curves, clean runs of 100 rounds, 3 seeds"],
       ["qm_iid_r{1,2,3,5}_edge/, _cic/", f"IID trained 1, 2, 3 or 5 rounds, 10 seeds ({n_runs['qm_iid_edge']:,} and {n_runs['qm_iid_cic']:,} runs)"],
       ["qm_dir01_r60_edge/, _cic/", f"Dirichlet(0.1) trained 60 rounds, 5 and 10 seeds ({n_runs['r60_edge']:,} and {n_runs['r60_cic']:,} runs)"],
       ["k20_cic/", f"CIC-IoT2023 with K = 20 clients, 5 seeds ({n_runs['k20']:,} runs)"],
       ["boba_edge/, boba_k20_edge/, boba_cic/", f"BOBA, adaptive attacker ({n_runs['boba_edge']:,}, {n_runs['boba_k20']:,} and {n_runs['boba_cic']:,} runs)"],
       ["bobasrv_edge/, bobasrv_cic/", "BOBA variant with the subspace from server updates only, clean runs"],
       ["boba_analysis.py", "BOBA analysis (main Table 9, Supplementary Table S14; output in analysis/revision3/)"],
       ["paper/", "manuscript, figures and build scripts (make_figures.py, fig_static_any.py, build_paper_srep.py)"]],
      widths=[4.0, 12.0], size=8.5)

def ts_cell(ds, d, p, a):
    v = TS_C[(TS_C.dataset == ds) & (TS_C["drop"] == d) & (TS_C.partition == p) & (TS_C.aggregator == a)]
    if ds == "Edge-IIoTset":
        v = v[v.floor == 0.8]
    r = v.iloc[0]
    return r.cost + ("*" if r.n_unresolved else "")


rows = [[PLAB[p], ALAB[a]] + [ts_cell(ds, d, p, a) for ds in ["Edge-IIoTset", "CIC-IoT2023"] for d in [0.05, 0.10, 0.15, 0.20]]
        for p in PARTS for a in AGGS]
caption("Supplementary Table S8", "**Adaptive attack cost under different break thresholds**, recomputed from the runs of the adaptive "
        "study (10 seeds; median [min..max]). d = required drop in macro-F1 and, on CIC-IoT2023, in balanced detection; the Edge-IIoTset "
        "recall floor is 0.8. The paper's setting is d = 0.10. * = at least one seed unresolved: not broken by the last m that was run, "
        "because runs stopped once both criteria were broken at the original thresholds; counted as “>5”. With d = 0.10 and recall floors "
        "of 0.7 and 0.9 the Edge-IIoTset costs are unchanged except for the median at Dir(0.1) (3 and 2 clients instead of 2.5).")
table(["Partition", "Aggregator", "Edge 0.05", "Edge 0.10", "Edge 0.15", "Edge 0.20", "CIC 0.05", "CIC 0.10", "CIC 0.15", "CIC 0.20"], rows,
      widths=[1.5, 1.8, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6], size=7.5)

rows = []
for ds in ["Edge-IIoTset", "CIC-IoT2023"]:
    for a in ["median", "trimmed"]:
        for q in ["dir0.5", "dir0.1"]:
            row = [ds, ALAB[a], f"IID vs {PLAB[q]}"]
            for d in [0.05, 0.10, 0.15, 0.20]:
                v = TS_P[(TS_P.dataset == ds) & (TS_P.aggregator == a) & (TS_P.comparison == f"iid vs {q}") & (TS_P["drop"] == d)]
                if ds == "Edge-IIoTset":
                    v = v[v.setting.str.contains("floor 0.8")]
                r = v.iloc[0]
                row.append(f"{r.cheaper}/{r.equal}/{r.costlier} ({r.p:.2g})" + ("*" if r.n_unresolved else ""))
            rows.append(row)
caption("Supplementary Table S9", "**Paired IID versus non-IID comparison under different break thresholds d** (10 seeds). Entries are "
        "the number of seeds in which the non-IID cost is lower / equal / higher than the IID cost, with the two-sided exact sign-test "
        "p-value. * = the comparison includes unresolved seeds (Supplementary Table S8).")
table(["Dataset", "Aggregator", "Comparison", "d = 0.05", "d = 0.10", "d = 0.15", "d = 0.20"], rows,
      widths=[2.4, 2.1, 2.6, 2.3, 2.3, 2.3, 2.3], size=7.5)

rows = []
for _, r in MECH_B.iterrows():
    rows.append([r.dataset, ALAB[r.aggregator], PLAB[r.partition], f"{r.clean_f1:.3f}", fmt(r.cost_median),
                 r.rel_spread_last10, r.pair_cos_last10.replace("-", "−"), r.coord_snr_last10])
caption("Supplementary Table S10", "**Spread of honest updates in the clean (m = 0) runs** (10 seeds; median [min..max], averaged over the "
        "last 10 rounds). Relative spread = mean ‖hᵢ − h̄‖ / ‖h̄‖; pairwise cosine = mean cosine similarity between honest updates; "
        "coordinate spread = median over coordinates of s.d./|h̄|. Attack cost = median adaptive cost from main Table 3.")
table(["Dataset", "Aggregator", "Partition", "Clean F1", "Attack cost", "Relative spread", "Pairwise cosine", "Coordinate spread"], rows,
      widths=[2.3, 2.0, 1.6, 1.4, 1.4, 2.6, 2.8, 2.6], size=7.5)

MLAB = {"rel_spread_last10": "Relative spread", "pair_cos_last10": "Pairwise cosine", "coord_snr_last10": "Coordinate spread"}
rows = [[r.dataset, ALAB[r.aggregator], MLAB[r.metric], r.n, f"{r.spearman:+.2f}".replace("-", "−"), f"{max(r.perm_p, 1e-4):.4f}", r.within_partition.replace("-", "−")]
        for r in MECH_C.itertuples()]
caption("Supplementary Table S11", "**Rank correlation between the spread of honest updates and the adaptive attack cost.** Spearman ρ over "
        "all seed × partition cells, two-sided permutation p-value (10,000 permutations), and ρ within each partition (nan = cost constant "
        "within that partition). A negative ρ for spread (positive for cosine) means more dispersed honest updates go with a cheaper attack.")
table(["Dataset", "Aggregator", "Measure", "n", "ρ", "p", "Within partition"], rows,
      widths=[2.3, 2.0, 2.6, 0.9, 1.2, 1.4, 5.6], size=7.5)

order = ["IID, 1 rounds", "IID, 2 rounds", "IID, 3 rounds", "IID, 5 rounds", "IID, 30 rounds", "Dir(0.1), 30 rounds", "Dir(0.1), 60 rounds"]
rows = []
for ds in [_E, _C]:
    for a in ["median", "trimmed"]:
        for st_ in order:
            r_ = mq_row(ds, st_, a)
            if r_ is not None:
                rows.append([ds, ALAB[a], st_.replace(" 1 rounds", " 1 round"), int(r_.n_seeds), r_.clean_f1, r_.cost])
caption("Supplementary Table S12", "**Matched-quality control.** Clean macro-F1 (mean ± s.d.) and adaptive attack cost (median "
        "[min..max], clients of 10) for IID federations trained for 1–5 rounds, the main-study settings (30 rounds) and Dirichlet(0.1) "
        "trained for 60 rounds. Same seeds, partitions and malicious clients as the main study. The Edge-IIoTset 60-round runs use "
        "seeds 0–4, for which the 30-round Dirichlet(0.1) cost is 3 [2..3] (median rule) and 2 [2..3] (trimmed mean), the same as after 60 rounds.")
table(["Dataset", "Rule", "Setting", "Seeds", "Clean macro-F1", "Attack cost"], rows, widths=[2.6, 2.2, 3.6, 1.2, 3.0, 2.4], size=8)

rows = []
rnds = [1, 2, 3, 5, 10, 30, 60, 100]
for ds in [_E, _C]:
    for p_ in PARTS:
        for a in ["median", "trimmed"]:
            v = CV[(CV.dataset == ds) & (CV.partition == p_) & (CV.aggregator == a)]
            if len(v):
                rows.append([ds, PLAB[p_], ALAB[a]] + [f"{v[v['round'] == r_].f1_mean.iloc[0]:.3f}" if (v["round"] == r_).any() else "–" for r_ in rnds])
caption("Supplementary Table S13", "**Convergence of the clean federated models.** Mean clean macro-F1 over 3 seeds after the given "
        "number of rounds (K = 10, one local epoch per round). The main study uses 30 rounds.")
table(["Dataset", "Partition", "Rule"] + [str(r_) for r_ in rnds], rows, widths=[2.3, 1.5, 2.0] + [1.15] * len(rnds), size=7.5)

rows = []
for _, r_ in BS.sort_values(["dataset", "partition"], key=lambda c: c.map({"iid": 0, "dir0.5": 1, "dir0.1": 2}) if c.name == "partition" else c, ascending=[False, True]).iterrows():
    k_ = BC[(BC.dataset == r_.dataset) & (BC.K == 10) & (BC.partition == r_.partition)]
    rows.append([r_.dataset, PLAB[r_.partition], str(int(r_.n_seeds)), r_.clean_f1, f"{r_.clean_false_alarm:.2f}",
                 k_.iloc[0].clean_f1 if len(k_) else "–"])
caption("Supplementary Table S14", "**Clean performance of the BOBA variant with the subspace fitted on the server updates only** "
        "(the authors' ablation without stage 1), K = 10, without attack. Macro-F1 mean ± s.d. and mean false-alarm rate over seeds; "
        "the last column gives full BOBA on the same partition (all seeds of Table 9) for comparison.")
table(["Dataset", "Partition", "Seeds", "Clean macro-F1", "False alarm", "Full BOBA macro-F1"], rows,
      widths=[2.6, 1.6, 1.2, 3.0, 1.8, 3.4], size=8.5)

out_sup = "paper/FL_IIoT_Attack_Cost_SciRep_Supplementary_R2.docx"
doc.save(out_sup)
print("saved", out_main, out_sup, "refs:", len(CITED))
