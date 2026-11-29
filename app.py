"""
Neonatal Genetic Disorder Screening Support System
Early-onset panel: OTC, MSUD, Cystic Fibrosis, Crigler-Najjar 1, MCAD
Educational prototype. NOT for clinical use. Do not enter real patient data.

Run with:  streamlit run app.py
"""

import io
import time

import numpy as np
import pandas as pd
import requests
import streamlit as st
from Bio import Entrez, SeqIO
from Bio.Align import PairwiseAligner
from Bio.Blast import NCBIWWW, NCBIXML
from Bio.Seq import Seq

try:
    from Bio.SeqUtils import gc_fraction
except ImportError:  # older Biopython
    from Bio.SeqUtils import GC

    def gc_fraction(s):
        return GC(s) / 100


# ----------------------------------------------------------------------
# 0. CONFIGURATION
# ----------------------------------------------------------------------
def _secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


NCBI_EMAIL = _secret("NCBI_EMAIL", "priyadharshinidharshini@gmail.com")  # CHANGE THIS
NCBI_API_KEY = _secret("NCBI_API_KEY", "")  # optional
Entrez.email = NCBI_EMAIL
if NCBI_API_KEY:
    Entrez.api_key = NCBI_API_KEY

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

DISEASES = {
    "OTC Deficiency": {"gene": "OTC", "accession": "NM_000531", "inheritance": "X-linked recessive", "onset": "Days 1-3"},
    "MSUD": {"gene": "BCKDHA", "accession": "NM_000709", "inheritance": "Autosomal recessive", "onset": "Days 2-5"},
    "Cystic Fibrosis": {"gene": "CFTR", "accession": "NM_000492", "inheritance": "Autosomal recessive", "onset": "Days 1-2"},
    "Crigler-Najjar 1": {"gene": "UGT1A1", "accession": "NM_000463", "inheritance": "Autosomal recessive", "onset": "Days 2-3"},
    "MCAD Deficiency": {"gene": "ACADM", "accession": "NM_000016", "inheritance": "Autosomal recessive", "onset": "Days 2-5"},
}
DISEASE_NAMES = list(DISEASES)

# Representative variants from your PDF (c. positions count from the ATG start codon).
# VERIFY each one in ClinVar before your demo.
CLASSIC = {
    "OTC Deficiency": {"pos": 422, "ref": "G", "alt": "A", "text": "c.422G>A (p.Arg141Gln)"},
    "MSUD": {"pos": 1312, "ref": "T", "alt": "A", "text": "c.1312T>A (p.Tyr438Asn)"},
    "Cystic Fibrosis": {"pos": 1521, "delete": "CTT", "text": "c.1521_1523delCTT (p.Phe508del)"},
    "Crigler-Najjar 1": {"pos": 1124, "ref": "C", "alt": "T", "text": "c.1124C>T (p.Pro375Leu)"},
    "MCAD Deficiency": {"pos": 985, "ref": "A", "alt": "G", "text": "c.985A>G (p.Lys329Glu)"},
}

# Starter weights: 3 = hallmark sign, 2 = common, 1 = occasional, 0 = not typical.
# Column order = DISEASE_NAMES. Adjust them and cite a source (for example GeneReviews).
SYMPTOM_WEIGHTS = {
    "Refusal to feed / poor feeding": [3, 3, 0, 1, 2],
    "Weak sucking": [2, 2, 0, 2, 1],
    "Persistent vomiting": [3, 0, 1, 0, 2],
    "Rapid breathing": [3, 0, 0, 0, 2],
    "Lethargy / hard to wake for feeds": [2, 1, 0, 2, 3],
    "Irritability": [2, 1, 0, 0, 0],
    "Seizures": [2, 2, 0, 2, 2],
    "Floppy muscle tone (hypotonia)": [2, 2, 0, 0, 3],
    "Stiff muscle tone / back arching": [0, 3, 0, 2, 0],
    "Maple-syrup odor (urine, sweat, earwax)": [0, 3, 0, 0, 0],
    "High-pitched cry": [0, 3, 0, 2, 0],
    "No first stool (meconium) in 24-48 hours": [0, 0, 3, 0, 0],
    "Swollen abdomen": [0, 0, 3, 0, 0],
    "Green (bilious) vomiting": [0, 0, 3, 0, 0],
    "Salty-tasting skin": [0, 0, 3, 0, 0],
    "Severe deep-yellow jaundice": [0, 0, 0, 3, 0],
    "Pale stools": [0, 0, 0, 2, 0],
    "Low blood sugar (hypoglycemia)": [0, 0, 0, 0, 3],
    "Coma": [2, 0, 0, 0, 1],
}
WEIGHTS = pd.DataFrame.from_dict(SYMPTOM_WEIGHTS, orient="index", columns=DISEASE_NAMES)
SYMPTOMS = list(WEIGHTS.index)

AUTOSOMAL_RECESSIVE = ["MSUD", "Cystic Fibrosis", "Crigler-Najjar 1", "MCAD Deficiency"]

# ----------------------------------------------------------------------
# LAB VALUES AND "ACT NOW" RULES
# Starter thresholds. Check them against a source (guideline or GeneReviews)
# and your local lab's reference ranges, then cite that source in your report.
# ----------------------------------------------------------------------
LAB_RULES = {
    "ammonia_umol": 150,   # umol/L at or above = high (suggests OTC / urea cycle disorder)
    "glucose_mgdl": 47,    # mg/dL below = low, about 2.6 mmol/L (supports MCAD, not specific)
    "bilirubin_mgdl": 20,  # mg/dL total at or above = dangerously high (supports Crigler-Najjar 1)
    "sweat_cl_mmol": 60,   # mmol/L at or above = consistent with cystic fibrosis
}


def evaluate_labs(ammonia, ammonia_unit, glucose, glucose_unit, bilirubin, bilirubin_unit, sweat):
    """A value of 0 means 'not measured'. Returns (flags, lab_text)."""
    flags, parts = [], []
    if ammonia > 0:
        value = ammonia / 1.703 if ammonia_unit == "ug/dL" else ammonia  # to umol/L
        parts.append(f"ammonia {ammonia:g} {ammonia_unit}")
        if value >= LAB_RULES["ammonia_umol"]:
            flags.append({"disease": "OTC Deficiency", "points": 3, "critical": True,
                          "text": f"Ammonia is HIGH ({value:.0f} umol/L)"})
    if glucose > 0:
        value = glucose * 18.016 if glucose_unit == "mmol/L" else glucose  # to mg/dL
        parts.append(f"glucose {glucose:g} {glucose_unit}")
        if value < LAB_RULES["glucose_mgdl"]:
            flags.append({"disease": "MCAD Deficiency", "points": 2, "critical": True,
                          "text": f"Blood glucose is LOW ({value:.0f} mg/dL)"})
    if bilirubin > 0:
        value = bilirubin / 17.1 if bilirubin_unit == "umol/L" else bilirubin  # to mg/dL
        parts.append(f"total bilirubin {bilirubin:g} {bilirubin_unit}")
        if value >= LAB_RULES["bilirubin_mgdl"]:
            flags.append({"disease": "Crigler-Najjar 1", "points": 2, "critical": True,
                          "text": f"Total bilirubin is DANGEROUSLY HIGH ({value:.1f} mg/dL)"})
    if sweat > 0:
        parts.append(f"sweat chloride {sweat:g} mmol/L")
        if sweat >= LAB_RULES["sweat_cl_mmol"]:
            flags.append({"disease": "Cystic Fibrosis", "points": 3, "critical": False,
                          "text": f"Sweat chloride is in the cystic fibrosis range ({sweat:g} mmol/L)"})
    return flags, (", ".join(parts) if parts else "none entered")


def lab_points(flags):
    points = pd.Series(0.0, index=DISEASE_NAMES)
    for f in flags:
        points[f["disease"]] += f["points"]
    return points


def show_act_now(top_disease, flags):
    critical = [f for f in flags if f["critical"]]
    lines = ["**ACT NOW: do not wait for the DNA result.**", ""]
    for f in flags:
        lines.append(f"- {f['text']}")
    lines += [
        f"- Most likely disease from symptoms and labs: **{top_disease}**",
        f"- Urgent tests to order or confirm: {CONFIRM_TEST[top_disease]}",
        "- Sepsis can look the same and must be checked at the same time",
        "- Contact the neonatal / metabolic team now",
        "- DNA sequencing confirms the diagnosis and guides family counselling; it takes days",
    ]
    (st.error if critical else st.warning)("\n".join(lines))


CONFIRM_TEST = {
    "OTC Deficiency": "plasma ammonia, plasma amino acids and urine orotic acid",
    "MSUD": "plasma amino acid profile (leucine, isoleucine, valine, alloisoleucine)",
    "Cystic Fibrosis": "sweat chloride test and immunoreactive trypsinogen",
    "Crigler-Najjar 1": "total and direct serum bilirubin",
    "MCAD Deficiency": "blood glucose and acylcarnitine profile",
}

PATHOGENIC_ADVICE = {
    "OTC Deficiency": (
        "Disease-causing OTC variant found. This is a metabolic emergency.",
        [
            "Check plasma ammonia urgently and arrange emergency metabolic / NICU care",
            "The metabolic team decides on stopping protein intake and on ammonia-lowering treatment",
            "Confirm with plasma amino acids and urine orotic acid",
            "Offer genetic counselling (X-linked: mothers may be carriers)",
        ],
    ),
    "MSUD": (
        "Disease-causing BCKDHA variant found. This is a metabolic emergency.",
        [
            "Send a plasma amino acid profile urgently (leucine and alloisoleucine)",
            "Urgent metabolic specialist and dietitian review for a leucine-restricted diet",
            "Monitor neurological status closely (feeding, tone, seizures)",
            "Offer genetic counselling",
        ],
    ),
    "Cystic Fibrosis": (
        "Disease-causing CFTR variant found.",
        [
            "Assess for bowel obstruction (meconium ileus) with urgent pediatric surgical review",
            "Confirm with a sweat chloride test",
            "Refer to a pediatric pulmonology / cystic fibrosis team; the specialist decides on enzyme therapy",
            "Offer genetic counselling",
        ],
    ),
    "Crigler-Najjar 1": (
        "Disease-causing UGT1A1 variant found. Risk of brain damage from high bilirubin.",
        [
            "Check total and direct serum bilirubin urgently",
            "The neonatal team decides on phototherapy and further treatment",
            "Refer to pediatric hepatology / metabolic specialist",
            "Offer genetic counselling",
        ],
    ),
    "MCAD Deficiency": (
        "Disease-causing ACADM variant found.",
        [
            "Check blood glucose now and avoid prolonged fasting",
            "Arrange acylcarnitine profile and metabolic specialist review",
            "Teach the family an emergency feeding plan for illness",
            "Offer genetic counselling",
        ],
    ),
}

TIER_RANK = {
    "Pathogenic": 5,
    "VUS": 4,
    "Manual review": 4,
    "Other": 3,
    "Lookup failed": 3,
    "Not in ClinVar": 2,
    "Benign": 1,
    "Outside coding region": 0,
}


def get_advice(disease, tier):
    if tier == "Pathogenic":
        return PATHOGENIC_ADVICE[disease]
    test = CONFIRM_TEST[disease]
    if tier in ("VUS", "Manual review", "Other", "Lookup failed"):
        return (
            "Meaning of this change is unclear",
            [
                f"Run confirmatory testing: {test}",
                "Repeat or confirm the sequencing in an accredited laboratory",
                "Refer for genetic counselling and re-check ClinVar later",
            ],
        )
    if tier == "Not in ClinVar":
        return (
            "Novel change, needs expert interpretation",
            [
                "Send for expert review by a clinical geneticist",
                f"Run confirmatory testing: {test}",
                "Consider a protein-impact prediction tool (see the roadmap)",
            ],
        )
    if tier == "Benign":
        return (
            "Likely common, harmless variation",
            [
                "The genetic change is an unlikely cause of the symptoms",
                f"Still consider confirmatory testing if the baby is unwell: {test}",
                "Look for non-genetic causes such as infection (sepsis)",
            ],
        )
    return (
        "Sequence matches the reference in the region submitted",
        [
            "No difference was found in the region submitted",
            "The cause may lie outside the region sequenced, or in another gene",
            f"If suspicion remains, run biochemical testing: {test}",
        ],
    )


# ----------------------------------------------------------------------
# 1. RISK SCORING
# ----------------------------------------------------------------------
def score_patient(symptoms, sex, consanguinity, family_history, lab_pts=None):
    vector = np.array([1 if s in symptoms else 0 for s in SYMPTOMS])
    raw = vector @ WEIGHTS.values
    scores = pd.Series(raw.astype(float), index=DISEASE_NAMES)
    if lab_pts is not None:
        scores = scores + lab_pts  # lab results add evidence
    if scores.sum() > 0:
        if consanguinity or family_history:
            scores[AUTOSOMAL_RECESSIVE] += 1
        if sex == "Male":
            scores["OTC Deficiency"] += 1  # X-linked: males are usually more severely affected
    total = scores.sum()
    share = (scores / total * 100).round(1) if total > 0 else scores
    return scores, share


# ----------------------------------------------------------------------
# 2. FASTA VALIDATION (no Biopython needed)
# ----------------------------------------------------------------------
def validate_fasta(text):
    """Return (sequence, header, error_message)."""
    text = text.replace("\r", "").strip()
    if not text:
        return None, None, "The file is empty."
    if not text.startswith(">"):
        return None, None, "A FASTA file must start with a '>' header line."
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    headers = [ln for ln in lines if ln.startswith(">")]
    if len(headers) != 1:
        return None, None, f"Expected exactly 1 sequence, found {len(headers)}."
    seq = "".join(ln for ln in lines if not ln.startswith(">")).upper().replace(" ", "")
    if not seq:
        return None, None, "The file has a header but no sequence."
    letters = set(seq)
    if letters & set("EFILPQ"):
        return None, None, "This looks like a protein sequence. Please upload DNA (A, C, G, T)."
    bad = letters - set("ACGTN")
    if bad:
        return None, None, f"Invalid characters in the sequence: {', '.join(sorted(bad))}"
    if not 30 <= len(seq) <= 20000:
        return None, None, f"Sequence length {len(seq)} is outside the allowed range (30 to 20,000)."
    if seq.count("N") / len(seq) > 0.10:
        return None, None, "More than 10% of the bases are N (unknown). Sequence quality is too low."
    return seq, headers[0][1:].strip(), None


# ----------------------------------------------------------------------
# 3. REFERENCE + LOCAL ALIGNMENT
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def fetch_reference(accession):
    handle = Entrez.efetch(db="nucleotide", id=accession, rettype="gb", retmode="text")
    record = SeqIO.read(handle, "genbank")
    handle.close()
    cds = next((f for f in record.features if f.type == "CDS"), None)
    if cds is None:
        raise ValueError(f"No CDS feature found in {accession}")
    return str(record.seq).upper(), record.id, int(cds.location.start), int(cds.location.end)


def make_aligner():
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 2
    aligner.mismatch_score = -3
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -2
    return aligner


def c_position(ref_pos0, cds_start, cds_end):
    if ref_pos0 < cds_start:
        return None, "5' UTR"
    if ref_pos0 >= cds_end:
        return None, "3' UTR"
    return ref_pos0 - cds_start + 1, "coding"


def deletion_hgvs(ref, s, e, vid, cds_start, cds_end):
    """Name a deletion of ref[s:e] (0-based, e exclusive) using the HGVS 3' rule.
    Returns (hgvs, region, deleted_bases, c_start)."""
    while e < len(ref) and ref[s] == ref[e]:  # slide to the 3'-most equivalent position
        s += 1
        e += 1
    deleted = ref[s:e]
    if s < cds_start or e > cds_end:
        return "", "outside coding region", deleted, None
    c1 = s - cds_start + 1
    c2 = e - cds_start
    name = f"{vid}:c.{c1}del" if e - s == 1 else f"{vid}:c.{c1}_{c2}del"
    return name, "coding", deleted, c1


def new_variant(**kw):
    base = {
        "type": "", "ref_pos": 0, "c_pos": None, "ref": "", "alt": "", "deleted": "",
        "hgvs": "", "region": "", "note": "", "tier": "", "label": "", "review": "", "link": "",
    }
    base.update(kw)
    return base


def compare_to_reference(query, ref_seq, vid, cds_start, cds_end):
    aligner = make_aligner()
    rc = str(Seq(query).reverse_complement())
    strand = "forward"
    if aligner.score(ref_seq, rc) > aligner.score(ref_seq, query):
        query, strand = rc, "reverse complement"

    aln = aligner.align(ref_seq, query)[0]
    t_blocks, q_blocks = aln.aligned
    coverage = sum(int(e - s) for s, e in q_blocks) / len(query)
    result = {"strand": strand, "coverage": coverage, "variants": [], "error": None}
    if coverage < 0.8:
        result["error"] = (
            f"Only {coverage:.0%} of the patient sequence matches this gene's reference. "
            "The file may be the wrong gene, or contain a lot of extra flanking sequence."
        )
        return result

    variants = []
    # (a) single-base differences inside aligned blocks
    for (ts, te), (qs, qe) in zip(t_blocks, q_blocks):
        for offset in range(int(te - ts)):
            ref_pos0 = int(ts) + offset
            rb, qb = ref_seq[ref_pos0], query[int(qs) + offset]
            if rb != qb and qb != "N":
                c_pos, region = c_position(ref_pos0, cds_start, cds_end)
                hgvs = f"{vid}:c.{c_pos}{rb}>{qb}" if c_pos else ""
                variants.append(new_variant(
                    type="substitution", ref_pos=ref_pos0 + 1, c_pos=c_pos,
                    ref=rb, alt=qb, hgvs=hgvs, region=region))
    # (b) insertions / deletions in the gaps between aligned blocks
    for i in range(len(t_blocks) - 1):
        t_gap = int(t_blocks[i + 1][0] - t_blocks[i][1])
        q_gap = int(q_blocks[i + 1][0] - q_blocks[i][1])
        s0 = int(t_blocks[i][1])
        if t_gap > 0 and q_gap == 0:
            hgvs, region, deleted, c1 = deletion_hgvs(ref_seq, s0, s0 + t_gap, vid, cds_start, cds_end)
            variants.append(new_variant(
                type="deletion", ref_pos=s0 + 1, c_pos=c1, deleted=deleted, hgvs=hgvs, region=region,
                note=f"deletion of {t_gap} base(s)"))
        elif q_gap > 0 and t_gap == 0:
            c_pos, region = c_position(s0, cds_start, cds_end)
            variants.append(new_variant(
                type="insertion", ref_pos=s0 + 1, c_pos=c_pos, region=region,
                note=f"insertion of {q_gap} base(s); needs manual review"))
        elif q_gap > 0 or t_gap > 0:
            c_pos, region = c_position(s0, cds_start, cds_end)
            variants.append(new_variant(
                type="complex change", ref_pos=s0 + 1, c_pos=c_pos, region=region,
                note="complex change; needs manual review"))
    variants.sort(key=lambda v: v["ref_pos"])
    result["variants"] = variants
    return result


def is_classic(disease, v):
    c = CLASSIC[disease]
    if "delete" in c:
        return v["type"] == "deletion" and v["c_pos"] == c["pos"] and v["deleted"] == c["delete"]
    return v["type"] == "substitution" and v["c_pos"] == c["pos"] and v["alt"] == c["alt"]


def blast_confirm(seq):
    """Optional remote BLAST (slow: 1 to 5 minutes)."""
    handle = NCBIWWW.qblast("blastn", "refseq_rna", seq, hitlist_size=3)
    rec = NCBIXML.read(handle)
    if not rec.alignments:
        return None
    aln = rec.alignments[0]
    hsp = aln.hsps[0]
    return {
        "hit": aln.title[:100],
        "identity_pct": round(100 * hsp.identities / hsp.align_length, 2),
        "non_identical_positions": hsp.align_length - hsp.identities,
    }


# ----------------------------------------------------------------------
# 4. CLINVAR LOOKUP
# ----------------------------------------------------------------------
def _eutils(endpoint, params):
    params = {**params, "retmode": "json", "tool": "neonatal_screening", "email": NCBI_EMAIL}
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    time.sleep(0.12 if NCBI_API_KEY else 0.4)  # stay under NCBI rate limits
    r = requests.get(EUTILS + endpoint, params=params, timeout=10)
    r.raise_for_status()
    return r.json()


def tier_from_text(text):
    t = (text or "").lower()
    if not t:
        return "Not in ClinVar"
    if "conflicting" in t:  # must come before "pathogenic"
        return "VUS"
    if "uncertain" in t:
        return "VUS"
    if "pathogenic" in t:  # includes "likely pathogenic"
        return "Pathogenic"
    if "benign" in t:  # includes "likely benign"
        return "Benign"
    return "Other"


def clinvar_terms(v, gene):
    c_part = v["hgvs"].split(":", 1)[1]
    terms = [v["hgvs"], f"{gene}[gene] AND {c_part}"]
    if v["type"] == "deletion":
        terms.append(v["hgvs"] + v["deleted"])  # e.g. ...c.1521_1523delCTT
    return tuple(terms)


@st.cache_data(ttl=3600, show_spinner=False)
def clinvar_lookup_raw(terms):
    ids = []
    for term in terms:
        ids = _eutils("esearch.fcgi", {"db": "clinvar", "term": term})["esearchresult"].get("idlist", [])
        if ids:
            break
    if not ids:
        return {"tier": "Not in ClinVar", "label": "No ClinVar record found", "review": "", "link": ""}
    uid = ids[0]
    doc = _eutils("esummary.fcgi", {"db": "clinvar", "id": uid})["result"][uid]
    cls = doc.get("germline_classification") or doc.get("clinical_significance") or {}
    label = cls.get("description", "")
    return {
        "tier": tier_from_text(label),
        "label": label or "No classification given",
        "review": cls.get("review_status", ""),
        "link": f"https://www.ncbi.nlm.nih.gov/clinvar/variation/{uid}/",
    }


def clinvar_lookup(v, gene):
    try:
        return clinvar_lookup_raw(clinvar_terms(v, gene))
    except Exception as e:  # network error, bad JSON, etc.
        return {"tier": "Lookup failed", "label": f"ClinVar lookup failed: {e}", "review": "", "link": ""}


# ----------------------------------------------------------------------
# 5. ANALYSIS PIPELINE (steps 3 to 5 together)
# ----------------------------------------------------------------------
def run_analysis(seq, disease, use_blast, progress):
    gene = DISEASES[disease]["gene"]
    ref_seq, vid, cds_s, cds_e = fetch_reference(DISEASES[disease]["accession"])
    comp = compare_to_reference(seq, ref_seq, vid, cds_s, cds_e)
    if comp["error"]:
        return {"error": comp["error"]}

    variants = comp["variants"]
    for i, v in enumerate(variants):
        if i >= 10:
            v["tier"], v["label"] = "Manual review", "Not looked up (limit of 10)"
        elif v["type"] not in ("substitution", "deletion"):
            v["tier"], v["label"] = "Manual review", v["note"]
        elif not v["hgvs"]:
            v["tier"], v["label"] = "Outside coding region", f"Change in {v['region']}"
        else:
            res = clinvar_lookup(v, gene)
            v["tier"], v["label"] = res["tier"], res["label"]
            v["review"], v["link"] = res["review"], res["link"]
        progress.progress((i + 1) / len(variants))

    worst = "None"
    if variants:
        best = max(variants, key=lambda v: TIER_RANK.get(v["tier"], 0))
        if TIER_RANK.get(best["tier"], 0) > 0:
            worst = best["tier"]

    blast = None
    blast_error = None
    if use_blast:
        try:
            blast = blast_confirm(seq)
        except Exception as e:
            blast_error = str(e)

    return {
        "error": None,
        "disease": disease,
        "gene": gene,
        "versioned_id": vid,
        "strand": comp["strand"],
        "coverage": comp["coverage"],
        "variants": variants,
        "worst_tier": worst,
        "classic_hit": any(is_classic(disease, v) for v in variants),
        "blast": blast,
        "blast_error": blast_error,
    }


# ----------------------------------------------------------------------
# 6. TEST-FILE MAKER (builds correct and mutated DNA from the real reference)
# ----------------------------------------------------------------------
def make_test_fasta(disease, mutated):
    """Return (fasta_text, error). Uses a 300-base window around the classic variant."""
    c = CLASSIC[disease]
    ref_seq, vid, cds_s, cds_e = fetch_reference(DISEASES[disease]["accession"])
    idx = cds_s + c["pos"] - 1  # 0-based index of c.<pos>
    if "delete" in c:
        found = ref_seq[idx: idx + len(c["delete"])]
        expected = c["delete"]
    else:
        found = ref_seq[idx]
        expected = c["ref"]
    if found != expected:
        return None, (
            f"The reference at c.{c['pos']} is '{found}', but your PDF says '{expected}'. "
            f"Check the variant {c['text']} for {disease} before using it."
        )
    start, end = max(idx - 150, 0), idx + 150
    window = ref_seq[start:end]
    if mutated:
        k = idx - start
        if "delete" in c:
            window = window[:k] + window[k + len(c["delete"]):]
        else:
            window = window[:k] + c["alt"] + window[k + 1:]
    label = f"{disease.replace(' ', '_')}_{'mutated' if mutated else 'normal'}_{vid}"
    lines = [window[i: i + 60] for i in range(0, len(window), 60)]
    return ">" + label + "\n" + "\n".join(lines) + "\n", None


# ----------------------------------------------------------------------
# 7. DISPLAY HELPERS
# ----------------------------------------------------------------------
def show_banner(tier):
    if tier == "Pathogenic":
        st.error("PATHOGENIC variant found. Urgent specialist review is suggested.")
    elif tier in ("VUS", "Manual review", "Other", "Lookup failed"):
        st.warning("VARIANT OF UNCERTAIN SIGNIFICANCE or needs review. Confirmatory testing is suggested.")
    elif tier == "Not in ClinVar":
        st.info("NOVEL change, not in ClinVar. Expert interpretation is needed.")
    elif tier == "Benign":
        st.success("BENIGN. The change is a common population variation. Look for other causes.")
    else:
        st.success("No difference from the reference sequence was found in the region submitted.")


def build_report(patient, analysis, headline, actions):
    lines = [
        "NEONATAL GENETIC DISORDER SCREENING - PROTOTYPE REPORT",
        "Educational prototype. Not for clinical use.",
        "",
        f"Patient ID: {patient['id']}",
        f"Age: {patient['age_hours']} hours | Sex: {patient['sex']}",
        f"Consanguinity: {patient['consanguinity']} | Family history: {patient['family_history']}",
        f"Symptoms: {', '.join(patient['symptoms'])}",
        f"Labs: {patient.get('lab_text', 'none entered')}",
        "",
        f"Disease checked: {analysis['disease']}",
        f"Gene checked: {analysis['gene']} ({analysis['versioned_id']})",
        f"Overall result: {analysis['worst_tier']}",
        "",
        "Variants:",
    ]
    if analysis["variants"]:
        for v in analysis["variants"]:
            lines.append(f"- {v['hgvs'] or v['type']} | {v['tier']} | {v['label']}")
    else:
        lines.append("- none")
    lines += ["", f"Suggested clinical follow-up: {headline}"] + [f"- {a}" for a in actions]
    return "\n".join(lines)


# ----------------------------------------------------------------------
# 8. PAGE
# ----------------------------------------------------------------------
st.set_page_config(page_title="Neonatal Genetic Screening", layout="wide")
st.title("Neonatal Genetic Disorder Screening Support System")
st.warning("Educational prototype. Not for clinical use. Do not enter real patient data.")

tab_intake, tab_risk, tab_seq, tab_result, tab_test = st.tabs(
    ["1. Intake", "2. Risk", "3. Sequence", "4. Result", "5. Test files"]
)

# ---------- TAB 1: INTAKE ----------
with tab_intake:
    with st.form("intake_form"):
        patient_id = st.text_input("Baseline patient ID")
        c1, c2 = st.columns(2)
        age_value = c1.number_input("Age", min_value=0, value=0, step=1)
        age_unit = c2.radio("Age unit", ["Hours", "Days"], horizontal=True)
        sex = st.radio("Sex of the baby", ["Male", "Female", "Unknown"], horizontal=True)
        consanguinity = st.radio("Consanguinity present?", ["No", "Yes"], horizontal=True)
        family_history = st.radio(
            "Family history of metabolic / genetic disease or unexplained early infant deaths?",
            ["No", "Yes"],
            horizontal=True,
        )
        st.markdown("**Lab values (optional). Leave at 0 if not measured.**")
        l1, l2, l3, l4 = st.columns(4)
        ammonia = l1.number_input("Ammonia", min_value=0.0, value=0.0, step=1.0)
        ammonia_unit = l1.radio("Ammonia unit", ["umol/L", "ug/dL"], horizontal=True)
        glucose = l2.number_input("Blood glucose", min_value=0.0, value=0.0, step=0.1)
        glucose_unit = l2.radio("Glucose unit", ["mg/dL", "mmol/L"], horizontal=True)
        bilirubin = l3.number_input("Total bilirubin", min_value=0.0, value=0.0, step=0.1)
        bilirubin_unit = l3.radio("Bilirubin unit", ["mg/dL", "umol/L"], horizontal=True)
        sweat = l4.number_input("Sweat chloride (mmol/L)", min_value=0.0, value=0.0, step=1.0)
        selected = st.multiselect("Symptoms seen", SYMPTOMS)
        submitted = st.form_submit_button("Run risk assessment")

    if submitted:
        problems = []
        if not patient_id.strip():
            problems.append("Enter a patient ID.")
        if age_value <= 0:
            problems.append("Age must be greater than 0.")
        if not selected:
            problems.append("Select at least one symptom.")
        if problems:
            for p in problems:
                st.error(p)
        else:
            age_hours = age_value * 24 if age_unit == "Days" else age_value
            flags, lab_text = evaluate_labs(
                ammonia, ammonia_unit, glucose, glucose_unit, bilirubin, bilirubin_unit, sweat
            )
            scores, share = score_patient(
                selected, sex, consanguinity == "Yes", family_history == "Yes", lab_points(flags)
            )
            st.session_state["lab_flags"] = flags
            st.session_state["patient"] = {
                "id": patient_id.strip(),
                "age_hours": int(age_hours),
                "sex": sex,
                "consanguinity": consanguinity,
                "family_history": family_history,
                "symptoms": selected,
                "lab_text": lab_text,
            }
            st.session_state["scores"] = scores
            st.session_state["share"] = share
            st.session_state["analysis"] = None
            st.success("Saved. Open the '2. Risk' tab.")

# ---------- TAB 2: RISK ----------
with tab_risk:
    if "patient" not in st.session_state:
        st.info("Complete Step 1 first.")
    else:
        scores = st.session_state["scores"]
        share = st.session_state["share"]
        if scores.sum() == 0:
            st.warning("Insufficient symptoms to rank the diseases. Add more symptoms in Step 1.")
            st.session_state["target"] = None
        else:
            top_now = share.sort_values(ascending=False).index[0]
            show_act_now(top_now, st.session_state.get("lab_flags", []))
            st.subheader("Relative risk share (%)")
            st.bar_chart(share)
            st.caption("A relative ranking from your symptom weights, not a true probability.")
            ranked = share.sort_values(ascending=False).index.tolist()
            tied = share[share == share.max()].index.tolist()
            if len(tied) > 1:
                st.warning(f"Tie between: {', '.join(tied)}. Choose the one to validate below.")
            target = st.selectbox("Disease to validate in Phase 2", ranked, index=0)
            st.session_state["target"] = target
            info = DISEASES[target]
            st.write(
                f"**Target:** {target} | **Gene:** {info['gene']} | **Accession:** {info['accession']} | "
                f"**Inheritance:** {info['inheritance']} | **Typical onset:** {info['onset']}"
            )
            if target == "MSUD":
                st.caption("MSUD can also be caused by BCKDHB or DBT. This prototype checks BCKDHA only.")

# ---------- TAB 3: SEQUENCE ----------
with tab_seq:
    target = st.session_state.get("target")
    if not target:
        st.info("Complete Steps 1 and 2 first.")
    else:
        st.write(f"Upload the patient's DNA for **{DISEASES[target]['gene']}** ({target}).")
        uploaded = st.file_uploader("Patient FASTA (.fasta, .fa, .txt)", type=["fasta", "fa", "txt"])
        if uploaded is not None:
            try:
                text = uploaded.getvalue().decode("utf-8")
            except UnicodeDecodeError:
                text = ""
                st.error("This file is not plain text. Please upload a FASTA file.")
            if text:
                seq, header, err = validate_fasta(text)
                if err:
                    st.error(err)
                else:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Length (bases)", len(seq))
                    m2.metric("GC content", f"{gc_fraction(seq) * 100:.1f}%")
                    m3.metric("Header", header[:25] + ("..." if len(header) > 25 else ""))
                    st.code(seq[:60] + ("..." if len(seq) > 60 else ""))
                    use_blast = st.checkbox("Also run remote NCBI BLAST to confirm (slow, 1 to 5 minutes)")

                    if st.button("Run sequence analysis", type="primary"):
                        progress = st.progress(0.0)
                        try:
                            with st.spinner("Fetching reference, aligning and checking ClinVar..."):
                                outcome = run_analysis(seq, target, use_blast, progress)
                        except Exception as e:
                            outcome = {"error": f"Could not complete the analysis: {e}"}
                        progress.empty()
                        if outcome["error"]:
                            st.error(outcome["error"])
                        else:
                            if outcome["blast_error"]:
                                st.warning(f"BLAST confirmation failed: {outcome['blast_error']}")
                            if len(outcome["variants"]) > 10:
                                st.warning("More than 10 differences found. Only the first 10 were looked up in ClinVar.")
                            st.session_state["analysis"] = outcome
                            st.success("Analysis complete. Open the '4. Result' tab.")

# ---------- TAB 4: RESULT ----------
with tab_result:
    analysis = st.session_state.get("analysis")
    if "patient" not in st.session_state:
        st.info("Complete Steps 1 to 3 first.")
    elif not analysis:
        st.info("Upload a FASTA file and run the analysis in Step 3.")
    else:
        patient = st.session_state["patient"]
        disease = analysis["disease"]
        current = st.session_state.get("target")
        if current and current != disease:
            st.warning(f"This result is for {disease}. You have since selected {current}; re-run Step 3 to update.")

        st.subheader(f"Patient {patient['id']} | {patient['age_hours']} hours old | sex: {patient['sex']}")
        show_banner(analysis["worst_tier"])

        k1, k2, k3 = st.columns(3)
        k1.metric("Disease checked", disease)
        k2.metric("Gene checked", analysis["gene"])
        k3.metric("Differences found", len(analysis["variants"]))
        st.caption(
            f"Reference {analysis['versioned_id']} | strand used: {analysis['strand']} | "
            f"coverage: {analysis['coverage']:.0%}"
        )

        if analysis["classic_hit"]:
            st.error(
                f"The representative variant for {disease}, {CLASSIC[disease]['text']}, was detected. "
                "A single sequence cannot show whether it is on one or both copies of the gene."
            )

        if analysis["variants"]:
            df = pd.DataFrame(
                [
                    {
                        "Position (reference)": v["ref_pos"],
                        "Change": v["hgvs"] or v["type"],
                        "Region": v["region"],
                        "ClinVar tier": v["tier"],
                        "Classification": v["label"],
                        "Review status": v["review"],
                        "ClinVar link": v["link"],
                    }
                    for v in analysis["variants"]
                ]
            )
            st.dataframe(
                df,
                hide_index=True,
                column_config={"ClinVar link": st.column_config.LinkColumn("ClinVar link")},
            )

        if analysis["blast"]:
            b = analysis["blast"]
            st.info(
                f"NCBI BLAST top hit: {b['hit']} | identity {b['identity_pct']}% | "
                f"non-identical positions: {b['non_identical_positions']}"
            )

        headline, actions = get_advice(disease, analysis["worst_tier"])
        st.subheader("Suggested clinical follow-up")
        st.write(f"**{headline}**")
        for a in actions:
            st.write(f"- {a}")

        st.download_button(
            "Download report (.txt)",
            build_report(patient, analysis, headline, actions),
            file_name=f"report_{patient['id']}.txt",
            mime="text/plain",
        )

# ---------- TAB 5: TEST FILES ----------
with tab_test:
    st.write(
        "Make test DNA files from the real NCBI reference. The mutated file carries the representative "
        "variant from your PDF; the normal file has none. This also checks that the PDF's variant matches "
        "the real reference."
    )
    test_disease = st.selectbox("Disease", DISEASE_NAMES, key="test_disease")
    st.caption(f"Variant: {CLASSIC[test_disease]['text']}")
    if st.button("Create test files"):
        try:
            with st.spinner("Fetching reference from NCBI..."):
                bad_text, err1 = make_test_fasta(test_disease, True)
                ok_text, err2 = make_test_fasta(test_disease, False)
            err = err1 or err2
            if err:
                st.error(err)
            else:
                st.session_state["test_files"] = (test_disease, bad_text, ok_text)
        except Exception as e:
            st.error(f"Could not fetch the reference: {e}")
    tf = st.session_state.get("test_files")
    if tf and tf[0] == test_disease:
        d1, d2 = st.columns(2)
        d1.download_button("Download MUTATED test file", tf[1], file_name=f"{test_disease}_mutated.fasta")
        d2.download_button("Download NORMAL test file", tf[2], file_name=f"{test_disease}_normal.fasta")

st.divider()
st.caption("Educational prototype. Not for clinical use. Results must be confirmed by an accredited laboratory.")