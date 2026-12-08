"""Write a seeded, synthetic CHAMPS release in UW's raw input format, so the whole
pipeline can run before (and beside) real data. Nothing here is real.

The release holds the 13 files UW's CHAMPSDatasetBuilder reads, with the file
and column names of UW's data.py and pipeline.yaml (commit 1edb583). Of the
in-cohort SYN-dddd cases exactly n (default 1,260) have a narrative of at
least 30 characters, so UW's split (test_size 0.2, stratified on the UC
string) has n/5 = 252 test cases. Every cause label has a row in CODA's
group_to_icd10.tsv or paper_to_icd10.tsv. The same seed gives the same bytes.

    python make_synthetic.py --out DIR [--seed 0] [--n 1260]
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import sys
from pathlib import Path

COHORT_AGES = ("Infant (28 days to less than 12 months)",
               "Child (12 months to less than 60 Months)")  # pipeline.yaml include_age_groups
AGE_DAYS = {COHORT_AGES[0]: (28, 364), COHORT_AGES[1]: (365, 1824),
            "Death in the first 24 hours": (0, 0), "Early Neonate (1 to 6 days)": (1, 6),
            "Late Neonate (7 to 27 days)": (7, 27)}
OTHER_AGES = tuple(a for a in AGE_DAYS if a not in COHORT_AGES)
SITES = ("ET", "KE", "SL", "ZA")
NARRATIVE_COL = "id10476_deid"                   # pipeline.yaml data.narrative_column
ABS = "ClinicalAbstraction/ChildAbst/"           # pipeline.yaml clinical_abstraction_dir
FILES = {  # UW's 13 paths under data.root_dir (data.py:573-744, pipeline.yaml data.*)
    "va": "CHAMPS_deid_verbal_autopsy.csv",
    "va_dict": "Columns_1_2_CHAMPS_VA_variable_dictionary.csv",
    "demo": "CHAMPS_deid_basic_demographics.csv",
    "demo_dict": "CHAMPS_demographics_variable_dictionary.csv",
    "decode": "CHAMPS_deid_decode_results.csv",
    "lab": "CHAMPS_deid_lab_results.csv",
    "tac": "CHAMPS_deid_tac_results.csv",
    **{f"abs_v{v}": f"{ABS}CHAMPS_deid_child_abstraction_v{v}.csv" for v in (1, 2)},
    **{f"absdict_v{v}": f"{ABS}CHAMPS_ChildAbstraction_data_dictionary_v{v}.csv" for v in (1, 2)},
    **{f"allow_v{v}": f"{ABS}CHAMPS_child_abstraction_v{v}_clinical.csv" for v in (1, 2)},
}

LRI, DIA, MEN, MAL = ("Lower respiratory infections", "Diarrheal Diseases",
                      "Meningitis/Encephalitis", "Malnutrition")
FLUID = "Other disorders of fluid, electrolyte and acid-base balance"  # a comma inside a label
# UC strings and their narrative-case weights (sum 1,260: the counts at n=1260;
# every stratum has 2+, so UW's split stays stratified).
UC_MIX = ((MAL, 226), ("Malaria", 176), (LRI, 164), ("Congenital birth defects", 113), (DIA, 113),
          ("HIV", 101), ("Sepsis", 88), ("Undetermined", 50), ("Injury", 43),
          ("Sickle cell disorders", 38), ("Other", 34), (MEN, 34), ("Tuberculosis", 34),
          ("Measles", 22), ("Rabies", 12), ("Syphilis", 8), ("Epilepsy", 4))
N_SHORT, N_OUT = 931, 150   # per 1,260 narrative cases: in-cohort dropped, out-of-cohort ages
OUT_CAUSES = ("Neonatal sepsis", "Perinatal asphyxia/hypoxia",
              "Neonatal preterm birth complications", "Congenital birth defects")
COMORBID = {
    MAL: (LRI, DIA, "Sepsis", "Anemias", "Tuberculosis"), "Malaria": ("Anemias", "Sepsis", MAL),
    LRI: ("Sepsis", MAL, FLUID), "Congenital birth defects": ("Sepsis", LRI, "Syphilis"),
    DIA: (FLUID, MAL, "Sepsis"), "HIV": (LRI, "Tuberculosis", MAL, DIA),
    "Sepsis": (MAL, LRI, "Anemias"), "Sickle cell disorders": ("Anemias", "Malaria", "Sepsis"),
    MEN: ("Sepsis", "Epilepsy"), "Tuberculosis": (MAL, "HIV", LRI), "Measles": (LRI, MAL, DIA),
    "Other": ("Epilepsy",), "Undetermined": (), "Rabies": (),
}
DEFAULT_COMORBID = ("Sepsis", LRI)

SIGNS = {
    "malnutrition": ("was very thin and stopped growing", "had swollen feet"),
    "malaria": ("had a high fever with shivering", "had fits before death"),
    "lower respiratory infections": ("had a cough and fast breathing", "had chest indrawing"),
    "congenital birth defects": ("was born with a swelling on the back", "had a large head"),
    "diarrheal diseases": ("had watery stools many times a day", "had sunken eyes"),
    "hiv": ("had been sick for many months", "had mouth sores that did not heal"),
    "sepsis": ("had a fever and became very weak", "stopped feeding and felt cold"),
    "injury": ("fell into a pit latrine", "was burned by hot water"),
    "sickle cell disorders": ("had painful swollen hands", "had yellow eyes"),
    "meningitis/encephalitis": ("had a stiff neck", "would not wake up"),
    "tuberculosis": ("coughed for more than a month", "had night sweats"),
    "measles": ("had a rash all over the body", "had red eyes and a cough"),
    "rabies": ("was bitten by a dog weeks earlier", "became afraid of water"),
    "anemias": ("looked very pale", "tired quickly"),
}
GENERIC = ("was unwell for a short time", "became weak and sleepy")
PLACES = ("a health centre", "the district hospital", "a traditional healer")
DIED = ("at home", "on the way to hospital", "in hospital")
# In-cohort cases UW drops for want of a narrative: no VA row (None), blank,
# short, 29 characters, or 30+ characters only before UW strips the spaces.
SHORT = (None, "", "", "", "", "Died at home.", "Fever, then death.",
         "The child died at home today.", "   Died at home after a fever.      ")

# (variable, description with HTML as in CHAMPS' dictionary, labels making "yes" likely)
VA_ITEMS = (
    ("id10147", "<b>Did (s)he have a fever?</b>", ("Malaria", "Sepsis", MEN, "Measles")),
    ("id10153", "Did (s)he have a <i>cough</i>?", (LRI, "Tuberculosis", "Measles")),
    ("id10166", "Did (s)he have fast breathing?", (LRI,)),
    ("id10172", "Was the lower chest wall <u>pulled in</u> when breathing?", (LRI,)),
    ("id10181", "Did (s)he have more loose or liquid stools than usual?", (DIA, "HIV")),
    ("id10188", "Did (s)he vomit?", (DIA, "Malaria")),
    ("id10219", '<span class="q">Did (s)he have convulsions?</span>', ("Malaria", MEN)),
    ("id10208", "Did (s)he have a stiff neck?", (MEN,)),
    ("id10233", "Did (s)he have a skin rash?", ("Measles",)),
    ("id10244", "Was (s)he severely thin or wasted?", (MAL, "HIV", "Tuberculosis")),
    ("id10249", "Did (s)he have swollen feet?", (MAL,)),
    ("id10268", "Did (s)he look pale?", ("Malaria", "Sickle cell disorders", "Anemias")),
    ("id10077", "Did (s)he suffer an injury or accident that led to death?", ("Injury",)),
    ("id10098", "Was (s)he bitten by an animal?", ("Rabies",)),
    ("id10370", "Was (s)he born with a visible malformation?", ("Congenital birth defects",)),
)
AGE_VAR = ("id10019_age_days", "<b>Age</b> at death (days)")  # UW keeps age answers raw
FREE_VAR = ("id10436", "<i>Anything else the respondent wanted to say</i> (free text)")

# (column, label making it positive, value style); prefixes from pipeline.yaml.
# HIV_DNA_PCR_CH00259 and lung_SYNV_1 are in neither map, and bld_CH00272_ch00209 hits UW's
# bld_ TAC-prefix branch first (data.py:308-320), so UW shows all three raw.
LAB = (("Mal_rapid_CH00273", "Malaria", "posneg"), ("TB_CH00278", "Tuberculosis", "posneg"),
       ("Mal_thick_CH00274_CH00593_qty", "Malaria", "qty"), ("HIV_DNA_PCR_CH00259", "HIV", "01"),
       ("csf_CH00272_ch00182", MEN, "01"), ("bld_CH00272_ch00209", "Sepsis", "01"))
TAC = (("lung_STPN_2", LRI, "01"), ("NP_OP_STPN_2", LRI, "01"), ("bld_KLPN_1", "Sepsis", "01"),
       ("bld_sp_PLFA_1", "Malaria", "ct"), ("CSF_NMEN_1", MEN, "01"),
       ("rect_swab_ROTA_1", DIA, "01"), ("lung_SYNV_1", None, "01"))

YN, PN = "1, Yes | 0, No | 99, Unknown", "1, Positive | 2, Negative"
REDCAP = ("Variable / Field Name", "Form Name", "Section Header", "Field Type", "Field Label",
          "Choices, Calculations, OR Slider Labels", "Field Note")
FEVER = ("Malaria", "Sepsis", MEN)
ABS_FIELDS = {  # (field, label, REDCap choices, labels making it "yes" | (lo, hi) | notes)
    1: (("admit_fever", "Fever at admission", YN, FEVER),
        ("resp_distress", "<b>Respiratory distress</b>", YN, (LRI,)),
        ("muac_cm", "MUAC (cm)", "", (10.0, 15.0)),
        ("rdt_result", "Malaria RDT result", f"{PN} | 3, Not done", ("Malaria",)),
        ("hiv_status", "HIV status", f"{PN} | 99, Unknown", ("HIV",)),
        ("dehydration", "Signs of dehydration", YN, (DIA,)),
        ("clin_notes", "Clinical summary", "", "notes")),
    # fever_admit repeats v1's label: a case in both versions gets UW's '(col)' suffix
    2: (("fever_admit", "Fever at admission", YN, FEVER),
        ("resp_distress", "<b>Respiratory distress</b>", YN, (LRI,)),
        ("weight_kg", "Weight (kg)", "", (3.0, 18.0)),
        ("convulsions", "Convulsions before death", YN, ("Malaria", MEN)),
        ("clin_notes", "Clinical summary", "", "notes")),
}


def apportion(weights, total):
    raw = [w * total / sum(weights) for w in weights]
    out = [int(r) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: out[i] - raw[i])[:total - sum(out)]:
        out[i] += 1
    return out


def signs(label):
    return SIGNS.get(label.lower(), GENERIC)


def csv_text(header, rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue()


def narrative(rng, c):
    """30+ characters, or one of SHORT for an in-cohort case UW must drop;
    out-of-cohort cases have one 60% of the time."""
    if c["kind"] == "short":
        return rng.choice(SHORT)
    if c["kind"] == "out" and rng.random() < 0.4:
        return ""
    s = [f"The respondent said the child {rng.choice(signs(c['chain'][0]))}."]
    s += [f"Later the child {rng.choice(signs(label))}." for label in c["chain"][1:]]
    s += [f"The family went to {rng.choice(PLACES)}.", f"The child died {rng.choice(DIED)}."]
    return " ".join(s)


def make_cases(rng, n):
    weights = [w for _, w in UC_MIX]
    kinds = []
    for (uc, _), k, m in zip(UC_MIX, apportion(weights, n), apportion(weights, n * N_SHORT // 1260)):
        kinds += [("narr", uc)] * k + [("short", uc)] * m
    kinds += [("out", OUT_CAUSES[i % len(OUT_CAUSES)]) for i in range(n * N_OUT // 1260)]
    if len(kinds) > 9999:
        raise SystemExit("refusing: --n is too large for SYN-dddd IDs")
    ids = [f"SYN-{i:04d}" for i in range(1, len(kinds) + 1)]
    rng.shuffle(ids)
    cases = []
    for cid, (kind, uc) in zip(ids, kinds):
        k = rng.choices((1, 2, 3, 4), weights=(30, 35, 25, 10))[0]
        pool = COMORBID.get(uc, DEFAULT_COMORBID)
        r = rng.random()
        c = {"id": cid, "kind": kind,
             "age": rng.choice(OTHER_AGES if kind == "out" else COHORT_AGES),
             "site": rng.choice(SITES), "sex": rng.choice(("Male", "Female")),
             "mits": rng.random() < 0.9,  # abstraction: ~63% of cases, ~10% of those in v1 and v2
             "abs": () if r >= 0.63 else (1,) if r < 0.35 else (2,) if r < 0.57 else (1, 2),
             "chain": [uc] + rng.sample(pool, min(k - 1, len(pool)))}
        c["narrative"] = narrative(rng, c)
        cases.append(c)
    return sorted(cases, key=lambda c: c["id"])


def va_answer(rng, chain, raisers, p_missing):
    r = rng.random()
    if r < p_missing:
        return ""
    if r < p_missing + 0.03:
        return "dk" if r < p_missing + 0.02 else "Unknown"   # UW drops both
    hit = any(label in raisers for label in chain)
    return "yes" if rng.random() < (0.8 if hit else 0.1) else "no"


def mits_value(rng, chain, cause, style):
    if rng.random() < 0.12:
        return ""
    hit = (cause in chain and rng.random() < 0.85) or rng.random() < 0.04
    if style == "qty":
        return rng.randint(200, 90000) if hit else 0
    if style == "posneg":
        return "Positive" if hit else "Negative"
    if style == "ct" and hit and rng.random() < 0.3:
        return round(rng.uniform(24, 38), 1)          # a Ct value: UW keeps only yes/no
    return int(hit)


def abs_value(rng, c, field):
    _, _, choices, how = field
    if how == "notes":
        return f"Admitted; the child {rng.choice(signs(c['chain'][0]))}."
    if rng.random() < 0.15:
        return ""
    if not choices:
        return round(rng.uniform(*how), 1)
    if "99," in choices and rng.random() < 0.05:
        return "99"                                    # 'Unknown': UW drops it
    hit = any(label in how for label in c["chain"]) and rng.random() < 0.85 or rng.random() < 0.08
    return "1" if hit else ("2" if "2," in choices else "0")


def release_files(rng, cases):
    """The 13 files as {FILES key: text}."""
    f = {}
    va_dict = [(NARRATIVE_COL, "Narrative of the death (de-identified)"), AGE_VAR,
               *((v, d) for v, d, _ in VA_ITEMS), FREE_VAR]
    f["va_dict"] = csv_text(("variable_name", "description"), va_dict)
    f["va"] = csv_text(["champs_deid", *(v for v, _ in va_dict)],
                       [[c["id"], c["narrative"], rng.randint(*AGE_DAYS[c["age"]]),
                         *(va_answer(rng, c["chain"], raisers, 0.1) for _, _, raisers in VA_ITEMS),
                         f"The mother added: the child {rng.choice(signs(c['chain'][-1]))}."]
                        for c in cases if c["narrative"] is not None])
    demo = [("age_group", "Age group at death"), ("site_iso_code", "CHAMPS site (country code)"),
            ("sex", "Sex of the child")]
    f["demo_dict"] = csv_text(("variable_name", "description"), demo)
    f["demo"] = csv_text(["champs_deid", *(v for v, _ in demo)],
                         [[c["id"], c["age"], c["site"], c["sex"]] for c in cases])
    groups = ["UC", "IC", *(f"Morbid_Cond_{i:02d}" for i in range(1, 9))]
    f["decode"] = csv_text(["champs_deid", *(f"{g}_champs_group_desc" for g in groups)],
                           [[c["id"], *(c["chain"] + [""] * 10)[:10]] for c in cases])
    for key, cols in (("lab", LAB), ("tac", TAC)):
        f[key] = csv_text(["champs_deid", *(n for n, _, _ in cols)],
                          [[c["id"], *(mits_value(rng, c["chain"], cause, style)
                                       for _, cause, style in cols)]
                           for c in cases if c["mits"]])
    for v in (1, 2):
        fields = ABS_FIELDS[v]
        f[f"abs_v{v}"] = csv_text(["champs_deid", *(fl[0] for fl in fields)],
                                  [[c["id"], *(abs_value(rng, c, fl) for fl in fields)]
                                   for c in cases if v in c["abs"]])
        dict_rows = [("champs_deid", "child_abstraction", "", "text", "CHAMPS ID", "", "")]
        dict_rows += [(n, "child_abstraction", "", "radio" if ch else "notes" if how == "notes"
                       else "text", label, ch, "") for n, label, ch, how in fields]
        # REDCap exports often start with a BOM; UW strips it (data.py:174)
        f[f"absdict_v{v}"] = ("﻿" if v == 2 else "") + csv_text(REDCAP, dict_rows)
        f[f"allow_v{v}"] = csv_text(("variable_name",), [(fl[0],) for fl in fields])
    return f


def make_release(out: Path, seed: int = 0, n: int = 1260) -> list:
    """Write the release into ``out`` (new or empty); return the written paths."""
    out = Path(out)
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise SystemExit("refusing to write: --out is not a new or empty folder")
    rng = random.Random(seed)
    written = []
    for key, text in release_files(rng, make_cases(rng, n)).items():
        (out / FILES[key]).parent.mkdir(parents=True, exist_ok=True)
        (out / FILES[key]).write_text(text, encoding="utf-8")
        written.append(FILES[key])
    return sorted(written)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=1260, help="cases with a narrative (test = n/5)")
    args = ap.parse_args(argv)
    files = make_release(args.out, args.seed, args.n)
    print(f"wrote {len(files)} synthetic files for {args.n} narrative cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
