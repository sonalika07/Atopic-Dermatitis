"""
adv2_utils.py  -  shared functions for the AD cross-species reanalysis (v2)
===========================================================================

Every notebook in Codes_v2 imports this module. Keep it in the same Drive folder as the notebooks.

Methods implemented here, with their primary references:
  * GEO series-matrix / platform parsing ........ Barrett et al. 2013, Nucleic Acids Res 41:D991
  * GEO2R log2-transformation rule ............... GEO2R script (NCBI GEO); Davis & Meltzer 2007 (GEOquery)
  * Quantile normalisation ....................... Bolstad et al. 2003, Bioinformatics 19:185
  * Probe -> gene collapsing (max mean) .......... Miller et al. 2011, BMC Bioinformatics 12:322
  * Independent intensity filtering .............. Bourgon et al. 2010, PNAS 107:9546
  * filterByExpr-type count filtering ............ Chen, Lun & Smyth 2016, F1000Research 5:1438
  * TMM normalisation ............................ Robinson & Oshlack 2010, Genome Biol 11:R25
  * voom precision weights ....................... Law et al. 2014, Genome Biol 15:R29
  * limma linear model + empirical Bayes ......... Smyth 2004, Stat Appl Genet Mol Biol 3:3; Ritchie et al. 2015, NAR 43:e47
  * Hedges' g and its variance ................... Hedges 1981; Borenstein et al. 2009 (Introduction to Meta-Analysis)
  * DerSimonian-Laird random effects ............. DerSimonian & Laird 1986, Control Clin Trials 7:177
  * Multicohort effect-size framework + LOO ...... Khatri et al. 2013 J Exp Med 210:2205; Sweeney et al. 2015
                                                   Sci Transl Med 7:287ra71; Haynes et al. 2017 PSB 22:144
  * Fisher's combined one-sided p (up / down) .... Fisher 1932; as implemented in MetaIntegrator (Haynes 2017)
  * Benjamini-Hochberg FDR ....................... Benjamini & Hochberg 1995, JRSS-B 57:289
  * pi-score ranking ............................. Xiao et al. 2014, Bioinformatics 30:801
  * Ensembl Compara orthologues .................. Vilella et al. 2009, Genome Res 19:327; Martin et al. 2023, NAR
  * RRHO / RRHO2 ................................. Plaisier et al. 2010 NAR 38:e169; Cahill et al. 2018 Sci Rep 8:9588
  * Comparing dependent correlations ............. Meng, Rosenthal & Rubin 1992, Psychol Bull 111:172

All functions are deterministic given SEED.
"""
from __future__ import annotations

import gzip
import io
import json
import math
import os
import platform
import re
import sys
import time
import warnings
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import special, stats

__version__ = "2.3.0"
SEED = 20261015

# ════════════════════════════════════════════════════════════════════════════
# 1. PATHS AND FOLDERS
# ════════════════════════════════════════════════════════════════════════════
DEFAULT_ROOT = "/content/drive/MyDrive/Research/Atopic Dermatitis/Research Paper"


def project_root() -> str:
    """Project root = environment variable AD_PROJECT_ROOT if set, else the Drive default."""
    return os.environ.get("AD_PROJECT_ROOT", DEFAULT_ROOT)


def out_root() -> str:
    return os.path.join(project_root(), "Results_v2")


def cache_dir() -> str:
    d = os.path.join(out_root(), "_download_cache")
    os.makedirs(d, exist_ok=True)
    return d


def nb_dirs(nb: str) -> Dict[str, str]:
    """Create and return the standard output folders for one notebook."""
    base = os.path.join(out_root(), nb)
    dirs = {k: os.path.join(base, k) for k in ["Tables", "Figures", "Supplementary_Files", "Logs", "QC"]}
    dirs["base"] = base
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


def require_file(path: str, hint: str = "") -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required input not found:\n  {path}\n{hint}")
    return path


# ════════════════════════════════════════════════════════════════════════════
# 2. RUN RECORD (software versions, parameters, date)
# ════════════════════════════════════════════════════════════════════════════
def session_info(extra: Optional[dict] = None) -> dict:
    mods = {}
    for m in ["numpy", "pandas", "scipy", "statsmodels", "matplotlib", "seaborn", "gseapy", "gprofiler", "requests"]:
        try:
            mod = __import__(m)
            mods[m] = getattr(mod, "__version__", "unknown")
        except Exception:
            mods[m] = "not installed"
    info = {
        "run_date": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "adv2_utils": __version__,
        "seed": SEED,
        "packages": mods,
        "project_root": project_root(),
    }
    if extra:
        info.update(extra)
    return info


def write_json(obj, path: str):
    def _conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (set, tuple)):
            return list(o)
        if isinstance(o, (pd.Timestamp, datetime)):
            return o.isoformat()
        return str(o)

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_conv)


def log(msg: str, logfile: Optional[str] = None):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line)
    if logfile:
        with open(logfile, "a") as f:
            f.write(line + "\n")


# ════════════════════════════════════════════════════════════════════════════
# 3. DOWNLOADS (with retries and a local cache)
# ════════════════════════════════════════════════════════════════════════════
GEO_FTP = "https://ftp.ncbi.nlm.nih.gov/geo"
GEO_DL = "https://www.ncbi.nlm.nih.gov/geo/download/?"
GEO_ACC = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"


def _http_fetch(url: str, timeout: int = 300) -> bytes:
    """Low-level GET. Raises on HTTP errors. (Separated so it can be replaced in offline tests.)"""
    import requests

    r = requests.get(url, timeout=timeout, headers={"User-Agent": "AD-v2-reanalysis/2.0 (academic)"})
    r.raise_for_status()
    return r.content


def http_get(url: str, cache_name: Optional[str] = None, retries: int = 4, sleep: float = 3.0) -> bytes:
    """GET with retries. If cache_name is given the payload is cached in Results_v2/_download_cache."""
    path = os.path.join(cache_dir(), cache_name) if cache_name else None
    if path and os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            data = f.read()
        if not _looks_like_html_block(data, url):
            return data
        os.remove(path)  # a CAPTCHA / error page was cached by an older version - discard it
    last = None
    for i in range(retries):
        try:
            data = _http_fetch(url)
            if _looks_like_html_block(data, url):
                raise IOError("server returned an HTML page (CAPTCHA / rate limit) instead of the file")
            if path:
                with open(path, "wb") as f:
                    f.write(data)
            return data
        except Exception as e:  # noqa
            last = e
            time.sleep(sleep * (i + 1))
    raise RuntimeError(f"Download failed after {retries} attempts: {url}\nLast error: {last}")


def _looks_like_html_block(data: bytes, url: str) -> bool:
    """True for HTML pages returned instead of a data file (NCBI CAPTCHA, rate-limit or error pages).
    Directory listings (URLs ending in '/') are HTML by design and are allowed."""
    if url.rstrip().endswith("/") or data[:2] == b"\x1f\x8b":
        return False
    head = data[:2048].lstrip().lower()
    return head.startswith(b"<!doctype html") or head.startswith(b"<html") or b"recaptcha" in head


def _maybe_gunzip(data: bytes) -> str:
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return data.decode("utf-8", errors="replace")


def geo_series_folder(gse: str) -> str:
    num = gse[3:]
    stub = "GSE" + (num[:-3] if len(num) > 3 else "") + "nnn"
    return f"{GEO_FTP}/series/{stub}/{gse}"


def geo_platform_folder(gpl: str) -> str:
    num = gpl[3:]
    stub = "GPL" + (num[:-3] if len(num) > 3 else "") + "nnn"
    return f"{GEO_FTP}/platforms/{stub}/{gpl}"


def list_series_matrix_files(gse: str) -> List[str]:
    html = _maybe_gunzip(http_get(geo_series_folder(gse) + "/matrix/", cache_name=f"{gse}_matrix_index.html"))
    files = sorted(set(re.findall(rf'href="({gse}(?:-GPL\d+)?_series_matrix\.txt\.gz)"', html)))
    if not files:
        raise RuntimeError(f"No series-matrix files listed for {gse}. Check the accession on GEO.")
    return files


def parse_series_matrix(text: str) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Parse a GEO series-matrix text.
    Returns (sample_metadata [GSM x fields], expression [ID_REF x GSM] (may be empty), series_info)."""
    series, sample_rows, char_rows = {}, {}, []
    table_lines, in_table = [], False
    for line in text.splitlines():
        if line.startswith("!series_matrix_table_begin"):
            in_table = True
            continue
        if line.startswith("!series_matrix_table_end"):
            in_table = False
            continue
        if in_table:
            table_lines.append(line)
            continue
        if line.startswith("!Series_"):
            k, _, v = line.partition("\t")
            series.setdefault(k[1:], []).append(v.strip().strip('"'))
        elif line.startswith("!Sample_"):
            parts = line.rstrip("\n").split("\t")
            key = parts[0][1:]
            vals = [p.strip().strip('"') for p in parts[1:]]
            if key.startswith("Sample_characteristics"):
                char_rows.append(vals)
            elif key in sample_rows:
                sample_rows[key] = [a + " | " + b if b else a for a, b in zip(sample_rows[key], vals)]
            else:
                sample_rows[key] = vals
    if "Sample_geo_accession" not in sample_rows:
        raise ValueError("Series matrix has no !Sample_geo_accession line - unexpected format.")
    gsms = sample_rows["Sample_geo_accession"]
    meta = pd.DataFrame({k: v for k, v in sample_rows.items() if len(v) == len(gsms)}, index=gsms)
    if char_rows:
        chars = [" ; ".join([c[i] for c in char_rows if i < len(c) and c[i]]) for i in range(len(gsms))]
    else:
        chars = [""] * len(gsms)
    meta["characteristics"] = chars
    meta.index.name = "gsm"
    expr = pd.DataFrame()
    if len(table_lines) > 1:
        df = pd.read_csv(io.StringIO("\n".join(table_lines)), sep="\t", dtype=str)
        df.columns = [c.strip('"') for c in df.columns]
        df["ID_REF"] = df["ID_REF"].astype(str).str.strip('"')
        df = df.set_index("ID_REF")
        expr = df.apply(pd.to_numeric, errors="coerce")
    return meta, expr, {k: " ".join(v) for k, v in series.items()}


def fetch_gsm_table(gsm: str) -> pd.Series:
    """VALUE column of one GEO sample table (submitter-processed data), indexed by ID_REF. Empty if none."""
    raw = http_get(f"{GEO_ACC}?acc={gsm}&targ=self&form=text&view=data", cache_name=f"{gsm}_table.soft")
    lines, inside = [], False
    for line in _maybe_gunzip(raw).splitlines():
        if line.startswith("!sample_table_begin"):
            inside = True
            continue
        if line.startswith("!sample_table_end"):
            break
        if inside:
            lines.append(line)
    if len(lines) < 2:
        return pd.Series(dtype=float)
    tab = pd.read_csv(io.StringIO("\n".join(lines)), sep="\t", dtype=str, quoting=3)
    if "ID_REF" not in tab.columns or "VALUE" not in tab.columns:
        return pd.Series(dtype=float)
    v = pd.to_numeric(tab["VALUE"].str.strip('"'), errors="coerce")
    v.index = tab["ID_REF"].str.strip('"')
    return v[~v.index.duplicated()]


def external_expr_path(gse: str, gpl: str) -> str:
    """Location of an expression matrix produced outside the series matrix (e.g. NB00b RMA of CEL files)."""
    return os.path.join(out_root(), "External_expression", f"{gse}_{gpl}_expr.csv.gz")


def load_series(gse: str, fill_missing_values: bool = True) -> List[dict]:
    """Download + parse every series-matrix file of a GSE (one per platform).

    Array series whose matrix carries no values (e.g. GSE39278) are filled, in this order, from
    (1) the GEO sample tables (submitter-processed VALUE column, same data GEO2R would use), then
    (2) an external matrix written by NB00b (RMA from CEL files). part['value_source'] records which.
    """
    out = []
    try:
        is_array = dataset(gse)["tech"] == "array"
    except KeyError:
        is_array = True
    for fname in list_series_matrix_files(gse):
        raw = http_get(geo_series_folder(gse) + "/matrix/" + fname, cache_name=fname)
        meta, expr, info = parse_series_matrix(_maybe_gunzip(raw))
        gpl = re.search(r"-(GPL\d+)_", fname)
        gpl = gpl.group(1) if gpl else (meta["Sample_platform_id"].iloc[0] if "Sample_platform_id" in meta else "NA")
        source = "series matrix"
        if is_array and fill_missing_values and (expr.empty or expr.notna().sum().sum() == 0):
            expr, source = pd.DataFrame(), "none"
            cols = {}
            try:
                for gsm in meta.index:
                    v = fetch_gsm_table(gsm)
                    if v.notna().sum() > 1000:
                        cols[gsm] = v
                if len(cols) == len(meta.index):
                    expr, source = pd.DataFrame(cols), "GEO sample tables (submitter-processed VALUE)"
            except Exception as e:  # noqa
                source = f"none (GSM tables failed: {str(e)[:120]})"
            ext = external_expr_path(gse, gpl)
            if expr.empty and os.path.exists(ext):
                x = pd.read_csv(ext, index_col=0)
                miss = [g for g in meta.index if g not in x.columns]
                if miss:
                    raise ValueError(f"{ext} lacks samples {miss[:5]}...")
                expr, source = x[list(meta.index)].astype(float), f"external matrix {os.path.basename(ext)} (NB00b, RMA)"
        out.append({"file": fname, "gpl": gpl, "meta": meta, "expr": expr, "info": info, "value_source": source})
    return out


def parse_soft_platform_table(text: str) -> pd.DataFrame:
    lines, inside = [], False
    for line in text.splitlines():
        if line.startswith("!platform_table_begin"):
            inside = True
            continue
        if line.startswith("!platform_table_end"):
            break
        if inside:
            lines.append(line)
    if not lines:
        raise ValueError("No platform table found in SOFT text.")
    return pd.read_csv(io.StringIO("\n".join(lines)), sep="\t", dtype=str, quoting=3).fillna("")


def fetch_gpl_annotation(gpl: str) -> Tuple[pd.DataFrame, str]:
    """Return (annotation table, source). Tries NCBI re-annotation (.annot.gz) first, then the submitter table."""
    try:
        raw = http_get(geo_platform_folder(gpl) + f"/annot/{gpl}.annot.gz", cache_name=f"{gpl}.annot.gz", retries=2)
        tab = parse_soft_platform_table(_maybe_gunzip(raw))
        return tab, "NCBI .annot (GEO re-annotation)"
    except Exception:
        pass
    raw = http_get(f"{GEO_ACC}?acc={gpl}&targ=self&form=text&view=data", cache_name=f"{gpl}_full.soft")
    return parse_soft_platform_table(_maybe_gunzip(raw)), "submitter platform table (SOFT)"


def fetch_ncbi_counts(gse: str) -> pd.DataFrame:
    """NCBI-generated raw RNA-seq counts (GRCh38.p13; Entrez GeneID rows; GSM columns). Human/mouse only."""
    fname = f"{gse}_raw_counts_GRCh38.p13_NCBI.tsv.gz"
    url = f"{GEO_DL}type=rnaseq_counts&acc={gse}&format=file&file={fname}"
    raw = http_get(url, cache_name=fname)
    txt = _maybe_gunzip(raw)
    if not txt.startswith("GeneID"):
        raise RuntimeError(f"NCBI-generated counts are not available for {gse} (unexpected response).")
    df = pd.read_csv(io.StringIO(txt), sep="\t", index_col=0)
    df.index = df.index.astype(str)
    return df




GENE_INFO_TAXID = {"Homo_sapiens": "9606", "Canis_lupus_familiaris": "9615"}
GENE_INFO_ALIASES = {"Canis_lupus_familiaris": ["Canis_lupus_familiaris", "Canis_familiaris"]}


def fetch_gene_info(species: str = "Homo_sapiens") -> pd.DataFrame:
    """NCBI Gene gene_info table (GeneID, Symbol, Synonyms, type_of_gene) for Homo_sapiens or Canis_lupus_familiaris.
    The file name on the NCBI FTP site is not the same for every species (dog: 'Canis_familiaris'), so known
    aliases are tried and, failing that, the Mammalia directory listing is searched. The tax_id is verified."""
    base = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/"
    names = list(GENE_INFO_ALIASES.get(species, [species]))
    errors = []
    raw = None
    for nm in names:
        try:
            raw = http_get(base + f"{nm}.gene_info.gz", cache_name=f"{nm}.gene_info.gz", retries=2)
            break
        except Exception as e:  # noqa
            errors.append(f"{nm}: {str(e)[:80]}")
    if raw is None:
        listing = http_get(base, retries=2).decode("utf-8", "replace")
        genus = species.split("_")[0]
        hits = sorted(set(re.findall(rf'href="({genus}[^"/]*\.gene_info\.gz)"', listing)))
        if not hits:
            raise RuntimeError(f"No gene_info file for {species} on NCBI FTP. Tried: {errors}")
        raw = http_get(base + hits[0], cache_name=hits[0])
    df = pd.read_csv(io.StringIO(_maybe_gunzip(raw)), sep="\t", dtype=str, quoting=3)
    df.columns = [c.lstrip("#") for c in df.columns]
    df["GeneID"] = df["GeneID"].astype(str)
    # NCBI species files can also contain related taxa (Homo_sapiens.gene_info includes Neanderthal 63221 and
    # Denisovan 741158 records): keep only the target taxon.
    tax = GENE_INFO_TAXID.get(species)
    if tax and "tax_id" in df.columns:
        df = df[df["tax_id"] == tax].copy()
        if df.empty:
            raise RuntimeError(f"gene_info for {species}: no rows with tax_id {tax}")
    return df.reset_index(drop=True)


MIN_HUMAN_ANNOT_GENES = 20000  # sanity floor for the human gene annotation (real tables: ~39k-190k rows)


def fetch_ncbi_human_annot() -> pd.DataFrame:
    """Columns GeneID, Symbol, GeneType (+ others). Primary: GEO RNA-seq annotation; fallback: NCBI gene_info."""
    fname = "Human.GRCh38.p13.annot.tsv.gz"
    try:
        raw = http_get(f"{GEO_DL}format=file&type=rnaseq_counts&file={fname}", cache_name=fname, retries=1)
        df = pd.read_csv(io.StringIO(_maybe_gunzip(raw)), sep="\t", dtype=str)
        if not {"GeneID", "Symbol"} <= set(df.columns) or len(df) < MIN_HUMAN_ANNOT_GENES:
            raise ValueError(f"unexpected annotation table ({len(df)} rows, columns {list(df.columns)[:6]})")
        df["GeneID"] = df["GeneID"].astype(str)
        df.attrs["source"] = "GEO Human.GRCh38.p13.annot"
        return df
    except Exception as e:  # noqa
        gi = fetch_gene_info("Homo_sapiens")
        df = gi.rename(columns={"type_of_gene": "GeneType", "description": "Description"})
        df["GeneType"] = df["GeneType"].replace({"protein-coding": "protein-coding"})
        df.attrs["source"] = f"NCBI Homo_sapiens.gene_info (GEO annotation failed: {str(e)[:100]})"
        return df


def symbol_to_entrez_map(gene_info: pd.DataFrame) -> Dict[str, str]:
    """Upper-case symbol -> GeneID. Official symbols first; unique synonyms that are not official symbols second;
    'LOC<id>' resolves to <id>."""
    off = gene_info[["Symbol", "GeneID"]].dropna()
    off = off[~off["Symbol"].str.upper().duplicated(keep=False)]
    m = dict(zip(off["Symbol"].str.upper(), off["GeneID"]))
    if "Synonyms" in gene_info.columns:
        syn = gene_info[["Synonyms", "GeneID"]].dropna()
        syn = syn[syn["Synonyms"] != "-"].assign(s=lambda d: d["Synonyms"].str.upper().str.split("|")).explode("s")
        syn = syn[~syn["s"].duplicated(keep=False) & ~syn["s"].isin(set(gene_info["Symbol"].str.upper()))]
        for s_, g in zip(syn["s"], syn["GeneID"]):
            m.setdefault(s_, g)
    return m


def harmonise_gene_keys(gx: pd.DataFrame, gsym: pd.Series, gene_info: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, dict]:
    """Convert 'SYM:x' keys to NCBI GeneIDs (official symbol, unique synonym, or LOC<id>), keep the
    highest-mean row when two keys collapse to one gene, and set symbols to current NCBI symbols."""
    s2id = symbol_to_entrez_map(gene_info)
    valid = set(gene_info["GeneID"])
    id2sym = dict(zip(gene_info["GeneID"], gene_info["Symbol"]))
    new, how = [], {"entrez": 0, "symbol": 0, "loc": 0, "unresolved": 0}
    for k in gx.index:
        if not k.startswith("SYM:"):
            new.append(k); how["entrez"] += 1
            continue
        sym = k[4:]
        m = re.fullmatch(r"LOC(\d+)", sym)
        if m and m.group(1) in valid:
            new.append(m.group(1)); how["loc"] += 1
        elif sym in s2id:
            new.append(s2id[sym]); how["symbol"] += 1
        else:
            new.append(k); how["unresolved"] += 1
    old_sym = gsym.reindex(gx.index).fillna("").astype(str).to_numpy()
    gx = gx.copy()
    gx.index = new
    pos = np.argsort(-gx.mean(axis=1).to_numpy(), kind="mergesort")
    gx, old_sym = gx.iloc[pos], old_sym[pos]
    first = ~gx.index.duplicated()
    gx, old_sym = gx[first], old_sym[first]
    sym = pd.Series([id2sym.get(k, o if o else k.replace("SYM:", "")) for k, o in zip(gx.index, old_sym)], index=gx.index)
    how["n_genes_after"] = int(len(gx))
    return gx, sym, how


# ════════════════════════════════════════════════════════════════════════════
# 4. DATASET REGISTRY
#    role: discovery | replication | excluded
#    tech: array | rnaseq
#    Groups used everywhere:
#      human : AD_L, AD_L_ACUTE, AD_NL, N, PSO_L, PSO_NL
#      canine: C_L, C_NL, C_N, M_CH (allergen-challenged), M_CTRL (unchallenged/vehicle)
# ════════════════════════════════════════════════════════════════════════════
DATASETS: List[dict] = [
    # ---------------- human discovery ----------------
    dict(id="GSE121212", species="human", tech="rnaseq", role="discovery", model="disease",
         note="Tsoi et al. 2019 JID; AD (L, NL), psoriasis (L, NL), healthy. NCBI-generated counts."),
    dict(id="GSE16161", species="human", tech="array", role="discovery", model="disease",
         expected={"AD_L": 9, "PSO_L": 15, "N": 9},  # PSO on GPL571 only -> separate unit; no PSO_LN contrast here
         note="Guttman-Yassky et al. 2009 JACI (PMID 20004782); GPL570 + GPL571; AD, psoriasis, normal."),
    dict(id="GSE32924", species="human", tech="array", role="discovery", model="disease",
         note="Suarez-Farinas et al. 2011 JACI; condition field: AL = AD_L, ANL = AD_NL, Normal = N; paired by 'individual'."),
    dict(id="GSE36842", species="human", tech="array", role="discovery", model="disease",
         expected={"AD_L": 8, "AD_L_ACUTE": 7, "AD_NL": 8},
         note="Gittler et al. 2012 JACI; 8 patients x (NL, ALS acute, CLS chronic) + 15 normals. CLS = AD_L, ALS = AD_L_ACUTE. "
              "Normals EXCLUDED by default: all normals Ambion kit, all patient samples (except 2) NuGEN kit -> kit fully confounded with diagnosis."),
    dict(id="GSE5667", species="human", tech="array", role="discovery", model="disease", use_gpl=["GPL96"],
         note="Plager et al. 2007; same RNA hybridised to GPL96 and GPL97 - only GPL96 used to avoid double counting."),
    dict(id="GSE6012", species="human", tech="array", role="discovery", model="disease",
         expected={"AD_L": 10, "N": 10},
         note="Olsson et al. 2006 (BMC Dermatol); 10 atopic eczema vs 10 healthy (GPL96). Patients and controls are different people (unpaired)."),
    dict(id="GSE75890", species="human", tech="array", role="discovery", model="disease",
         note="Mild extrinsic/intrinsic AD, healthy, psoriasis."),
    dict(id="GSE27887", species="human", tech="array", role="discovery", model="disease", baseline_only=True,
         note="Narrow-band UVB study; baseline (pre-treatment) samples only."),
    dict(id="GSE58558", species="human", tech="array", role="discovery", model="disease", baseline_only=True,
         expected={"AD_L": 18, "AD_NL": 17},
         note="Cyclosporine trial (Khattri et al. 2014); baseline = 'time: day 1'; week 2 / week 12 excluded."),
    dict(id="GSE59294", species="human", tech="array", role="discovery", model="disease", baseline_only=True,
         note="Treatment study; baseline samples only."),
    dict(id="GSE140227", species="human", tech="rnaseq", role="discovery", model="disease",
         note="AD lesional vs non-lesional RNA-seq (moved from L/N to L/NL)."),
    # ---------------- human held-out replication (never used for discovery) ----------------
    dict(id="GSE157194", species="human", tech="rnaseq", role="replication", model="disease", baseline_only=True,
         expected={"AD_L": 57, "AD_NL": 54},
         note="Moebus et al. 2021 JACI; m0 (baseline) AL = AD_L, AN = AD_NL; month-3 dupilumab/cyclosporine samples excluded."),
    dict(id="GSE65832", species="human", tech="rnaseq", role="replication", model="disease",
         note="AD lesional vs non-lesional RNA-seq."),
    dict(id="GSE120721", species="human", tech="array", role="replication", model="disease",
         expected={"AD_L": 5, "AD_NL": 5, "N": 6},
         note="LCM study: whole tissue, epidermis and dermis from the same biopsies. Only 'whole_tissue' used (one sample per subject "
              "per group, no pseudo-replication). CAUTION: operator label (Hitokazu = AD, Hiroshi = normal) is confounded with diagnosis."),
    # ---------------- canine ----------------
    dict(id="GSE39278", species="canine", tech="array", role="discovery", model="spontaneous",
         expected={"C_L": 13, "C_NL": 13, "C_N": 13},
         note="Plager et al. 2012; spontaneous canine AD: 13 dogs acute lesional + non-lesional (paired), 13 healthy dogs. "
              "Series matrix carries no values -> filled from GSM tables or from NB00b (RMA of CEL files)."),
    dict(id="GSE58442", species="canine", tech="array", role="discovery", model="experimental", target_h=24,
         note="HDM patch test in sensitised vs non-sensitised beagles (0/6/24 h). Model stratum only."),
    dict(id="GSE74136", species="canine", tech="array", role="discovery", model="experimental", target_h=24,
         expected={"M_CH": 8, "M_CTRL": 8},
         note="HDM challenge, 8 dogs: challenged side at 6/24/48 h, control side at 6 h only. Contrast = challenged 24 h vs control side "
              "(6 h; the only control time point), paired by dog."),
]

EXCLUDED_DATASETS = [
    dict(id="PRJNA1148493", reason="Dorsal root ganglia (not skin); 2 atopic dogs (Tamamoto-Mochizuki & Mishra 2025)."),
    dict(id="PRJEB38104", reason="Requires FASTQ re-quantification; AD signal driven by a single untreated dog; "
                              "previous DEG list was sign-reversed (Tengvall et al. 2020). Not used."),
    dict(id="GSE6012 (old project files)", reason="Old 'GSE6012' DEG files contained canine identifiers; replaced "
                                                  "by a fresh download of the real human GSE6012."),
    dict(id="Nomura (2020)", reason="No public accession documented; NL file empty. Not used."),
]

CONTRASTS: Dict[str, dict] = {
    "H_LN": dict(case="AD_L", ctrl="N", species="human", label="Human AD lesional vs healthy"),
    "H_LNL": dict(case="AD_L", ctrl="AD_NL", species="human", label="Human AD lesional vs non-lesional", paired=True),
    "H_NLN": dict(case="AD_NL", ctrl="N", species="human", label="Human AD non-lesional vs healthy"),
    "PSO_LN": dict(case="PSO_L", ctrl="N", species="human", label="Human psoriasis lesional vs healthy (specificity control)"),
    "H_ACUTE_LNL": dict(case="AD_L_ACUTE", ctrl="AD_NL", species="human", paired=True,
                        label="Human acute AD lesion vs non-lesional (within patient)"),
    "C_SP_LN": dict(case="C_L", ctrl="C_N", species="canine", label="Canine spontaneous AD lesional vs healthy"),
    "C_SP_NLN": dict(case="C_NL", ctrl="C_N", species="canine", label="Canine spontaneous AD non-lesional vs healthy"),
    "C_SP_LNL": dict(case="C_L", ctrl="C_NL", species="canine", label="Canine spontaneous AD lesional vs non-lesional", paired=True),
    "C_MOD": dict(case="M_CH", ctrl="M_CTRL", species="canine", label="Canine experimental model: challenged vs unchallenged", paired=True),
}


def dataset(ds_id: str) -> dict:
    for d in DATASETS:
        if d["id"] == ds_id:
            return d
    raise KeyError(ds_id)


# ════════════════════════════════════════════════════════════════════════════
# 5. AUTOMATIC SAMPLE-GROUP ASSIGNMENT (to be reviewed by a person in NB00)
# ════════════════════════════════════════════════════════════════════════════
def _norm_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"[_\-./#:;,()\[\]|=]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


RX = {
    "followup": re.compile(r"\b(?:week|wk|w)\s*0*([1-9]\d*)\b|\bpost\s*(?:treat|therapy)|\bmonth\s*[1-9]|\bday\s*0*([1-9]\d*)\b|\bafter\s+treat|\bm\s*[1-9]\d*\b(?=.*treat)"),
    "baseline": re.compile(r"\bbaseline\b|\b(?:week|wk|w)\s*0\b|\bpre\s*treat|\bbefore\s+treat|\bday\s*0\b|\bscreen"),
    "psoriasis": re.compile(r"psoria|\bpso\b|\bps\b|\bpp\b"),
    "nonlesional": re.compile(r"non\s*lesion|nonlesion|uninvolved|non\s*involved|\bnl\b|\bans\b|normal\s*appearing|un\s*affected|\bpn\b|\bnlad\b|non\s*lesional"),
    "healthy": re.compile(r"healthy|\bnormal\b|\bcontrol\b|\bcontrols\b|\bnc\b|\bhc\b|\bnor\b|\bnn\b"),
    "lesional": re.compile(r"lesion|\bls\b|\bal\b|atopic|\bad\b|eczema|dermatitis|\balad\b|\bpl\b"),
    "acute": re.compile(r"\bacute\b"),
    "chronic": re.compile(r"\bchronic\b"),
    "allergen": re.compile(r"allergen|house\s*dust|\bhdm\b|farinae|dermatophagoides|\bdf\b|\bder\s*f|challenge|\bmite\b|patch"),
    "vehicle": re.compile(r"saline|vehicle|\bpbs\b|placebo|sham|mock|unchallenged|non\s*challenged|control\s*side"),
    "nonsensitized": re.compile(r"non\s*sensiti|nonsensiti|not\s*sensiti|non\s*atopic|nonatopic|\bnaive\b"),
    "time": re.compile(r"(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours)\b"),
    "time0": re.compile(r"\b(?:0\s*h|0\s*hr|time\s*0|t0|pre\s*challenge|before\s*challenge|baseline)\b"),
}
PAIR_KEYS = re.compile(r"(patient|subject|individual|donor|dog|animal|case|volunteer|participant)\s*(id|no|number|#)?", re.I)


def sample_text(row: pd.Series) -> str:
    parts = [str(row.get(c, "")) for c in ["Sample_title", "Sample_source_name_ch1", "characteristics", "Sample_description"]]
    return _norm_text(" | ".join(parts))


def extract_pair_id(row: pd.Series) -> str:
    """Best-effort patient/animal identifier used for paired designs. Empty string if none found."""
    chars = str(row.get("characteristics", ""))
    for item in chars.split(" ; "):
        k, _, v = item.partition(":")
        if v and PAIR_KEYS.search(k):
            return v.strip()
    title = str(row.get("Sample_title", ""))
    m = re.search(r"(?:patient|pt|subject|donor|dog|individual|animal|case)\s*[#_\- ]?\s*(\d{1,4})|\b[pP](\d{1,4})\b", title, re.I)
    return (m.group(1) or m.group(2)) if m else ""


def extract_time_h(text: str) -> Optional[float]:
    if RX["time0"].search(text):
        return 0.0
    m = RX["time"].search(text)
    return float(m.group(1)) if m else None


def auto_group(text: str, ds: dict) -> Tuple[str, str]:
    """Return (group, reason). Rules are deliberately transparent; every assignment is reviewed in NB00."""
    sp, model = ds["species"], ds.get("model", "disease")
    if ds.get("baseline_only") and RX["followup"].search(text) and not RX["baseline"].search(text):
        return "EXCLUDE", "follow-up / on-treatment sample (baseline-only dataset)"
    if sp == "human":
        if RX["psoriasis"].search(text):
            return ("PSO_NL", "psoriasis non-lesional") if RX["nonlesional"].search(text) else ("PSO_L", "psoriasis lesional")
        if RX["nonlesional"].search(text):
            return "AD_NL", "non-lesional keyword"
        if RX["healthy"].search(text):
            return "N", "healthy/normal/control keyword"
        if RX["lesional"].search(text):
            if RX["acute"].search(text):
                return "AD_L_ACUTE", "acute lesion keyword"
            return "AD_L", "lesional/AD keyword"
        return "UNASSIGNED", "no rule matched"
    # canine
    if model == "spontaneous":
        if RX["nonlesional"].search(text):
            return "C_NL", "non-lesional keyword"
        if RX["healthy"].search(text) and not RX["lesional"].search(text.replace("normal", "")):
            return "C_N", "healthy/normal keyword"
        if RX["lesional"].search(text):
            return "C_L", "lesional/atopic keyword"
        if RX["healthy"].search(text):
            return "C_N", "healthy/normal keyword"
        return "UNASSIGNED", "no rule matched"
    # experimental model
    if RX["nonsensitized"].search(text):
        return "EXCLUDE", "non-sensitised animal (not part of the atopic-model contrast)"
    t = extract_time_h(text)
    target = float(ds.get("target_h", 24))
    if RX["vehicle"].search(text):
        if t is None or abs(t - target) < 1e-6:
            return "M_CTRL_VEHICLE", f"vehicle/saline control (time {t})"
        return "EXCLUDE", f"vehicle control at non-target time {t} h"
    if t == 0.0:
        return "M_CTRL_BASELINE", "unchallenged baseline (0 h)"
    if RX["allergen"].search(text) or t is not None:
        if t is not None and abs(t - target) < 1e-6:
            return "M_CH", f"allergen-challenged at target time {t} h"
        return "EXCLUDE", f"challenged at non-target time ({t} h)"
    return "UNASSIGNED", "no rule matched"


def resolve_model_controls(sheet: pd.DataFrame) -> pd.DataFrame:
    """Experimental datasets: use vehicle controls at the target time if present, otherwise 0-h baseline."""
    sheet = sheet.copy()
    for ds_id, sub in sheet.groupby("dataset"):
        if not (sub["auto_group"].astype(str).str.startswith("M_")).any():
            continue
        has_vehicle = (sub["auto_group"] == "M_CTRL_VEHICLE").sum() >= 2
        keep = "M_CTRL_VEHICLE" if has_vehicle else "M_CTRL_BASELINE"
        drop = "M_CTRL_BASELINE" if has_vehicle else "M_CTRL_VEHICLE"
        idx = sub.index
        sheet.loc[idx[sub["auto_group"] == keep], ["auto_group", "reason"]] = ["M_CTRL", f"control = {keep}"]
        sheet.loc[idx[sub["auto_group"] == drop], ["auto_group", "reason"]] = ["EXCLUDE", f"unused control type {drop}"]
    return sheet


# ────────────────────────────────────────────────────────────────────────────
# 5b. DATASET-SPECIFIC CURATION (v2.1) – field-based rules written after a
#     line-by-line review of the GEO annotations of every dataset (NB00 run of
#     16 Oct 2026). These rules take precedence over the generic keyword rules
#     above; MANUAL_OVERRIDES in NB00 take precedence over both.
#     Each rule returns (group or None, reason, pair_id or None).
#     group None  -> keep the automatic group;  pair_id None -> keep automatic ID.
# ────────────────────────────────────────────────────────────────────────────
CURATION_OPTIONS = {
    # GSE36842: all 15 normals were amplified with the Ambion kit, 22/24 patient samples with NuGEN.
    # Diagnosis and kit are confounded, so normals are excluded from the primary analysis.
    # Set True only for a labelled sensitivity analysis.
    "GSE36842_use_normals": False,
}


def char_field(chars: str, key: str) -> str:
    """Value of 'key: value' inside a ' ; '-separated GEO characteristics string (case-insensitive key)."""
    for item in str(chars).split(" ; "):
        k, sep, v = item.partition(":")
        if sep and k.strip().lower() == key.lower():
            return v.strip()
    return ""


def _cur_GSE6012(r):
    t = r["title"].lower()
    if t.startswith("atopic eczema"):
        return "AD_L", "CURATED: title 'atopic eczema Pn' (patient biopsy)", ""
    if t.startswith("healthy control"):
        return "N", "CURATED: title 'healthy control Cn'", ""
    return "UNASSIGNED", "CURATED: unexpected title", ""


def _cur_GSE36842(r):
    g = char_field(r["characteristics"], "group").upper()
    pid = char_field(r["characteristics"], "patient")
    kit = char_field(r["characteristics"], "kit")
    if g == "CLS":
        return "AD_L", f"CURATED: group CLS (chronic lesion); kit {kit}", pid
    if g == "ALS":
        return "AD_L_ACUTE", f"CURATED: group ALS (acute lesion); kit {kit}", pid
    if g == "NL":
        return "AD_NL", f"CURATED: group NL; kit {kit}", pid
    if g == "NORMAL":
        if CURATION_OPTIONS.get("GSE36842_use_normals"):
            return "N", f"CURATED: group Normal (sensitivity option; kit {kit})", ""
        return "EXCLUDE", f"CURATED: normal amplified with {kit} kit; kit confounded with diagnosis", ""
    return "UNASSIGNED", f"CURATED: unexpected group '{g}'", pid


def _cur_GSE32924(r):
    c = char_field(r["characteristics"], "condition").upper()
    pid = char_field(r["characteristics"], "individual")
    m = {"AL": "AD_L", "ANL": "AD_NL", "NORMAL": "N"}
    if c in m:
        return m[c], f"CURATED: condition {c}", (pid if m[c] != "N" else "")
    return "UNASSIGNED", f"CURATED: unexpected condition '{c}'", pid


def _cur_GSE58558(r):
    t = char_field(r["characteristics"], "time").lower()
    les = char_field(r["characteristics"], "lesions").lower()
    pid = str(r["title"]).split()[0]
    if t != "day 1":
        return "EXCLUDE", f"CURATED: on-treatment sample (time: {t})", pid
    if les == "lesional":
        return "AD_L", "CURATED: baseline (day 1) lesional", pid
    if les == "non lesional":
        return "AD_NL", "CURATED: baseline (day 1) non-lesional", pid
    return "UNASSIGNED", f"CURATED: unexpected lesions '{les}'", pid


def _cur_GSE157194(r):
    tp = char_field(r["characteristics"], "timepoint").lower()
    src = str(r["source"]).strip()
    m = re.search(r"Patient_(\d+)", str(r["title"]))
    pid = m.group(1) if m else ""
    if not tp.startswith("baseline"):
        return "EXCLUDE", f"CURATED: follow-up sample ({tp})", pid
    if src.endswith("_AL"):
        return "AD_L", "CURATED: baseline m0, AL (lesional)", pid
    if src.endswith("_AN"):
        return "AD_NL", "CURATED: baseline m0, AN (non-lesional)", pid
    return "UNASSIGNED", f"CURATED: unexpected source '{src}'", pid


def _cur_GSE121212(r):
    m = re.match(r"(AD|PSO|CTRL)_(\d+)_", str(r["title"]))
    st = char_field(r["characteristics"], "skin type").lower()
    if not m:
        return "UNASSIGNED", "CURATED: unexpected title", ""
    dis, num = m.group(1), m.group(2)
    pid = f"{dis}_{num}"
    if dis == "CTRL":
        return ("N", "CURATED: healthy control", "") if st == "healthy" else ("UNASSIGNED", f"CURATED: control with '{st}'", "")
    pre = "AD" if dis == "AD" else "PSO"
    if st in ("lesional", "chronic_lesion"):
        return f"{pre}_L", f"CURATED: {dis} {st}", pid
    if st == "non-lesional":
        return f"{pre}_NL", f"CURATED: {dis} non-lesional", pid
    return "UNASSIGNED", f"CURATED: unexpected skin type '{st}'", pid


def _cur_GSE120721(r):
    reg = char_field(r["characteristics"], "region").lower()
    dx = char_field(r["characteristics"], "diagnosis").upper()
    ts = char_field(r["characteristics"], "tissue").upper()
    m = re.match(r"(\d+)_", str(r["title"]))
    pid = m.group(1) if (m and dx == "AD") else ""
    if reg != "whole_tissue":
        return "EXCLUDE", f"CURATED: LCM compartment '{reg}' (only whole tissue used; avoids pseudo-replication)", pid
    if dx == "AD" and ts == "LS":
        return "AD_L", "CURATED: AD LS whole tissue", pid
    if dx == "AD" and ts == "NL":
        return "AD_NL", "CURATED: AD NL whole tissue", pid
    if dx == "NORMAL":
        return "N", "CURATED: Normal NN whole tissue", ""
    return "UNASSIGNED", "CURATED: unexpected annotation", pid


def _title_vs_field_lesion(title: str, field_value: str):
    """Return 'L', 'NL' or 'CONFLICT' from a title token and a tissue field."""
    t = str(title).lower()
    f = str(field_value).lower()
    t_nl = bool(re.search(r"non[- ]?lesion|_nl_|\bnl\b", t))
    t_l = (not t_nl) and bool(re.search(r"lesion|_ls_|\bls\b", t))
    f_nl = bool(re.search(r"non[- ]?lesion|\bnl\b", f))
    f_l = (not f_nl) and bool(re.search(r"lesion|\bls\b", f))
    if t_nl and f_nl or (t_nl and not (f_l or f_nl)) or (f_nl and not (t_l or t_nl)):
        return "NL"
    if t_l and f_l or (t_l and not (f_l or f_nl)) or (f_l and not (t_l or t_nl)):
        return "L"
    return "CONFLICT"


def _cur_GSE65832(r):
    m = re.match(r"Sample(\d{4})_", str(r["title"]))
    pid = m.group(1) if m else ""
    st = _title_vs_field_lesion(r["title"], char_field(r["characteristics"], "tissue"))
    if st == "CONFLICT":
        return "EXCLUDE", "CURATED: title and 'tissue' field disagree (lesional vs non-lesional)", pid
    return ("AD_L" if st == "L" else "AD_NL"), "CURATED: title and tissue field agree", pid


def _cur_GSE59294(r):
    tm = char_field(r["characteristics"], "time").lower()
    pid = char_field(r["characteristics"], "patient")
    if tm != "pre":
        return "EXCLUDE", f"CURATED: post-treatment sample (time: {tm})", pid
    st = _title_vs_field_lesion(r["title"], char_field(r["characteristics"], "tissue"))
    if st == "CONFLICT":
        return "EXCLUDE", "CURATED: title and 'tissue' field disagree (lesional vs non-lesional)", pid
    return ("AD_L" if st == "L" else "AD_NL"), "CURATED: pre-treatment; title and tissue field agree", pid


def _cur_GSE5667(r):
    m = re.search(r"_(N?L)AD(\d+)", str(r["title"]))
    if m:
        return None, "", m.group(2)        # same patient for LADn and NLADn
    return None, "", ""


def _cur_unpaired(r):
    return None, "", ""


def _cur_GSE39278(r):
    t = str(r["title"])
    m = re.match(r"Skin_(AcuteLesionalAD|NonlesionalAD|Normal)_(\d+)$", t)
    if not m:
        return "UNASSIGNED", "CURATED: unexpected title", ""
    kind, num = m.group(1), m.group(2)
    if kind == "AcuteLesionalAD":
        return "C_L", "CURATED: acute lesional AD skin", f"AD{num}"
    if kind == "NonlesionalAD":
        return "C_NL", "CURATED: non-lesional AD skin", f"AD{num}"
    return "C_N", "CURATED: healthy dog", ""


def _cur_GSE74136(r):
    tp = char_field(r["characteristics"], "time point").lower().replace(" ", "")
    tr = char_field(r["characteristics"], "treatment").lower()
    m = re.search(r"dog\s*#\s*(\d+)", str(r["title"]), re.I)
    pid = m.group(1) if m else ""
    if "control" in tr:
        return "M_CTRL", f"CURATED: control side ({tp}; the only control time point)", pid
    if "challenged" in tr and tp in ("24hrs", "24hr", "24h"):
        return "M_CH", "CURATED: HDM-challenged side at 24 h", pid
    return "EXCLUDE", f"CURATED: challenged side at non-target time ({tp})", pid


CURATION_RULES = {
    "GSE6012": _cur_GSE6012, "GSE36842": _cur_GSE36842, "GSE32924": _cur_GSE32924, "GSE58558": _cur_GSE58558,
    "GSE157194": _cur_GSE157194, "GSE121212": _cur_GSE121212, "GSE120721": _cur_GSE120721,
    "GSE65832": _cur_GSE65832, "GSE59294": _cur_GSE59294, "GSE5667": _cur_GSE5667,
    "GSE16161": _cur_unpaired, "GSE75890": _cur_unpaired,
    "GSE39278": _cur_GSE39278, "GSE74136": _cur_GSE74136,
}


def _post_GSE36842(sub: pd.DataFrame) -> pd.DataFrame:
    """Within-patient contrasts must not mix amplification kits: exclude a lesion whose kit differs from the
    kit of the same patient's non-lesional sample (real data: P10 ALS = NuGEN, P10 NL/CLS = Ambion)."""
    sub = sub.copy()
    kit = sub["characteristics"].map(lambda c: char_field(c, "kit"))
    nl_kit = {p: k for p, k, g in zip(sub["curated_pair_id"], kit, sub["curated_group"]) if g == "AD_NL"}
    for i in sub.index:
        g, p = sub.at[i, "curated_group"], sub.at[i, "curated_pair_id"]
        if g in ("AD_L", "AD_L_ACUTE") and p in nl_kit and kit[i] != nl_kit[p]:
            sub.at[i, "curated_group"] = "EXCLUDE"
            sub.at[i, "curated_reason"] = f"CURATED: kit {kit[i]} differs from this patient's NL sample ({nl_kit[p]})"
    return sub


CURATION_POST = {"GSE36842": _post_GSE36842}


def apply_curation(sheet: pd.DataFrame) -> pd.DataFrame:
    """Add columns curated_group / curated_reason / curated_pair_id. Excluded-platform samples stay excluded."""
    sheet = sheet.copy()
    cg, cr, cp = [], [], []
    for _, r in sheet.iterrows():
        rule = CURATION_RULES.get(r["dataset"])
        if rule is None or str(r["reason"]).startswith("platform "):
            cg.append(r["auto_group"]); cr.append(r["reason"]); cp.append(r["pair_id_auto"])
            continue
        g, why, pid = rule(r)
        cg.append(r["auto_group"] if g is None else g)
        cr.append(r["reason"] if g is None else why)
        cp.append(r["pair_id_auto"] if pid is None else pid)
    sheet["curated_group"], sheet["curated_reason"], sheet["curated_pair_id"] = cg, cr, cp
    for ds_id, fn in CURATION_POST.items():
        idx = sheet.index[sheet["dataset"] == ds_id]
        if len(idx):
            sheet.loc[idx] = fn(sheet.loc[idx])
    sheet["curation_changed_group"] = sheet["curated_group"] != sheet["auto_group"]
    return sheet


def curation_sanity(sheet: pd.DataFrame, group_col: str = "final_group", pair_col: str = "pair_id") -> List[str]:
    """Problems that must block confirmation: one subject contributing >1 sample to the same group."""
    probs = []
    inc = sheet[(sheet[group_col] != "EXCLUDE") & sheet[pair_col].astype(str).str.len().gt(0)
                & ~sheet[pair_col].astype(str).isin(["nan", "None"])]
    dup = inc.groupby(["dataset", "gpl", pair_col, group_col]).size()
    dup = dup[dup > 1]
    for (ds, gpl, pid, grp), n in dup.items():
        probs.append(f"{ds}/{gpl}: subject {pid} has {n} samples in group {grp} (pseudo-replication)")
    return probs


# ════════════════════════════════════════════════════════════════════════════
# 6. EXPRESSION PRE-PROCESSING
# ════════════════════════════════════════════════════════════════════════════
def geo2r_needs_log(x: np.ndarray) -> bool:
    """GEO2R rule: log2-transform if values look unlogged."""
    v = x[np.isfinite(x)]
    if v.size == 0:
        return False
    qx = np.quantile(v, [0.0, 0.25, 0.5, 0.75, 0.99, 1.0])
    return bool((qx[4] > 100) or ((qx[5] - qx[0] > 50) and (qx[1] > 0)))


def quantile_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Quantile normalisation (Bolstad 2003) for a complete matrix (rows=features, cols=samples)."""
    arr = df.to_numpy(dtype=float)
    order = np.argsort(arr, axis=0, kind="mergesort")
    sorted_vals = np.take_along_axis(arr, order, axis=0)
    mean_sorted = sorted_vals.mean(axis=1)
    ranks = stats.rankdata(arr, axis=0, method="average")  # ties -> average of reference quantiles
    out = np.interp(ranks - 1, np.arange(len(mean_sorted)), mean_sorted)
    return pd.DataFrame(out, index=df.index, columns=df.columns)


ENTREZ_COLS = ["Gene ID", "ENTREZ_GENE_ID", "Entrez_Gene_ID", "Entrez Gene", "GENE", "GeneID", "Entrez", "EntrezGeneID", "ENTREZ"]
SYMBOL_COLS = ["Gene symbol", "Gene Symbol", "GENE_SYMBOL", "Symbol", "SYMBOL", "gene_symbol", "ORF", "GeneSymbol"]


def _pick_col(cols: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    low = {c.lower(): c for c in cols}
    for c in candidates:
        if c in cols:
            return c
        if c.lower() in low:
            return low[c.lower()]
    return None


def probe_gene_map(annot: pd.DataFrame) -> pd.DataFrame:
    """Probe -> (gene_key, symbol). Probes mapping to >1 gene ('///') are discarded (ambiguous).
    gene_key = Entrez Gene ID when available, otherwise 'SYM:<symbol>'."""
    cols = list(annot.columns)
    idc = _pick_col(cols, ["ID"])
    ec, sc = _pick_col(cols, ENTREZ_COLS), _pick_col(cols, SYMBOL_COLS)
    if idc is None or (ec is None and sc is None and "gene_assignment" not in cols):
        raise ValueError(f"Platform table lacks ID and gene columns. Columns: {cols[:20]}")
    m = pd.DataFrame({"probe": annot[idc].astype(str)})
    m["entrez"] = annot[ec].astype(str).str.strip() if ec else ""
    m["symbol"] = annot[sc].astype(str).str.strip() if sc else ""
    if "gene_assignment" in cols and (ec is None or (m["entrez"] == "").all()):
        # Affymetrix Gene ST: "NM_x // SYMBOL // desc // cyto // ENTREZ /// ..."
        # several '///'-separated transcripts often belong to ONE gene: keep the probe set if exactly one
        # distinct Entrez ID is listed, discard it if several genes are listed (ambiguous).
        def _ga(x):
            ents, syms = set(), set()
            for part in str(x).split("///"):
                f = [y.strip() for y in part.split("//")]
                if len(f) >= 5 and f[4] not in ("", "---"):
                    ents.add(f[4]); syms.add(f[1])
            return (next(iter(ents)), next(iter(syms))) if len(ents) == 1 and len(syms) == 1 else ("", "")
        parsed = annot["gene_assignment"].map(_ga)
        m["entrez"] = [e for e, _ in parsed]
        m["symbol"] = [y for _, y in parsed]
    bad = lambda s: s.str.contains("///|//", regex=True) | s.isin(["", "nan", "---", "NA", "None"])
    m.loc[bad(m["entrez"]), "entrez"] = ""
    m.loc[bad(m["symbol"]), "symbol"] = ""
    m["entrez"] = m["entrez"].str.replace(r"\.0$", "", regex=True)
    m = m[(m["entrez"] != "") | (m["symbol"] != "")].copy()
    m["gene_key"] = np.where(m["entrez"] != "", m["entrez"], "SYM:" + m["symbol"].str.upper())
    return m.drop_duplicates("probe").set_index("probe")


def collapse_probes_maxmean(expr: pd.DataFrame, pmap: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """For each gene keep the probe with the highest mean expression (collapseRows 'MaxMean')."""
    common = expr.index.intersection(pmap.index)
    e = expr.loc[common]
    keys = pmap.loc[common, "gene_key"]
    means = e.mean(axis=1)
    best = means.groupby(keys).idxmax()
    out = e.loc[best.values]
    out.index = best.index
    sym = pmap.loc[best.values, "symbol"]
    sym.index = best.index
    return out, sym


def intensity_filter(expr: pd.DataFrame, quantile: float = 0.25) -> pd.Series:
    """Label-independent filter (Bourgon 2010): keep genes whose overall mean exceeds the given quantile."""
    m = expr.mean(axis=1)
    return m > m.quantile(quantile)


def filter_by_expr(counts: pd.DataFrame, group: Sequence, min_count: int = 10, min_total: int = 15,
                   large_n: int = 10, min_prop: float = 0.7) -> pd.Series:
    """Re-implementation of edgeR::filterByExpr (Chen, Lun & Smyth 2016) default behaviour."""
    lib = counts.sum(axis=0).to_numpy(dtype=float)
    g = pd.Series(list(group))
    n_min = g.value_counts().min()
    if n_min > large_n:
        n_min = large_n + (n_min - large_n) * min_prop
    median_lib = np.median(lib)
    cpm_cut = min_count / median_lib * 1e6
    cpm = counts.to_numpy(dtype=float) / lib * 1e6
    keep = (cpm >= cpm_cut).sum(axis=1) >= (n_min - 1e-14)
    keep &= counts.sum(axis=1).to_numpy() >= min_total - 1e-14
    return pd.Series(keep, index=counts.index)


def tmm_factors(counts: pd.DataFrame, logratio_trim: float = 0.3, sum_trim: float = 0.05,
                a_cutoff: float = -1e10) -> np.ndarray:
    """TMM normalisation factors (Robinson & Oshlack 2010), following edgeR::calcNormFactors(method='TMM')."""
    x = counts.to_numpy(dtype=float)
    lib = x.sum(axis=0)
    uq = np.array([np.quantile(x[:, j] / lib[j], 0.75) for j in range(x.shape[1])])
    ref = int(np.argmin(np.abs(uq - uq.mean())))
    f = np.ones(x.shape[1])
    obs_r, n_r = x[:, ref], lib[ref]
    for j in range(x.shape[1]):
        obs, n_o = x[:, j], lib[j]
        with np.errstate(divide="ignore", invalid="ignore"):
            logR = np.log2((obs / n_o) / (obs_r / n_r))
            absE = (np.log2(obs / n_o) + np.log2(obs_r / n_r)) / 2
            v = (n_o - obs) / n_o / obs + (n_r - obs_r) / n_r / obs_r
        fin = np.isfinite(logR) & np.isfinite(absE) & (absE > a_cutoff)
        logR, absE, v = logR[fin], absE[fin], v[fin]
        if logR.size == 0 or np.max(np.abs(logR)) < 1e-6:
            continue
        n = logR.size
        lo_l, hi_l = math.floor(n * logratio_trim) + 1, n + 1 - math.floor(n * logratio_trim)
        lo_s, hi_s = math.floor(n * sum_trim) + 1, n + 1 - math.floor(n * sum_trim)
        rl, rs = stats.rankdata(logR), stats.rankdata(absE)
        keep = (rl >= lo_l) & (rl <= hi_l) & (rs >= lo_s) & (rs <= hi_s)
        f[j] = 2 ** (np.sum(logR[keep] / v[keep]) / np.sum(1 / v[keep]))
    return f / np.exp(np.mean(np.log(f)))


def log_cpm(counts: pd.DataFrame, norm_factors: Optional[np.ndarray] = None) -> pd.DataFrame:
    lib = counts.sum(axis=0).to_numpy(dtype=float)
    if norm_factors is not None:
        lib = lib * norm_factors
    y = np.log2((counts.to_numpy(dtype=float) + 0.5) / (lib + 1.0) * 1e6)
    return pd.DataFrame(y, index=counts.index, columns=counts.columns)


# ════════════════════════════════════════════════════════════════════════════
# 7. LIMMA (linear model + empirical Bayes) and VOOM - NumPy implementation
# ════════════════════════════════════════════════════════════════════════════
def lm_fit(y: np.ndarray, X: np.ndarray, w: Optional[np.ndarray] = None) -> dict:
    """Gene-wise (weighted) least squares. y: genes x samples; X: samples x p; w: genes x samples or None."""
    G, n = y.shape
    p = X.shape[1]
    if w is None:
        XtX_inv = np.linalg.pinv(X.T @ X)
        beta = y @ X @ XtX_inv.T
        resid = y - beta @ X.T
        s2 = (resid ** 2).sum(axis=1) / (n - p)
        su = np.tile(np.sqrt(np.diag(XtX_inv)), (G, 1))
    else:
        XtWX = np.einsum("np,gn,nq->gpq", X, w, X)
        XtWy = np.einsum("np,gn,gn->gp", X, w, y)
        inv = np.linalg.pinv(XtWX)
        beta = np.einsum("gpq,gq->gp", inv, XtWy)
        resid = y - beta @ X.T
        s2 = (w * resid ** 2).sum(axis=1) / (n - p)
        su = np.sqrt(np.einsum("gpp->gp", inv))
    return {"coef": beta, "stdev_unscaled": su, "sigma2": s2, "df_residual": np.full(G, float(n - p)),
            "Amean": np.nanmean(y, axis=1)}


def trigamma_inverse(x: np.ndarray) -> np.ndarray:
    """Inverse of the trigamma function (Newton iteration, as in limma::trigammaInverse)."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.empty_like(x)
    big, small = x > 1e7, x < 1e-6
    y[big] = 1 / np.sqrt(x[big])
    y[small] = 1 / x[small]
    mid = ~(big | small)
    ym = 0.5 + 1 / x[mid]
    for _ in range(50):
        tri = special.polygamma(1, ym)
        dif = tri * (1 - tri / x[mid]) / special.polygamma(2, ym)
        ym = ym + dif
        if np.max(-dif / ym) < 1e-8:
            break
    y[mid] = ym
    return y


def fit_f_dist(s2: np.ndarray, df1: np.ndarray) -> Tuple[float, float]:
    """Moment estimation of the scaled-F prior (Smyth 2004, limma::fitFDist without covariate)."""
    ok = np.isfinite(s2) & (df1 > 1e-15) & np.isfinite(df1)
    x = np.maximum(s2[ok], 0)
    d = df1[ok]
    med = np.median(x)
    if med == 0:
        med = 1.0
    x = np.maximum(x, 1e-5 * med)
    z = np.log(x)
    e = z - special.digamma(d / 2) + np.log(d / 2)
    emean = e.mean()
    evar = np.sum((e - emean) ** 2) / (len(e) - 1) - np.mean(special.polygamma(1, d / 2))
    if evar > 0:
        df2 = 2 * trigamma_inverse(np.array([evar]))[0]
        s20 = math.exp(emean + special.digamma(df2 / 2) - math.log(df2 / 2))
    else:
        df2 = np.inf
        s20 = math.exp(emean)
    return float(s20), float(df2)


def ebayes(fit: dict) -> dict:
    """Empirical-Bayes moderated t statistics (Smyth 2004)."""
    s2, d = fit["sigma2"], fit["df_residual"]
    s20, d0 = fit_f_dist(s2, d)
    if np.isinf(d0):
        s2_post = np.full_like(s2, s20)
    else:
        s2_post = (d0 * s20 + d * s2) / (d0 + d)
    df_total = np.minimum(d + d0, np.sum(d)) if np.isfinite(d0) else np.full_like(d, np.sum(d))
    t = fit["coef"] / (fit["stdev_unscaled"] * np.sqrt(s2_post)[:, None])
    p = 2 * stats.t.sf(np.abs(t), df_total[:, None])
    out = dict(fit)
    out.update({"s2_prior": s20, "df_prior": d0, "s2_post": s2_post, "t": t, "p_value": p, "df_total": df_total})
    return out


def voom_weights(counts: pd.DataFrame, X: np.ndarray, norm_factors: np.ndarray, span: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """voom (Law et al. 2014). Returns (logCPM matrix, precision weights)."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    lib = counts.sum(axis=0).to_numpy(dtype=float) * norm_factors
    y = np.log2((counts.to_numpy(dtype=float) + 0.5) / (lib + 1) * 1e6)
    fit = lm_fit(y, X)
    sx = fit["Amean"] + np.mean(np.log2(lib + 1)) - np.log2(1e6)
    sy = np.sqrt(np.sqrt(fit["sigma2"]))
    allzero = counts.sum(axis=1).to_numpy() == 0
    lo = lowess(sy[~allzero], sx[~allzero], frac=span, return_sorted=True)
    fitted_logcpm = fit["coef"] @ X.T
    fitted_count = 2 ** fitted_logcpm * 1e-6 * (lib + 1)
    fitted_logcount = np.log2(fitted_count)
    pred = np.interp(fitted_logcount, lo[:, 0], lo[:, 1])  # constant extrapolation (rule = 2)
    w = 1 / np.maximum(pred, 1e-8) ** 4
    return y, w


def limma_contrast(y: np.ndarray, X: np.ndarray, coef_index: int, w: Optional[np.ndarray] = None) -> pd.DataFrame:
    fit = ebayes(lm_fit(y, X, w))
    t = fit["t"][:, coef_index]
    df_tot = fit["df_total"]
    return pd.DataFrame({
        "logFC": fit["coef"][:, coef_index],
        "AveExpr": fit["Amean"],
        "t": t,
        "P.Value": fit["p_value"][:, coef_index],
        "p_up": stats.t.sf(t, df_tot),
        "p_down": stats.t.cdf(t, df_tot),
        "df_total": df_tot,
        "s2_prior": fit["s2_prior"],
        "df_prior": fit["df_prior"],
    })


def build_design(groups: Sequence[str], case: str, pairs: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, int]:
    """Design matrix: intercept + case indicator (+ subject dummies for paired designs). Returns (X, coef index)."""
    g = np.array([1.0 if x == case else 0.0 for x in groups])
    cols = [np.ones(len(g)), g]
    if pairs is not None:
        lev = sorted(set(pairs))
        for lv in lev[1:]:
            cols.append(np.array([1.0 if p == lv else 0.0 for p in pairs]))
    return np.column_stack(cols), 1


# ════════════════════════════════════════════════════════════════════════════
# 8. EFFECT SIZES AND META-ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
def hedges_g(case: np.ndarray, ctrl: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Hedges' g (bias-corrected SMD, case - control) and its variance (Borenstein et al. 2009, eqs 4.18-4.24).
    case/ctrl: genes x samples arrays (NaN allowed)."""
    n1 = np.sum(np.isfinite(case), axis=1).astype(float)
    n2 = np.sum(np.isfinite(ctrl), axis=1).astype(float)
    m1, m2 = np.nanmean(case, axis=1), np.nanmean(ctrl, axis=1)
    v1, v2 = np.nanvar(case, axis=1, ddof=1), np.nanvar(ctrl, axis=1, ddof=1)
    sp = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (m1 - m2) / sp
        vd = (n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2))
        J = 1 - 3 / (4 * (n1 + n2 - 2) - 1)
    g, vg = J * d, J ** 2 * vd
    bad = (n1 < 2) | (n2 < 2) | ~np.isfinite(g) | (sp <= 0)
    g[bad], vg[bad] = np.nan, np.nan
    return g, vg


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaN-aware)."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    n = pv.size
    if n == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def neglog10_two_sided_from_z(z: np.ndarray) -> np.ndarray:
    """-log10 two-sided normal p computed in log space (no underflow)."""
    return -(np.log(2) + stats.norm.logsf(np.abs(z))) / np.log(10)


def rem_dl(G: np.ndarray, V: np.ndarray) -> pd.DataFrame:
    """Vectorised DerSimonian-Laird random-effects meta-analysis.
    G, V: genes x studies effect sizes and variances (NaN = gene not measured in that study)."""
    ok = np.isfinite(G) & np.isfinite(V) & (V > 0)
    k = ok.sum(axis=1)
    W = np.where(ok, 1 / np.where(ok, V, 1), 0.0)
    Gz = np.where(ok, G, 0.0)
    sw = W.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        fe = (W * Gz).sum(axis=1) / sw
        Q = (W * (Gz - fe[:, None]) ** 2 * ok).sum(axis=1)
        c = sw - (W ** 2).sum(axis=1) / sw
        tau2 = np.maximum(0.0, (Q - (k - 1)) / c)
        tau2 = np.where(k > 1, tau2, 0.0)
        Ws = np.where(ok, 1 / (np.where(ok, V, 1) + tau2[:, None]), 0.0)
        est = (Ws * Gz).sum(axis=1) / Ws.sum(axis=1)
        se = np.sqrt(1 / Ws.sum(axis=1))
        z = est / se
        I2 = np.where((Q > 0) & (k > 1), np.maximum(0, (Q - (k - 1)) / Q) * 100, 0.0)
    p = 2 * stats.norm.sf(np.abs(z))
    Qp = np.where(k > 1, stats.chi2.sf(Q, np.maximum(k - 1, 1)), np.nan)
    res = pd.DataFrame({"k": k, "g_pooled": est, "se": se, "z": z, "p": p,
                        "neglog10p": neglog10_two_sided_from_z(z),
                        "ci_low": est - 1.959964 * se, "ci_high": est + 1.959964 * se,
                        "tau2": tau2, "Q": Q, "Q_p": Qp, "I2": I2})
    res.loc[k == 0, ["g_pooled", "se", "z", "p", "neglog10p", "ci_low", "ci_high"]] = np.nan
    return res


def fisher_combine(P: np.ndarray) -> np.ndarray:
    """Fisher's sum-of-logs over studies (NaN ignored). P: genes x studies one-sided p-values."""
    ok = np.isfinite(P)
    lp = np.where(ok, np.log(np.clip(P, 1e-300, 1.0)), 0.0)
    stat = -2 * lp.sum(axis=1)
    k = ok.sum(axis=1)
    out = np.where(k > 0, stats.chi2.sf(stat, 2 * np.maximum(k, 1)), np.nan)
    return out


# ════════════════════════════════════════════════════════════════════════════
# 9. CROSS-SPECIES STATISTICS
# ════════════════════════════════════════════════════════════════════════════
def meng_test(r1: float, r2: float, r12: float, n: int) -> Tuple[float, float]:
    """Meng, Rosenthal & Rubin (1992): compare two correlations r1=cor(X,Y), r2=cor(X,Z) that share X;
    r12 = cor(Y,Z). Returns (z, two-sided p)."""
    z1, z2 = np.arctanh(r1), np.arctanh(r2)
    rbar2 = (r1 ** 2 + r2 ** 2) / 2
    f = min((1 - r12) / (2 * (1 - rbar2)), 1.0)
    h = (1 - f * rbar2) / (1 - rbar2)
    z = (z1 - z2) * math.sqrt((n - 3) / (2 * (1 - r12) * h))
    return float(z), float(2 * stats.norm.sf(abs(z)))


def rrho2(score1: pd.Series, score2: pd.Series, n_bins: int = 100) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Stratified rank-rank hypergeometric overlap, RRHO2 (Cahill et al. 2018, Sci Rep 8:9588).
    score1/score2: signed scores (e.g. sign(effect) * -log10 p) indexed by gene; high = up-regulated.
    For threshold i in list A the gene set is A[:i] (the most up-regulated genes) when i lies in the up-regulated
    part of A, and A[i:] (the most down-regulated genes) when i lies in the down-regulated part; same for B.
    Cell value = -log10 hypergeometric p of the overlap, signed + for enrichment and - for depletion.
    Returns (matrix [rows = list A thresholds, cols = list B thresholds], thresholds, quadrant maxima)."""
    common = score1.index.intersection(score2.index)
    a = score1.loc[common].sort_values(ascending=False)
    b = score2.loc[common].sort_values(ascending=False)
    N = len(common)
    pos_a = pd.Series(np.arange(N), index=a.index).loc[common].to_numpy()
    pos_b = pd.Series(np.arange(N), index=b.index).loc[common].to_numpy()
    split_a, split_b = int((a > 0).sum()), int((b > 0).sum())
    step = max(1, N // n_bins)
    ths = np.arange(step, N, step)
    M = np.zeros((len(ths), len(ths)))
    sets_a = [(pos_a < t) if t <= split_a else (pos_a >= t) for t in ths]
    sets_b = [(pos_b < t) if t <= split_b else (pos_b >= t) for t in ths]
    for i, sa in enumerate(sets_a):
        Ka = int(sa.sum())
        for j, sb in enumerate(sets_b):
            Kb = int(sb.sum())
            k = int(np.count_nonzero(sa & sb))
            if Ka == 0 or Kb == 0:
                continue
            if k >= Ka * Kb / N:
                M[i, j] = -np.log10(max(stats.hypergeom.sf(k - 1, N, Ka, Kb), 1e-300))
            else:
                M[i, j] = np.log10(max(stats.hypergeom.cdf(k, N, Ka, Kb), 1e-300))
    ia, ib = ths <= split_a, ths <= split_b
    def _mx(r, c):
        sub = M[np.ix_(r, c)]
        return float(sub.max()) if sub.size else float("nan")
    quad = {"up_up": _mx(ia, ib), "down_down": _mx(~ia, ~ib), "up_down": _mx(ia, ~ib), "down_up": _mx(~ia, ib),
            "n_genes": N, "split_a": split_a, "split_b": split_b}
    return M, ths, quad


def spearman_boot_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = SEED) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    r = stats.spearmanr(x, y).statistic
    n = len(x)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        bs.append(stats.spearmanr(x[i], y[i]).statistic)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return float(r), float(lo), float(hi)


# ════════════════════════════════════════════════════════════════════════════
# 10. ENSEMBL BIOMART ORTHOLOGUES (dog -> human)
# ════════════════════════════════════════════════════════════════════════════
BIOMART_HOSTS = ["https://www.ensembl.org", "https://useast.ensembl.org", "https://asia.ensembl.org"]


def biomart_query(dataset_name: str, attributes: List[str], cache_name: str) -> pd.DataFrame:
    attrs = "".join(f'<Attribute name="{a}"/>' for a in attributes)
    xml = ('<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query><Query virtualSchemaName="default" '
           'formatter="TSV" header="1" uniqueRows="1" count="" datasetConfigVersion="0.6">'
           f'<Dataset name="{dataset_name}" interface="default">{attrs}</Dataset></Query>')
    from urllib.parse import quote

    last = None
    for host in BIOMART_HOSTS:
        try:
            raw = http_get(f"{host}/biomart/martservice?query={quote(xml)}", cache_name=cache_name, retries=2)
            txt = _maybe_gunzip(raw)
            if txt.startswith("Query ERROR") or "\t" not in txt.splitlines()[0]:
                raise RuntimeError(txt[:300])
            df = pd.read_csv(io.StringIO(txt), sep="\t", dtype=str)
            df.columns = attributes
            return df
        except Exception as e:  # noqa
            last = e
            p = os.path.join(cache_dir(), cache_name)
            if os.path.exists(p):
                os.remove(p)
    raise RuntimeError(f"BioMart query failed on all mirrors: {last}")


def build_dog_human_orthologs() -> pd.DataFrame:
    """Dog gene (Ensembl, Entrez, symbol) -> human gene (Ensembl, Entrez, symbol) with orthology type/confidence."""
    homo = biomart_query("clfamiliaris_gene_ensembl",
                         ["ensembl_gene_id", "external_gene_name", "hsapiens_homolog_ensembl_gene",
                          "hsapiens_homolog_associated_gene_name", "hsapiens_homolog_orthology_type",
                          "hsapiens_homolog_orthology_confidence", "hsapiens_homolog_perc_id",
                          "hsapiens_homolog_perc_id_r1"], "biomart_dog_human_homologs.tsv")
    homo.columns = ["dog_ensembl", "dog_symbol", "human_ensembl", "human_symbol", "orthology_type",
                    "orthology_confidence", "pct_id_dog", "pct_id_human"]
    dog_x = biomart_query("clfamiliaris_gene_ensembl", ["ensembl_gene_id", "entrezgene_id"], "biomart_dog_entrez.tsv")
    dog_x.columns = ["dog_ensembl", "dog_entrez"]
    hum_x = biomart_query("hsapiens_gene_ensembl", ["ensembl_gene_id", "entrezgene_id", "hgnc_symbol"], "biomart_human_entrez.tsv")
    hum_x.columns = ["human_ensembl", "human_entrez", "hgnc_symbol"]
    homo = homo.dropna(subset=["human_ensembl"])
    homo = homo.merge(dog_x.dropna(), on="dog_ensembl", how="left").merge(hum_x.dropna(subset=["human_entrez"]), on="human_ensembl", how="left")
    for c in ["dog_entrez", "human_entrez"]:
        homo[c] = homo[c].astype(str).str.replace(r"\.0$", "", regex=True).replace("nan", "")
    return homo


ORTHO_COLS = ["dog_ensembl", "dog_symbol", "human_ensembl", "human_symbol", "orthology_type",
              "orthology_confidence", "pct_id_dog", "pct_id_human", "dog_entrez", "human_entrez"]


def normalise_orthologs(orth: pd.DataFrame) -> pd.DataFrame:
    """Make ID columns clean strings. A CSV re-read without dtype=str turns Entrez IDs into floats
    ('1234.0'), which silently breaks every join with the human gene keys ('1234')."""
    orth = orth.copy()
    for c in ORTHO_COLS:
        if c not in orth.columns:
            orth[c] = ""
        orth[c] = orth[c].astype(str).str.strip().replace({"nan": "", "None": "", "NaN": ""})
    for c in ["dog_entrez", "human_entrez"]:
        orth[c] = orth[c].str.replace(r"\.0$", "", regex=True)
    return orth


def ncbi_dog_human_orthologs() -> pd.DataFrame:
    """Fallback: NCBI Gene orthologs (gene_orthologs.gz), human 9606 <-> dog 9615, Entrez based.
    One-to-one = each ID occurs once in the human-dog pair list."""
    raw = http_get("https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene_orthologs.gz", cache_name="ncbi_gene_orthologs.gz")
    txt = _maybe_gunzip(raw)
    rows = []
    for line in txt.splitlines():
        f = line.split("\t")
        if len(f) < 5:
            continue
        if f[0] == "9606" and f[3] == "9615":
            rows.append((f[4], f[1]))
        elif f[0] == "9615" and f[3] == "9606":
            rows.append((f[1], f[4]))
    df = pd.DataFrame(sorted(set(rows)), columns=["dog_entrez", "human_entrez"])
    nd, nh = df["dog_entrez"].value_counts(), df["human_entrez"].value_counts()
    one = df["dog_entrez"].map(nd).eq(1) & df["human_entrez"].map(nh).eq(1)
    df["orthology_type"] = np.where(one, "ortholog_one2one", "ortholog_one2many_or_many2many")
    hann = fetch_ncbi_human_annot()
    df["human_symbol"] = df["human_entrez"].map(dict(zip(hann["GeneID"], hann["Symbol"]))).fillna("")
    df["orthology_confidence"] = "NCBI"
    return normalise_orthologs(df)


def clean_one2one_entrez(orth: pd.DataFrame, dog_gene_info: Optional[pd.DataFrame] = None,
                         human_symbols: Optional[Dict[str, str]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Strict one-to-one dog<->human orthologue table at the NCBI GeneID level (added in 2.3.0).

    Ensembl orthology is defined between Ensembl genes. One Ensembl gene can carry several NCBI GeneID cross-references
    (merged or read-through models), so an Ensembl 'one2one' pair can become one-to-many after conversion to GeneIDs.
    Example found in v2.2.2: Ensembl dog gene ENSCAFG00845018353 lists dog GeneIDs 474865 (PSMB8) and 474866 (TAP1)
    and is the one2one orthologue of human TAP1, so canine PSMB8 data were assigned to human TAP1.
    Rule: keep Ensembl one2one pairs with both GeneIDs; when a dog or human GeneID occurs in more than one pair, keep only
    the pair whose current NCBI dog symbol equals the current NCBI human symbol; drop every GeneID that is still not
    unique. Returns (clean pairs, report of all ambiguous pairs with the decision)."""
    o = normalise_orthologs(orth)
    o = o[(o["orthology_type"] == "ortholog_one2one") & (o["dog_entrez"] != "") & (o["human_entrez"] != "")]
    o = o.drop_duplicates(["dog_entrez", "human_entrez"]).copy()
    dsym = {}
    if dog_gene_info is not None and len(dog_gene_info):
        dsym = dict(zip(dog_gene_info["GeneID"].astype(str), dog_gene_info["Symbol"].astype(str)))
    o["ncbi_dog_symbol"] = o["dog_entrez"].map(dsym).fillna(o["dog_symbol"])
    hs = human_symbols or {}
    o["ncbi_human_symbol"] = o["human_entrez"].map(hs).fillna(o["human_symbol"])
    o["symbols_match"] = o["ncbi_dog_symbol"].str.upper() == o["ncbi_human_symbol"].str.upper()
    amb = o["dog_entrez"].duplicated(keep=False) | o["human_entrez"].duplicated(keep=False)
    keep = o[~amb | o["symbols_match"]]
    keep = keep[~keep["dog_entrez"].duplicated(keep=False) & ~keep["human_entrez"].duplicated(keep=False)].copy()
    rep = o[amb].copy()
    kept_pairs = set(zip(keep["dog_entrez"], keep["human_entrez"]))
    rep["decision"] = ["kept (symbols match)" if (d, h) in kept_pairs else "dropped (ambiguous GeneID mapping)"
                       for d, h in zip(rep["dog_entrez"], rep["human_entrez"])]
    keep["mapping_status"] = np.where(amb.reindex(keep.index).fillna(False), "resolved by symbol", "unique")
    return keep.reset_index(drop=True), rep.sort_values(["human_entrez", "dog_entrez"]).reset_index(drop=True)


def dog_symbol_lookup(orth: pd.DataFrame, clean: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Symbol rescue for canine keys that are not in the clean GeneID table (added in 2.3.0), e.g. an array annotated
    with an older dog GeneID (ISG15: array 479575, Ensembl cross-reference 100855667).
    Only Ensembl one2one pairs in which the Ensembl dog gene name equals the human gene name are used; the name must
    belong to a single Ensembl dog gene and point to a single human gene. map_dog_key() additionally requires the
    current NCBI symbol of the canine key to equal that name. Indexed by upper-case symbol."""
    o = normalise_orthologs(orth)
    o = o[(o["orthology_type"] == "ortholog_one2one") & (o["human_entrez"] != "")].copy()
    o["ds"] = o["dog_symbol"].str.upper()
    o = o[(o["ds"] != "") & (o["ds"] == o["human_symbol"].str.upper())]
    n_models = o.groupby("ds")["dog_ensembl"].nunique()
    n_human = o.groupby("ds")["human_entrez"].nunique()
    ok = set(n_models[n_models == 1].index) & set(n_human[n_human == 1].index)
    r = o[o["ds"].isin(ok)].drop_duplicates("ds").copy()
    r["mapping_status"] = "symbol rescue (dog symbol = Ensembl dog name = human name)"
    return r.set_index("ds")


def map_dog_key(key: str, symbol: str, clean_by_dog: pd.DataFrame, rescue: pd.DataFrame,
                dropped_dog_ids: set) -> Optional[pd.Series]:
    """Canine gene key (dog GeneID or 'SYM:x') -> one clean orthologue row, or None (added in 2.3.0).
    A dog GeneID that was dropped as ambiguous is never rescued by symbol."""
    k = str(key)
    if k.isdigit():
        if k in clean_by_dog.index:
            return clean_by_dog.loc[k]
        if k in dropped_dog_ids:
            return None
    s = str(symbol).upper()
    if s in rescue.index:
        return rescue.loc[s]
    return None


MIN_ONE2ONE_PAIRS = 5000  # sanity floor (real Ensembl dog-human: ~16-17k one-to-one pairs)


def load_dog_human_orthologs(cache_csv: str) -> Tuple[pd.DataFrame, str]:
    """Ensembl BioMart (primary) -> cached Ensembl table from an earlier run -> NCBI gene_orthologs."""
    try:
        orth = normalise_orthologs(build_dog_human_orthologs())
        if (orth["orthology_type"] == "ortholog_one2one").sum() < MIN_ONE2ONE_PAIRS:
            raise RuntimeError(f"only {(orth['orthology_type'] == 'ortholog_one2one').sum()} one-to-one pairs")
        orth.to_csv(cache_csv, index=False)
        return orth, f"Ensembl BioMart (fresh, {time.strftime('%Y-%m-%d')})"
    except Exception as e:  # noqa
        err = str(e)[:200]
    if os.path.exists(cache_csv):
        orth = normalise_orthologs(pd.read_csv(cache_csv, dtype=str, keep_default_na=False))
        if (orth["orthology_type"] == "ortholog_one2one").sum() >= MIN_ONE2ONE_PAIRS:
            return orth, f"Ensembl BioMart (cached file {os.path.basename(cache_csv)}; fresh query failed: {err})"
    orth = ncbi_dog_human_orthologs()
    return orth, f"NCBI gene_orthologs fallback (Ensembl failed: {err})"


# ════════════════════════════════════════════════════════════════════════════
# 11. FIGURES
# ════════════════════════════════════════════════════════════════════════════
# Okabe-Ito categorical palette (colour-vision-deficiency safe), fixed order.
PAL = {"human": "#0072B2", "canine": "#D55E00", "shared": "#009E73", "psoriasis": "#E69F00",
       "other": "#CC79A7", "light": "#56B4E9", "grey": "#9A9A9A", "up": "#B2182B", "down": "#2166AC"}
DPI = 300


def set_style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "savefig.dpi": DPI, "figure.dpi": 110, "pdf.fonttype": 42,
        "ps.fonttype": 42, "svg.fonttype": "none", "axes.grid": False, "legend.frameon": False,
    })


def save_figure(fig, folder: str, name: str, formats=("png", "tiff", "pdf", "svg")) -> List[str]:
    """Save a single figure at 300 DPI in several formats (PNG/TIFF raster, PDF/SVG vector)."""
    import matplotlib.pyplot as plt

    paths = []
    for ext in formats:
        p = os.path.join(folder, f"{name}.{ext}")
        kw = dict(dpi=DPI, bbox_inches="tight", facecolor="white")
        if ext == "tiff":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(p, **kw)
        paths.append(p)
    plt.close(fig)
    return paths


def write_table(df: pd.DataFrame, folder: str, name: str, index: bool = False, excel: bool = False) -> str:
    p = os.path.join(folder, f"{name}.csv")
    df.to_csv(p, index=index)
    if excel:
        with pd.ExcelWriter(os.path.join(folder, f"{name}.xlsx"), engine="openpyxl") as xw:
            df.to_excel(xw, index=index, sheet_name=name[:31])
    return p


# ════════════════════════════════════════════════════════════════════════════
# 12. LITERATURE / ANNOTATION SERVICES (PubMed E-utilities, MyGene.info)
# ════════════════════════════════════════════════════════════════════════════
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
NCBI_API_KEY = os.environ.get("NCBI_API_KEY", "")
_last_call = [0.0]

COMMON_WORD_ALIASES = {"CAN", "FOR", "THE", "AND", "NOT", "ALL", "SET", "MAP", "CAT", "DOG", "GAP", "HAS", "ACT", "AGE",
                       "AIM", "ARC", "BAD", "BAT", "CAP", "CAR", "CELL", "COPE", "CUT", "DAN", "END", "FAT", "FIT",
                       "GAS", "HOT", "KIT", "LAB", "LIGHT", "MAX", "MET", "MIN", "MASS", "PIGS", "RAN", "RAT", "REST",
                       "SHE", "SON", "SPA", "TEN", "TIP", "TOP", "WAS", "WAR", "IMPACT", "ACTIVE", "SDS", "PIP"}


def clean_aliases(symbol: str, aliases: Iterable[str], max_n: int = 8) -> List[str]:
    """Keep informative aliases: >=3 characters, not common English words, not purely numeric."""
    out = []
    for a in aliases:
        a = str(a).strip()
        if len(a) < 3 or a.upper() in COMMON_WORD_ALIASES or a.isdigit() or a.upper() == symbol.upper():
            continue
        if not re.search(r"[A-Za-z]", a) or re.search(r'["\[\]]', a):
            continue
        out.append(a)
    return list(dict.fromkeys(out))[:max_n]


def mygene_info(entrez_ids: List[str], species: str = "human") -> pd.DataFrame:
    """Symbol, aliases, name and gene type for Entrez IDs (MyGene.info; Xin et al. 2016 Genome Biol)."""
    import requests

    rows = []
    ids = [str(i) for i in entrez_ids if str(i).isdigit()]
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        r = None
        for attempt in range(4):
            try:
                r = requests.post("https://mygene.info/v3/gene",
                                  data={"ids": ",".join(chunk), "fields": "symbol,alias,name,type_of_gene", "species": species},
                                  timeout=120)
                r.raise_for_status()
                break
            except Exception:
                time.sleep(3 * (attempt + 1))
        if r is None or not r.ok:
            raise RuntimeError("MyGene.info request failed repeatedly.")
        for h in r.json():
            al = h.get("alias", [])
            al = [al] if isinstance(al, str) else (al or [])
            rows.append({"entrez": str(h.get("query")), "symbol_mg": h.get("symbol", ""), "aliases": "|".join(al),
                         "name": h.get("name", ""), "type_of_gene": h.get("type_of_gene", "")})
    return pd.DataFrame(rows).drop_duplicates("entrez")


def pubmed_search(term: str, retmax: int = 5) -> Tuple[int, List[str]]:
    """PubMed esearch: returns (hit count, first PMIDs). Respects NCBI rate limits (3/s, 10/s with API key)."""
    import requests

    gap = 0.11 if NCBI_API_KEY else 0.36
    wait = gap - (time.time() - _last_call[0])
    if wait > 0:
        time.sleep(wait)
    params = {"db": "pubmed", "term": term, "retmode": "json", "retmax": retmax}
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    for attempt in range(5):
        try:
            _last_call[0] = time.time()
            r = requests.get(EUTILS, params=params, timeout=60)
            if r.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            js = r.json()["esearchresult"]
            return int(js.get("count", 0)), list(js.get("idlist", []))
        except Exception:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"PubMed query failed: {term[:120]}")


def gene_tiab_clause(symbol: str, aliases: List[str]) -> str:
    terms = [symbol] + list(aliases)
    return "(" + " OR ".join(f'"{t}"[tiab]' for t in terms) + ")"


AD_HUMAN_CLAUSE = '("atopic dermatitis"[tiab] OR "atopic eczema"[tiab] OR "atopic dermatitides"[tiab])'
AD_CANINE_CLAUSE = ('("atopic dermatitis"[tiab] OR "atopic eczema"[tiab] OR "canine atopic"[tiab]) AND '
                    '(dog[tiab] OR dogs[tiab] OR canine[tiab] OR "Canis familiaris"[tiab] OR "Dogs"[MeSH])')


# ════════════════════════════════════════════════════════════════════════════
# 13. PATHWAY TOOLS (g:Profiler ORA, Enrichr libraries for GSEA)
# ════════════════════════════════════════════════════════════════════════════
def gprofiler_ora(genes: List[str], background: List[str], sources=("GO:BP", "REAC", "WP", "KEGG"),
                  organism: str = "hsapiens") -> pd.DataFrame:
    """Over-representation (g:Profiler; Kolberg et al. 2023 NAR) with a CUSTOM background and BH-FDR."""
    from gprofiler import GProfiler

    if len(genes) < 3:
        return pd.DataFrame()
    gp = GProfiler(return_dataframe=True)
    res = gp.profile(organism=organism, query=list(genes), sources=list(sources), background=list(background),
                     domain_scope="custom", significance_threshold_method="fdr", user_threshold=0.05,
                     no_evidences=False, no_iea=False)
    return res


def get_gene_sets(name_prefix: str) -> Tuple[str, Dict[str, List[str]]]:
    """Download an Enrichr library via gseapy (newest version matching the prefix)."""
    import gseapy as gp

    names = gp.get_library_name(organism="Human")
    cands = sorted([n for n in names if n.startswith(name_prefix)])
    if not cands:
        raise RuntimeError(f"No Enrichr library starts with {name_prefix}")
    lib = cands[-1]
    return lib, gp.get_library(name=lib, organism="Human")


# ════════════════════════════════════════════════════════════════════════════
# 14. REUSABLE PLOTS
# ════════════════════════════════════════════════════════════════════════════
def plot_volcano(df: pd.DataFrame, x: str, y: str, sig: str, label_col: str, title: str, xlab: str, ylab: str,
                 n_label: int = 12):
    import matplotlib.pyplot as plt

    set_style()
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    d = df.dropna(subset=[x, y])
    ns = d[~d[sig]]
    up = d[d[sig] & (d[x] > 0)]
    dn = d[d[sig] & (d[x] < 0)]
    ax.scatter(ns[x], ns[y], s=3, c=PAL["grey"], alpha=0.5, linewidths=0, rasterized=True, label="Not significant")
    ax.scatter(up[x], up[y], s=5, c=PAL["up"], linewidths=0, rasterized=True, label=f"Up (n={len(up)})")
    ax.scatter(dn[x], dn[y], s=5, c=PAL["down"], linewidths=0, rasterized=True, label=f"Down (n={len(dn)})")
    top = pd.concat([up.nlargest(n_label // 2, y), dn.nlargest(n_label // 2, y)])
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=6, markerscale=2)
    label_points(ax, top[x].to_numpy(), top[y].to_numpy(), top[label_col].astype(str).tolist())
    return fig


def label_points(ax, xs, ys, labels, fontsize=5.5, italic=True):
    """Non-overlapping point labels (adjustText if available, otherwise simple offsets)."""
    texts = [ax.text(a, b, l, fontsize=fontsize, style="italic" if italic else "normal") for a, b, l in zip(xs, ys, labels)]
    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="#555555", lw=0.4))
    except Exception:
        for i, t in enumerate(texts):
            t.set_position((xs[i], ys[i] * (1 + 0.03 * (i % 3))))


def plot_forest(gene: str, per_study: pd.DataFrame, pooled: pd.Series, title: str):
    """per_study: columns study, g, var_g; pooled: g_pooled, ci_low, ci_high, I2."""
    import matplotlib.pyplot as plt

    set_style()
    d = per_study.dropna(subset=["g"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(3.2, 0.25 * len(d) + 1.0))
    for i, r in d.iterrows():
        se = math.sqrt(r["var_g"])
        ax.errorbar(r["g"], i, xerr=1.96 * se, fmt="s", ms=3, color=PAL["human"], ecolor="#555555", elinewidth=0.7, capsize=1.5)
    yb = len(d) + 0.6
    ax.fill([pooled["ci_low"], pooled["g_pooled"], pooled["ci_high"], pooled["g_pooled"]], [yb, yb + 0.3, yb, yb - 0.3],
            color=PAL["shared"])
    ax.axvline(0, color="#777777", lw=0.6, ls="--")
    ax.set_yticks(list(range(len(d))) + [yb])
    ax.set_yticklabels(list(d["study"]) + [f"Pooled (I²={pooled['I2']:.0f}%)"])
    ax.invert_yaxis()
    ax.set_xlabel("Hedges' g (95% CI)")
    ax.set_title(title, style="italic")
    return fig


def bh_neglog10(neglog10p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg computed on the -log10 scale, so extremely small p-values never underflow.
    Returns -log10(FDR)."""
    x = np.asarray(neglog10p, dtype=float)
    out = np.full_like(x, np.nan)
    ok = np.isfinite(x)
    v = x[ok]
    n = v.size
    if n == 0:
        return out
    order = np.argsort(-v)  # most significant first (= smallest p)
    ranks = np.arange(1, n + 1)
    adj = v[order] - np.log10(n / ranks)          # -log10(p * n / rank)
    adj = np.maximum.accumulate(adj[::-1])[::-1]  # step-up: FDR_i = min_{j>=i}(p_j n / j)
    adj = np.maximum(adj, 0.0)                    # FDR <= 1
    res = np.empty(n)
    res[order] = adj
    out[ok] = res
    return out


# ════════════════════════════════════════════════════════════════════════════
# 15. IPA EXPORT PARSER and PATHWAY HELPERS
# ════════════════════════════════════════════════════════════════════════════
def read_text_any(path: str) -> str:
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            return raw.decode(enc)
        except Exception:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_ipa_table(path: str, key: str = "Canonical Pathways") -> pd.DataFrame:
    """Parse an IPA export (tab-delimited .txt/.xls, or .xlsx). Finds the header row containing `key`."""
    if path.lower().endswith(".xlsx"):
        raw = pd.read_excel(path, header=None, dtype=str)
        hdr = next(i for i in range(len(raw)) if raw.iloc[i].astype(str).str.contains(key, case=False).any())
        df = raw.iloc[hdr + 1:].copy()
        df.columns = [str(c).strip() for c in raw.iloc[hdr]]
    else:
        lines = read_text_any(path).splitlines()
        hdr = next(i for i, l in enumerate(lines) if key.lower() in l.lower() and "\t" in l)
        body = []
        for l in lines[hdr + 1:]:
            if not l.strip():
                break
            body.append(l)
        df = pd.read_csv(io.StringIO("\n".join([lines[hdr]] + body)), sep="\t", dtype=str)
        df.columns = [c.strip() for c in df.columns]
    df = df.dropna(how="all")
    for c in df.columns:
        if re.search(r"log\(|p-value|ratio|z-score|score", c, re.I):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def clean_pathway_name(name: str) -> str:
    s = re.sub(r"\s*\((GO:\d+)\)\s*$", "", str(name))
    s = re.sub(r"\s*R-HSA-\d+\s*$", "", s)
    s = re.sub(r"\s*WP\d+\s*$", "", s)
    s = re.sub(r"^HALLMARK[_ ]", "", s, flags=re.I)
    return s.replace("_", " ").strip()


def jaccard_themes(term_genes: Dict[str, set], order: List[str], threshold: float = 0.5) -> Dict[str, str]:
    """Group redundant terms: greedy assignment in significance order; a term joins the first theme whose
    representative shares Jaccard >= threshold (cf. EnrichmentMap, Merico et al. 2010)."""
    reps, theme = [], {}
    for t in order:
        g = term_genes.get(t, set())
        placed = False
        for r in reps:
            gr = term_genes.get(r, set())
            j = len(g & gr) / max(1, len(g | gr))
            if j >= threshold:
                theme[t] = r
                placed = True
                break
        if not placed:
            reps.append(t)
            theme[t] = t
    return theme
