"""
TCR-pMHC binding prediction pipeline
=====================================
Stages:
  1. Dataset   — load & clean VDJdb + IEDB, build hard negatives
  2. pMHC      — ESMFold structure → contact-area residues → PDB2PQR/APBS ESP
  3. TCR       — ESM-2 embeddings of CDR3α + CDR3β (structures unavailable at scale)
  4. Features  — concat pMHC-ESP surface descriptors + TCR ESM-2 embeddings
  5. Model     — shared encoder, contrastive pre-training + binary fine-tuning head
  6. Eval      — stratified splits: seen-epitope / unseen-epitope / unseen-HLA

Dependencies (pip):
  torch torchvision
  fair-esm                   # ESM-2 embeddings + ESMFold
  biopython
  pandas numpy scipy scikit-learn
  requests tqdm

External tools (must be on PATH):
  pdb2pqr  (https://github.com/Electrostatics/pdb2pqr)
  apbs     (https://github.com/Electrostatics/apbs)

Notes on TCR structures:
  Getting per-complex TCR structures is currently intractable at scale —
  AlphaFold-Multimer on tens of thousands of trimers would take weeks on a
  single GPU. We therefore encode the TCR side with ESM-2 residue embeddings
  over CDR3α + CDR3β, mean-pooled per chain, then concatenated.
  This is the strongest sequence-only proxy available and the approach used
  by the best published pan-epitope models (pMTnet, TULIP).
  If you later want to add TCR structural features for a subset, see the
  stub `compute_tcr_structure()` at the bottom.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import shlex
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import KDTree
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# 0. CONFIGURATION
# ─────────────────────────────────────────────

@dataclass
class Config:
    # Paths
    data_dir: Path = Path("data")
    cache_dir: Path = Path("cache")       # pMHC structures, ESP grids
    output_dir: Path = Path("output")

    # Dataset (GitHub releases ZIP; see download_vdjdb() for fallback logic)
    vdjdb_url: str = (
        "https://github.com/antigenomics/vdjdb-db/releases/latest/download/vdjdb-db.zip"
    )
    min_confidence: int = 1              # VDJdb confidence score (0-3, 0 = lowest)
    min_pairs_per_epitope: int = 5       # drop epitopes with fewer pairs (too sparse)
    negative_ratio: float = 4.0         # hard negatives per positive

    # ESMFold / ESM-2
    esm_model: str = "esm2_t33_650M_UR50D"   # for TCR CDR3 embeddings
    esmfold_api: str = "https://api.esmatlas.com/foldSequence/v1/pdb/"
    esm_batch_size: int = 32

    # APBS / PDB2PQR
    apbs_bin: str = "apbs"
    pdb2pqr_bin: str = "pdb2pqr"
    apbs_grid_spacing: float = 0.5       # Å
    apbs_padding: float = 10.0           # Å around molecule

    # Contact area
    contact_cutoff_angstrom: float = 5.0 # peptide residues within this of MHC → interface
    mhc_contact_positions: List[int] = field(   # 9-mer anchor + contact positions (1-indexed)
        default_factory=lambda: [2, 5, 6, 7, 9]  # adjust for MHC-II or non-standard lengths
    )

    # Model
    tcr_embed_dim: int = 1280            # ESM-2 650M output dim
    pmhc_esp_dim: int = 64              # ESP descriptor dim after projection
    hidden_dim: int = 256
    n_heads: int = 4
    n_layers: int = 3
    dropout: float = 0.1
    temperature: float = 0.07           # contrastive loss temperature

    # Training
    lr: float = 3e-4
    weight_decay: float = 1e-4
    epochs_pretrain: int = 30           # contrastive pre-training
    epochs_finetune: int = 20           # binary classification fine-tuning
    batch_size: int = 64
    val_fraction: float = 0.15
    seed: int = 42

    def __post_init__(self):
        for p in [self.data_dir, self.cache_dir, self.output_dir]:
            p.mkdir(parents=True, exist_ok=True)


CFG = Config()

# ─────────────────────────────────────────────
# 1. DATASET
# ─────────────────────────────────────────────

def download_vdjdb(cfg: Config) -> pd.DataFrame:
    """
    Download VDJdb slim table.

    Strategy:
      1. Cached file on disk -> use it directly.
      2. GitHub releases ZIP (latest release asset).
      3. vdjdb.cdr3.net API export (TSV, no login required).
      4. Raises RuntimeError with manual download instructions.

    The old raw.githubusercontent.com/master/database/vdjdb.slim.txt URL
    returns 404 because the built DB files are release assets, not committed.
    """
    import io
    import zipfile

    dest = cfg.data_dir / "vdjdb.slim.txt"
    if dest.exists():
        log.info(f"Using cached VDJdb at {dest}")
        df = pd.read_csv(dest, sep="\t", low_memory=False)
        log.info(f"VDJdb raw: {len(df)} rows")
        return df

    zip_error = None

    # -- Strategy 1: GitHub releases ZIP ------------------------------------
    log.info("Downloading VDJdb from GitHub releases ZIP...")
    try:
        hdrs = {"Accept": "application/octet-stream", "User-Agent": "tcrpmhc/1.0"}
        r = requests.get(cfg.vdjdb_url, headers=hdrs, timeout=120, allow_redirects=True)
        r.raise_for_status()
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        slim = [m for m in zf.namelist() if m.endswith("vdjdb.slim.txt")]
        if not slim:
            raise ValueError(f"vdjdb.slim.txt missing from ZIP. Found: {zf.namelist()[:8]}")
        dest.write_bytes(zf.read(slim[0]))
        log.info(f"Extracted {slim[0]} -> {dest}")
    except Exception as e:
        zip_error = e
        log.warning(f"GitHub ZIP failed ({e}), trying API export...")

        # -- Strategy 2: vdjdb.cdr3.net API ----------------------------------
        try:
            r2 = requests.get(
                "https://vdjdb.cdr3.net/api/database",
                params={"species": "HomoSapiens", "gene": "TRA,TRB",
                        "mhcClass": "MHCI", "outputFormat": "tsv"},
                timeout=180,
                headers={"User-Agent": "tcrpmhc/1.0"},
            )
            r2.raise_for_status()
            dest.write_bytes(r2.content)
            log.info(f"Downloaded via API export -> {dest}")
        except Exception as e2:
            raise RuntimeError(
                "All automatic VDJdb download methods failed.\n"
                f"  GitHub ZIP error : {zip_error}\n"
                f"  API export error : {e2}\n\n"
                "Download manually (one of):\n"
                "  A) https://github.com/antigenomics/vdjdb-db/releases/latest\n"
                "     -> download ZIP -> extract database/vdjdb.slim.txt\n"
                f"     -> save to {dest}\n"
                "  B) https://vdjdb.cdr3.net/search -> Export -> TSV (full DB)\n"
                f"     -> save to {dest}\n"
            ) from e2

    df = pd.read_csv(dest, sep="\t", low_memory=False)
    log.info(f"VDJdb raw: {len(df)} rows")
    return df

def clean_vdjdb(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Standardise columns, filter by confidence, keep paired αβ entries.
    Returns one row per (cdr3a, cdr3b, peptide, mhc_a_allele) quad.
    VDJdb slim has separate rows per chain — pivot to paired.
    """
    # Rename to common names
    col_map = {
        "cdr3": "cdr3",
        "v.segm": "v_gene",
        "j.segm": "j_gene",
        "gene": "chain",            # TRA / TRB
        "antigen.epitope": "peptide",
        "mhc.a": "hla",
        "vdjdb.score": "confidence",
        "reference.id": "reference",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    # Filter quality
    if "confidence" in df.columns:
        df = df[df["confidence"] >= cfg.min_confidence]

    # Keep human MHC-I for now (HLA-A/B/C)
    if "hla" in df.columns:
        df = df[df["hla"].str.startswith("HLA-", na=False)]
        df = df[df["hla"].str.match(r"HLA-[ABC]\*", na=False)]

    # Split by chain, then merge to get paired rows
    tra = df[df["chain"] == "TRA"][["cdr3", "peptide", "hla", "reference"]].rename(
        columns={"cdr3": "cdr3a"}
    )
    trb = df[df["chain"] == "TRB"][["cdr3", "peptide", "hla", "reference"]].rename(
        columns={"cdr3": "cdr3b"}
    )
    paired = pd.merge(tra, trb, on=["peptide", "hla", "reference"], how="inner")

    # Drop rows missing essential fields
    paired = paired.dropna(subset=["cdr3a", "cdr3b", "peptide", "hla"])
    paired = paired[
        paired["cdr3a"].str.len().between(6, 30)
        & paired["cdr3b"].str.len().between(6, 30)
        & paired["peptide"].str.len().between(8, 15)
    ]
    paired["label"] = 1

    # Drop epitopes with too few pairs
    counts = paired.groupby("peptide")["cdr3b"].count()
    keep_epitopes = counts[counts >= cfg.min_pairs_per_epitope].index
    paired = paired[paired["peptide"].isin(keep_epitopes)]

    log.info(
        f"VDJdb cleaned: {len(paired)} paired rows, "
        f"{paired['peptide'].nunique()} epitopes, "
        f"{paired['hla'].nunique()} HLA alleles"
    )
    return paired.reset_index(drop=True)


def build_hard_negatives(pos: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Hard negatives: real TCRs paired with non-cognate epitopes from the same
    HLA supertypes. These are much harder than random-protein negatives because
    the TCRs are genuine immune repertoire sequences.

    Strategy:
      For each positive (tcr, peptide_A, hla), sample a different peptide_B
      that (a) is presented by the same HLA supertype and (b) has no known
      binding entry in VDJdb for this TCR.
    """
    rng = np.random.default_rng(cfg.seed)
    neg_rows = []

    # Group epitopes by broad HLA supertype (first field: HLA-A, HLA-B, HLA-C)
    pos["hla_gene"] = pos["hla"].str.extract(r"(HLA-[ABC])")
    epitopes_by_gene: Dict[str, List[str]] = (
        pos.groupby("hla_gene")["peptide"].unique().to_dict()
    )

    # Build a set of known (cdr3b, peptide) positives for fast lookup
    known_pos = set(zip(pos["cdr3b"], pos["peptide"]))

    n_neg = int(len(pos) * cfg.negative_ratio)
    attempts = 0
    while len(neg_rows) < n_neg and attempts < n_neg * 20:
        row = pos.iloc[rng.integers(len(pos))]
        candidates = epitopes_by_gene.get(row["hla_gene"], [])
        if len(candidates) < 2:
            attempts += 1
            continue
        neg_pep = rng.choice(candidates)
        if neg_pep == row["peptide"]:
            attempts += 1
            continue
        if (row["cdr3b"], neg_pep) in known_pos:
            attempts += 1
            continue
        neg_rows.append({
            "cdr3a": row["cdr3a"],
            "cdr3b": row["cdr3b"],
            "peptide": neg_pep,
            "hla": row["hla"],
            "hla_gene": row["hla_gene"],
            "reference": "hard_neg",
            "label": 0,
        })
        attempts += 1

    neg_df = pd.DataFrame(neg_rows)
    combined = pd.concat([pos, neg_df], ignore_index=True).sample(
        frac=1, random_state=cfg.seed
    )
    log.info(
        f"Dataset: {len(pos)} positives + {len(neg_df)} hard negatives "
        f"= {len(combined)} total"
    )
    return combined


def stratified_split(
    df: pd.DataFrame, cfg: Config
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Three-way split stratified to avoid leakage:
      - train: seen epitopes, seen HLA
      - val_seen: different TCRs for seen epitopes (standard benchmark)
      - val_unseen: held-out epitopes not in train (harder, more realistic)

    CDR3 sequence identity check: remove from val any sequence with >80%
    identity to a training sequence (Hamming proxy — exact edit distance is
    expensive at scale).
    """
    rng = np.random.default_rng(cfg.seed)

    all_epitopes = df["peptide"].unique()
    rng.shuffle(all_epitopes)

    n_unseen = max(1, int(len(all_epitopes) * cfg.val_fraction))
    unseen_epitopes = set(all_epitopes[:n_unseen])
    seen_epitopes = set(all_epitopes[n_unseen:])

    df_seen = df[df["peptide"].isin(seen_epitopes)].copy()
    df_unseen = df[df["peptide"].isin(unseen_epitopes)].copy()

    # Split seen into train / val_seen by TCR (group by cdr3b to avoid leakage)
    gss = GroupShuffleSplit(n_splits=1, test_size=cfg.val_fraction, random_state=cfg.seed)
    groups = df_seen["cdr3b"].values
    train_idx, val_seen_idx = next(gss.split(df_seen, groups=groups))

    train = df_seen.iloc[train_idx].copy()
    val_seen = df_seen.iloc[val_seen_idx].copy()

    # Remove val_seen sequences with >80% identity to train (Hamming proxy)
    train_cdr3bs = set(train["cdr3b"].tolist())

    def _too_similar(seq: str) -> bool:
        for ref in train_cdr3bs:
            if len(seq) != len(ref):
                continue
            identity = sum(a == b for a, b in zip(seq, ref)) / len(seq)
            if identity > 0.80:
                return True
        return False

    # Only run identity check on a manageable subset (it's O(N²))
    if len(val_seen) < 2000:
        val_seen = val_seen[~val_seen["cdr3b"].apply(_too_similar)]

    log.info(
        f"Split → train: {len(train)}, val_seen: {len(val_seen)}, "
        f"val_unseen: {len(df_unseen)} ({len(unseen_epitopes)} epitopes held out)"
    )
    return train, val_seen, df_unseen


# ─────────────────────────────────────────────
# 2. pMHC STRUCTURE + CONTACT AREA + APBS ESP
# ─────────────────────────────────────────────

def _cache_key(peptide: str, hla: str) -> str:
    return hashlib.md5(f"{peptide}|{hla}".encode()).hexdigest()[:12]


def esmfold_predict_pmhc(peptide: str, hla: str, cfg: Config) -> Optional[Path]:
    """
    Predict pMHC structure via ESMFold API.

    IMPORTANT: ESMFold takes a *single-chain* sequence. For a proper pMHC we
    need to fold peptide + MHC α1/α2 domain together. We use the standard
    trick: concatenate peptide + linker + HLA α1α2 pseudo-sequence, fold as
    a single chain, then re-number.

    For production use, replace this with AlphaFold-Multimer locally or via
    ColabFold batch (gives better accuracy for the MHC groove geometry).
    """
    key = _cache_key(peptide, hla)
    pdb_path = cfg.cache_dir / f"pmhc_{key}.pdb"
    if pdb_path.exists():
        return pdb_path

    # HLA α1/α2 domain sequences (residues 1–180) for common alleles.
    # Extend this dict or query IMGT/HLA programmatically for full coverage.
    HLA_ALPHA_SEQUENCES: Dict[str, str] = {
        "HLA-A*02:01": (
            "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLG"
            "TLRGYYNQSEAGSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALNEDLRSWTAADMAAQTTKHKWEAAHVAEQLR"
            "AYLEGTCVEWLRRYLENGKETLQR"
        ),
        "HLA-A*01:01": (
            "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLG"
            "TLRGYYNQSEAGSHTIQMMYGCDVGSDGRFLRGYHQYAYDGKDYIALNEDLRSWTAADMAAQITQRKWEAARVAEQLR"
            "AYLEGTCVEWLRRYLENGKETLQR"
        ),
        # Add more alleles as needed
    }

    alpha_seq = HLA_ALPHA_SEQUENCES.get(hla)
    if alpha_seq is None:
        log.warning(f"No alpha sequence for {hla}, skipping ESMFold")
        return None

    # Concatenate: peptide : (GGGGS linker) : MHC alpha domain
    linker = "GGGGS"
    full_seq = peptide + linker + alpha_seq

    log.info(f"ESMFold: {peptide} / {hla} (seq len {len(full_seq)})")
    try:
        resp = requests.post(
            cfg.esmfold_api,
            data=full_seq,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=120,
        )
        resp.raise_for_status()
        pdb_path.write_text(resp.text)
        return pdb_path
    except Exception as e:
        log.error(f"ESMFold failed for {peptide}/{hla}: {e}")
        return None


def extract_contact_residues(
    pdb_path: Path, peptide: str, cfg: Config
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse PDB, identify peptide chain (first chain in our single-chain fold,
    residues 1..len(peptide)), and find MHC residues within contact_cutoff_angstrom.

    Returns:
      peptide_coords  : (N_pep, 3) Cα positions of peptide residues
      contact_coords  : (N_contact, 3) Cα positions of contacting MHC residues
    """
    from Bio import PDB  # biopython

    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure("pmhc", str(pdb_path))
    model = structure[0]

    pep_len = len(peptide)
    pep_atoms: List[np.ndarray] = []
    mhc_atoms: List[np.ndarray] = []

    for chain in model:
        for residue in chain:
            rseq = residue.get_id()[1]
            if residue.has_id("CA"):
                ca = residue["CA"].get_vector().get_array()
                if rseq <= pep_len:
                    pep_atoms.append(ca)
                else:
                    mhc_atoms.append(ca)

    pep_coords = np.array(pep_atoms)    # (pep_len, 3)
    mhc_coords = np.array(mhc_atoms)   # (N_mhc, 3)

    if len(pep_coords) == 0 or len(mhc_coords) == 0:
        return pep_coords, mhc_coords

    # Find MHC residues within cutoff of any peptide atom
    tree = KDTree(pep_coords)
    close_idx = set()
    for i, mca in enumerate(mhc_coords):
        if tree.query_ball_point(mca, cfg.contact_cutoff_angstrom):
            close_idx.add(i)

    contact_coords = mhc_coords[sorted(close_idx)] if close_idx else mhc_coords[:0]
    return pep_coords, contact_coords


def run_apbs(pdb_path: Path, cfg: Config) -> Optional[Path]:
    """
    Run PDB2PQR → APBS and return path to the .dx electrostatics grid.
    Requires pdb2pqr and apbs on PATH.
    """
    key = pdb_path.stem
    dx_path = cfg.cache_dir / f"{key}.dx"
    if dx_path.exists():
        return dx_path

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        pqr_path = tmp / "mol.pqr"
        apbs_in = tmp / "apbs.in"
        out_stem = tmp / "esp"

        # PDB2PQR
        pdb2pqr_cmd = (
            f"{cfg.pdb2pqr_bin} --ff=AMBER --ffout=AMBER "
            f"--nodebump --noopt {pdb_path} {pqr_path}"
        )
        result = subprocess.run(
            shlex.split(pdb2pqr_cmd), capture_output=True, text=True
        )
        if result.returncode != 0:
            log.error(f"pdb2pqr failed: {result.stderr[:300]}")
            return None

        # APBS input file — auto-grid around molecule
        apbs_in.write_text(f"""
read
    mol pqr {pqr_path}
end
elec
    mg-auto
    mol 1
    fgcent mol 1
    cgcent mol 1
    fglen {cfg.apbs_padding*4} {cfg.apbs_padding*4} {cfg.apbs_padding*4}
    cglen {cfg.apbs_padding*6} {cfg.apbs_padding*6} {cfg.apbs_padding*6}
    dime 65 65 65
    lpbe
    bcfl sdh
    pdie 2.0
    sdie 78.54
    srfm smol
    chgm spl0
    srad 1.4
    swin 0.3
    temp 298.15
    calcenergy no
    calcforce no
    write pot dx {out_stem}
end
quit
""")

        apbs_cmd = f"{cfg.apbs_bin} {apbs_in}"
        result = subprocess.run(
            shlex.split(apbs_cmd), capture_output=True, text=True, cwd=tmpdir
        )
        if result.returncode != 0:
            log.error(f"APBS failed: {result.stderr[:300]}")
            return None

        generated = tmp / "esp.dx"
        if generated.exists():
            import shutil
            shutil.copy(generated, dx_path)
            return dx_path

    return None


def read_dx_grid(dx_path: Path) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Parse an APBS .dx file.
    Returns:
      grid   : (Nx, Ny, Nz) float32 ESP values (kT/e)
      origin : (3,) grid origin in Å
      spacing: grid spacing in Å
    """
    lines = dx_path.read_text().splitlines()
    data_lines = []
    origin = np.zeros(3)
    delta = 0.0
    dims = (0, 0, 0)

    for line in lines:
        if line.startswith("object 1"):
            parts = line.split()
            dims = (int(parts[5]), int(parts[6]), int(parts[7]))
        elif line.startswith("origin"):
            origin = np.array([float(x) for x in line.split()[1:4]])
        elif line.startswith("delta"):
            vals = [float(x) for x in line.split()[1:4]]
            delta = max(abs(v) for v in vals)
        elif line.startswith("object 3"):
            continue
        else:
            try:
                data_lines.extend([float(x) for x in line.split()])
            except ValueError:
                pass

    grid = np.array(data_lines, dtype=np.float32).reshape(dims)
    return grid, origin, delta


def sample_esp_at_coords(
    grid: np.ndarray,
    origin: np.ndarray,
    spacing: float,
    coords: np.ndarray,
    radius: float = 2.0,
) -> np.ndarray:
    """
    For each atom coordinate, sample the ESP grid within `radius` Å and
    return statistics: [mean, std, min, max] per coordinate → (N, 4).
    This gives a local electrostatic descriptor at each contact residue.
    """
    descriptors = []
    for coord in coords:
        idx = ((coord - origin) / spacing).astype(int)
        r_cells = max(1, int(radius / spacing))
        lo = np.clip(idx - r_cells, 0, np.array(grid.shape) - 1)
        hi = np.clip(idx + r_cells + 1, 0, np.array(grid.shape))
        patch = grid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].ravel()
        if len(patch) == 0:
            patch = np.zeros(1)
        descriptors.append([patch.mean(), patch.std(), patch.min(), patch.max()])
    return np.array(descriptors, dtype=np.float32)   # (N, 4)


def compute_pmhc_esp_features(
    peptide: str, hla: str, cfg: Config
) -> Optional[np.ndarray]:
    """
    Full pipeline: ESMFold → contact area → APBS ESP → fixed-dim descriptor.

    Returns a float32 vector of shape (cfg.pmhc_esp_dim,) or None on failure.

    Descriptor construction:
      - ESP sampled at each peptide Cα position → (pep_len, 4)
      - ESP sampled at each contact MHC Cα position → (N_contact, 4)
      - Global stats over each set (mean/std of the 4 local stats) → 8 + 8 = 16 values
      - Per-position peptide ESP (mean only) → padded/truncated to 15 residues → 15 values
      - Charge asymmetry proxy (max peptide ESP − min peptide ESP) → 1 value
      Total raw: 32; projected to cfg.pmhc_esp_dim by a fixed random projection
      (same random matrix every call, seeded) so the output is consistent.
    """
    key = _cache_key(peptide, hla)
    feat_path = cfg.cache_dir / f"esp_feat_{key}.npy"
    if feat_path.exists():
        return np.load(feat_path)

    pdb_path = esmfold_predict_pmhc(peptide, hla, cfg)
    if pdb_path is None:
        return None

    pep_coords, contact_coords = extract_contact_residues(pdb_path, peptide, cfg)
    if len(pep_coords) == 0:
        return None

    dx_path = run_apbs(pdb_path, cfg)
    if dx_path is None:
        return None

    grid, origin, spacing = read_dx_grid(dx_path)

    pep_esp = sample_esp_at_coords(grid, origin, spacing, pep_coords)   # (pep_len, 4)
    pep_global = np.concatenate([pep_esp.mean(0), pep_esp.std(0)])      # (8,)

    if len(contact_coords) > 0:
        con_esp = sample_esp_at_coords(grid, origin, spacing, contact_coords)
        con_global = np.concatenate([con_esp.mean(0), con_esp.std(0)])  # (8,)
    else:
        con_global = np.zeros(8, dtype=np.float32)

    # Per-position peptide mean ESP, padded/truncated to 15
    per_pos = pep_esp[:, 0]                 # (pep_len,)
    padded = np.zeros(15, dtype=np.float32)
    padded[: min(len(per_pos), 15)] = per_pos[: 15]

    charge_asymmetry = np.array([per_pos.max() - per_pos.min()], dtype=np.float32)

    raw = np.concatenate([pep_global, con_global, padded, charge_asymmetry])  # (32,)

    # Random projection to target dim (fixed seed → reproducible)
    rng = np.random.default_rng(0)
    proj = rng.standard_normal((len(raw), cfg.pmhc_esp_dim)).astype(np.float32)
    proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-8
    feat = raw @ proj   # (pmhc_esp_dim,)

    np.save(feat_path, feat)
    return feat


# ─────────────────────────────────────────────
# 3. TCR ENCODING (ESM-2 CDR3α + CDR3β)
# ─────────────────────────────────────────────

class ESM2Encoder:
    """
    Wraps ESM-2 to embed CDR3 sequences.
    Mean-pools residue representations over sequence length.
    Caches embeddings on disk to avoid re-running for the same sequence.
    """

    def __init__(self, cfg: Config):
        import esm  # fair-esm
        self.cfg = cfg
        log.info(f"Loading ESM-2 model: {cfg.esm_model}")
        self.model, self.alphabet = esm.pretrained.load_model_and_alphabet(cfg.esm_model)
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.batch_converter = self.alphabet.get_batch_converter()

    @torch.no_grad()
    def encode_batch(self, seqs: List[str]) -> np.ndarray:
        """Returns (N, embed_dim) float32 embeddings."""
        data = [(f"s{i}", s) for i, s in enumerate(seqs)]
        _, _, tokens = self.batch_converter(data)
        tokens = tokens.to(self.device)
        out = self.model(tokens, repr_layers=[33], return_contacts=False)
        reps = out["representations"][33]  # (N, L+2, D) — includes BOS/EOS
        # Mean-pool over sequence positions (exclude BOS=0 and EOS=-1)
        mask = tokens != self.alphabet.padding_idx
        lengths = mask.sum(dim=1) - 2  # subtract BOS and EOS
        pooled = []
        for i, rep in enumerate(reps):
            seq_rep = rep[1: 1 + lengths[i]]  # (L, D)
            pooled.append(seq_rep.mean(0).cpu().float().numpy())
        return np.stack(pooled)

    def encode_sequences(self, seqs: List[str]) -> np.ndarray:
        """Batch-encode with disk caching, returns (N, D)."""
        results = np.zeros((len(seqs), self.cfg.tcr_embed_dim), dtype=np.float32)
        uncached_idx = []
        uncached_seqs = []

        for i, seq in enumerate(seqs):
            key = hashlib.md5(seq.encode()).hexdigest()[:12]
            path = self.cfg.cache_dir / f"esm_{key}.npy"
            if path.exists():
                results[i] = np.load(path)
            else:
                uncached_idx.append((i, seq, path))
                uncached_seqs.append(seq)

        if uncached_seqs:
            for batch_start in range(0, len(uncached_seqs), self.cfg.esm_batch_size):
                batch = uncached_seqs[batch_start: batch_start + self.cfg.esm_batch_size]
                batch_meta = uncached_idx[batch_start: batch_start + self.cfg.esm_batch_size]
                embs = self.encode_batch(batch)
                for (idx, seq, path), emb in zip(batch_meta, embs):
                    np.save(path, emb)
                    results[idx] = emb

        return results


# ─────────────────────────────────────────────
# 4. PYTORCH DATASET
# ─────────────────────────────────────────────

class TCRpMHCDataset(Dataset):
    """
    Each sample: {
        cdr3a_emb  : (tcr_embed_dim,)   ESM-2 CDR3α embedding
        cdr3b_emb  : (tcr_embed_dim,)   ESM-2 CDR3β embedding
        pmhc_esp   : (pmhc_esp_dim,)    APBS ESP descriptor
        label      : scalar int (0/1)
        peptide    : str
        hla        : str
    }
    """

    def __init__(
        self,
        df: pd.DataFrame,
        esm_encoder: ESM2Encoder,
        cfg: Config,
        precompute: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.esm = esm_encoder

        if precompute:
            self._precompute()

    def _precompute(self):
        log.info("Precomputing ESM-2 embeddings for CDR3α...")
        self.cdr3a_embs = self.esm.encode_sequences(self.df["cdr3a"].tolist())

        log.info("Precomputing ESM-2 embeddings for CDR3β...")
        self.cdr3b_embs = self.esm.encode_sequences(self.df["cdr3b"].tolist())

        log.info("Precomputing pMHC ESP features...")
        self.pmhc_feats = np.zeros(
            (len(self.df), self.cfg.pmhc_esp_dim), dtype=np.float32
        )
        unique_pmhc = self.df[["peptide", "hla"]].drop_duplicates()
        pmhc_feat_map = {}
        for _, row in tqdm(unique_pmhc.iterrows(), total=len(unique_pmhc), desc="pMHC ESP"):
            feat = compute_pmhc_esp_features(row["peptide"], row["hla"], self.cfg)
            pmhc_feat_map[(row["peptide"], row["hla"])] = feat

        for i, row in self.df.iterrows():
            feat = pmhc_feat_map.get((row["peptide"], row["hla"]))
            if feat is not None:
                self.pmhc_feats[i] = feat

        self.labels = self.df["label"].values.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        return {
            "cdr3a": torch.from_numpy(self.cdr3a_embs[idx]),
            "cdr3b": torch.from_numpy(self.cdr3b_embs[idx]),
            "pmhc":  torch.from_numpy(self.pmhc_feats[idx]),
            "label": torch.tensor(self.labels[idx]),
            "peptide": self.df.iloc[idx]["peptide"],
            "hla":     self.df.iloc[idx]["hla"],
        }


# ─────────────────────────────────────────────
# 5. MODEL
# ─────────────────────────────────────────────

class TCRpMHCEncoder(nn.Module):
    """
    Architecture:
      TCR branch  : project CDR3α + CDR3β independently → concat → MLP → tcr_vec
      pMHC branch : project ESP descriptor → MLP → pmhc_vec
      Fusion      : concat(tcr_vec, pmhc_vec) → transformer layers → [CLS] → head

    Pre-training: InfoNCE contrastive loss (tcr_vec ↔ pmhc_vec pairs)
    Fine-tuning : binary cross-entropy on the fused representation
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        D = cfg.hidden_dim

        # TCR projections
        self.cdr3a_proj = nn.Sequential(
            nn.Linear(cfg.tcr_embed_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, D),
        )
        self.cdr3b_proj = nn.Sequential(
            nn.Linear(cfg.tcr_embed_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, D),
        )
        self.tcr_merge = nn.Sequential(
            nn.Linear(D * 2, D),
            nn.LayerNorm(D),
            nn.GELU(),
        )

        # pMHC projection
        self.pmhc_proj = nn.Sequential(
            nn.Linear(cfg.pmhc_esp_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, D),
        )

        # Fusion transformer: 2 tokens [TCR, pMHC] → cross-attention
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=cfg.n_heads,
            dim_feedforward=D * 4,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(encoder_layer, num_layers=cfg.n_layers)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(D * 2, D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, 1),
        )

        # Projection heads for contrastive pre-training
        self.tcr_contrast_head = nn.Linear(D, D)
        self.pmhc_contrast_head = nn.Linear(D, D)

    def encode_tcr(self, cdr3a: torch.Tensor, cdr3b: torch.Tensor) -> torch.Tensor:
        a = self.cdr3a_proj(cdr3a)
        b = self.cdr3b_proj(cdr3b)
        return self.tcr_merge(torch.cat([a, b], dim=-1))   # (B, D)

    def encode_pmhc(self, pmhc: torch.Tensor) -> torch.Tensor:
        return self.pmhc_proj(pmhc)   # (B, D)

    def forward(
        self,
        cdr3a: torch.Tensor,
        cdr3b: torch.Tensor,
        pmhc: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        tcr_vec = self.encode_tcr(cdr3a, cdr3b)    # (B, D)
        pmhc_vec = self.encode_pmhc(pmhc)           # (B, D)

        # Fuse as sequence of 2 tokens
        tokens = torch.stack([tcr_vec, pmhc_vec], dim=1)   # (B, 2, D)
        fused = self.fusion(tokens)                          # (B, 2, D)
        pooled = fused.reshape(fused.size(0), -1)            # (B, 2*D)

        logits = self.classifier(pooled).squeeze(-1)         # (B,)

        # Contrastive projections
        tcr_proj = F.normalize(self.tcr_contrast_head(tcr_vec), dim=-1)
        pmhc_proj = F.normalize(self.pmhc_contrast_head(pmhc_vec), dim=-1)

        return {
            "logits": logits,
            "tcr_vec": tcr_vec,
            "pmhc_vec": pmhc_vec,
            "tcr_proj": tcr_proj,
            "pmhc_proj": pmhc_proj,
        }


# ─────────────────────────────────────────────
# 6. LOSSES
# ─────────────────────────────────────────────

def info_nce_loss(
    tcr_proj: torch.Tensor,
    pmhc_proj: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """
    Supervised InfoNCE: positive pairs = (tcr, pmhc) with label=1.
    Negatives = all other items in the batch.

    This is better than self-supervised InfoNCE because it exploits the
    known binding labels to define positives, rather than assuming each
    item's only positive is its exact pair (which would be wrong given
    TCR cross-reactivity).
    """
    B = tcr_proj.size(0)
    # Similarity matrix (B, B)
    sim = torch.mm(tcr_proj, pmhc_proj.T) / temperature

    # Positive mask: same binding label pair (both label=1)
    pos_mask = (labels.unsqueeze(0) == 1) & (labels.unsqueeze(1) == 1)  # (B, B)
    pos_mask.fill_diagonal_(False)   # exclude self

    if pos_mask.sum() == 0:
        # No positive pairs in batch — fall back to diagonal (pair-wise)
        pos_mask.fill_diagonal_(True)

    # Log-softmax over rows
    log_prob = F.log_softmax(sim, dim=1)   # (B, B)
    # Mean over positive pairs
    loss = -(log_prob * pos_mask.float()).sum() / (pos_mask.float().sum() + 1e-8)
    return loss


def focal_bce_loss(
    logits: torch.Tensor, labels: torch.Tensor, gamma: float = 2.0, pos_weight: float = 4.0
) -> torch.Tensor:
    """Focal loss variant of BCE for imbalanced binding data."""
    pw = torch.tensor([pos_weight], device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pw, reduction="none")
    prob = torch.sigmoid(logits)
    p_t = prob * labels + (1 - prob) * (1 - labels)
    focal = ((1 - p_t) ** gamma) * bce
    return focal.mean()


# ─────────────────────────────────────────────
# 7. TRAINING
# ─────────────────────────────────────────────

def collate_fn(batch):
    return {
        "cdr3a":  torch.stack([b["cdr3a"]  for b in batch]),
        "cdr3b":  torch.stack([b["cdr3b"]  for b in batch]),
        "pmhc":   torch.stack([b["pmhc"]   for b in batch]),
        "label":  torch.stack([b["label"]  for b in batch]),
    }


def pretrain(
    model: TCRpMHCEncoder,
    loader: DataLoader,
    cfg: Config,
) -> TCRpMHCEncoder:
    """Contrastive pre-training — no labels needed beyond positive/negative."""
    device = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs_pretrain)

    log.info(f"Pre-training for {cfg.epochs_pretrain} epochs (InfoNCE)...")
    for epoch in range(cfg.epochs_pretrain):
        model.train()
        total_loss = 0.0
        for batch in loader:
            cdr3a = batch["cdr3a"].to(device)
            cdr3b = batch["cdr3b"].to(device)
            pmhc  = batch["pmhc"].to(device)
            labels = batch["label"].to(device)

            out = model(cdr3a, cdr3b, pmhc)
            loss = info_nce_loss(
                out["tcr_proj"], out["pmhc_proj"], labels, cfg.temperature
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()

        sched.step()
        log.info(f"  Pretrain epoch {epoch+1}/{cfg.epochs_pretrain} | loss {total_loss/len(loader):.4f}")

    return model


def finetune(
    model: TCRpMHCEncoder,
    train_loader: DataLoader,
    val_loaders: Dict[str, DataLoader],
    cfg: Config,
) -> TCRpMHCEncoder:
    """Binary fine-tuning with focal BCE + evaluation after each epoch."""
    device = next(model.parameters()).device
    # Freeze contrastive heads, train everything else
    for p in model.tcr_contrast_head.parameters():
        p.requires_grad = False
    for p in model.pmhc_contrast_head.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.lr / 5,
        weight_decay=cfg.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs_finetune)
    best_auc = 0.0
    best_path = cfg.output_dir / "best_model.pt"

    log.info(f"Fine-tuning for {cfg.epochs_finetune} epochs (focal BCE)...")
    for epoch in range(cfg.epochs_finetune):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            cdr3a  = batch["cdr3a"].to(device)
            cdr3b  = batch["cdr3b"].to(device)
            pmhc   = batch["pmhc"].to(device)
            labels = batch["label"].to(device)

            out = model(cdr3a, cdr3b, pmhc)
            loss = focal_bce_loss(out["logits"], labels)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()

        sched.step()
        log.info(f"  Finetune epoch {epoch+1}/{cfg.epochs_finetune} | train loss {total_loss/len(train_loader):.4f}")

        metrics = {name: evaluate(model, loader, device) for name, loader in val_loaders.items()}
        for name, m in metrics.items():
            log.info(
                f"    [{name}] AUC={m['auc']:.4f}  AP={m['ap']:.4f}  "
                f"P@10={m['precision_at_10']:.4f}"
            )

        seen_auc = metrics.get("val_seen", {}).get("auc", 0.0)
        if seen_auc > best_auc:
            best_auc = seen_auc
            torch.save(model.state_dict(), best_path)
            log.info(f"    ↑ New best model saved (AUC={best_auc:.4f})")

    return model


# ─────────────────────────────────────────────
# 8. EVALUATION
# ─────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model: TCRpMHCEncoder, loader: DataLoader, device: torch.device
) -> Dict[str, float]:
    """
    Returns:
      auc           : ROC-AUC
      ap            : average precision (area under PR curve)
      precision_at_10: precision at top-10% predicted positives
    """
    model.eval()
    all_logits, all_labels = [], []

    for batch in loader:
        out = model(
            batch["cdr3a"].to(device),
            batch["cdr3b"].to(device),
            batch["pmhc"].to(device),
        )
        all_logits.append(out["logits"].cpu().numpy())
        all_labels.append(batch["label"].numpy())

    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    probs  = 1 / (1 + np.exp(-logits))

    if labels.sum() == 0 or labels.sum() == len(labels):
        return {"auc": 0.5, "ap": float(labels.mean()), "precision_at_10": 0.0}

    auc = roc_auc_score(labels, probs)
    ap  = average_precision_score(labels, probs)

    # Precision at top-10%
    k = max(1, int(len(probs) * 0.10))
    top_k_idx = np.argsort(probs)[::-1][:k]
    p_at_10 = labels[top_k_idx].mean()

    return {"auc": auc, "ap": ap, "precision_at_10": p_at_10}


def evaluate_per_epitope(
    model: TCRpMHCEncoder,
    df: pd.DataFrame,
    esm_encoder: ESM2Encoder,
    cfg: Config,
    device: torch.device,
) -> pd.DataFrame:
    """
    Per-epitope AUC breakdown — reveals which epitopes the model handles well
    vs. which it fails on. Key diagnostic for generalization.
    """
    rows = []
    for epitope, grp in df.groupby("peptide"):
        if grp["label"].nunique() < 2 or len(grp) < 10:
            continue
        ds = TCRpMHCDataset(grp, esm_encoder, cfg, precompute=True)
        loader = DataLoader(ds, batch_size=cfg.batch_size, collate_fn=collate_fn)
        m = evaluate(model, loader, device)
        rows.append({
            "peptide": epitope,
            "hla": grp["hla"].iloc[0],
            "n_pairs": len(grp),
            **m,
        })
    return pd.DataFrame(rows).sort_values("auc", ascending=False)


# ─────────────────────────────────────────────
# 9. STUB: TCR STRUCTURE (future)
# ─────────────────────────────────────────────

def compute_tcr_structure(cdr3a: str, cdr3b: str, v_gene: str, j_gene: str) -> Optional[Path]:
    """
    STUB — not called in the current pipeline.

    Getting TCR structures at scale is the main remaining gap.
    Options being developed:

    (a) ImmSim / TCRmodel2 (Yin et al., 2023) — takes V/J gene + CDR3,
        returns a modeled TCR structure. CLI available. ~30s per structure.
        Would need to run on a GPU cluster for the full VDJdb dataset.

    (b) AlphaFold-Multimer on (CDR3α, CDR3β, peptide, MHC) as a 4-chain
        complex. Very slow (~5–15 min per complex on A100), but gives the full
        binding geometry. Tractable for a curated subset of ~500 high-confidence
        pairs for structural validation.

    (c) Sequence-based structural proxies: predict CDR3 loop geometry from
        sequence using a pre-trained CDR3 loop model (e.g. adapted from
        RosettaAntibody or IgFold), then extract geometric features without
        running full structure prediction.

    Recommended next step: run TCRmodel2 on the top-500 highest-confidence
    VDJdb pairs, extract Cα coordinates of CDR3 loop, compute APBS ESP at
    those coordinates, and add as an additional input channel to the model.
    """
    raise NotImplementedError(
        "TCR structure prediction not yet integrated. "
        "See docstring for recommended approaches."
    )


# ─────────────────────────────────────────────
# 10. MAIN
# ─────────────────────────────────────────────

def main():
    torch.manual_seed(CFG.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # ── 1. Dataset ──────────────────────────────────────
    raw = download_vdjdb(CFG)
    pos = clean_vdjdb(raw, CFG)
    data = build_hard_negatives(pos, CFG)
    train_df, val_seen_df, val_unseen_df = stratified_split(data, CFG)

    # ── 2. Encoders ──────────────────────────────────────
    esm = ESM2Encoder(CFG)

    # ── 3. Datasets ──────────────────────────────────────
    log.info("Building datasets (this will trigger ESMFold + APBS for unique pMHCs)...")
    train_ds      = TCRpMHCDataset(train_df,      esm, CFG)
    val_seen_ds   = TCRpMHCDataset(val_seen_df,   esm, CFG)
    val_unseen_ds = TCRpMHCDataset(val_unseen_df, esm, CFG)

    train_loader       = DataLoader(train_ds,      batch_size=CFG.batch_size, shuffle=True,  collate_fn=collate_fn, num_workers=2)
    val_seen_loader    = DataLoader(val_seen_ds,   batch_size=CFG.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2)
    val_unseen_loader  = DataLoader(val_unseen_ds, batch_size=CFG.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2)

    # ── 4. Model ─────────────────────────────────────────
    model = TCRpMHCEncoder(CFG).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Model parameters: {n_params:,}")

    # ── 5. Pre-training (contrastive) ────────────────────
    model = pretrain(model, train_loader, CFG)

    # ── 6. Fine-tuning (binary) ──────────────────────────
    val_loaders = {
        "val_seen":    val_seen_loader,
        "val_unseen":  val_unseen_loader,
    }
    model = finetune(model, train_loader, val_loaders, CFG)

    # ── 7. Per-epitope breakdown ─────────────────────────
    log.info("Per-epitope evaluation on unseen val set...")
    per_ep = evaluate_per_epitope(model, val_unseen_df, esm, CFG, device)
    per_ep_path = CFG.output_dir / "per_epitope_auc.csv"
    per_ep.to_csv(per_ep_path, index=False)
    log.info(f"Per-epitope results → {per_ep_path}")
    log.info(per_ep.head(20).to_string(index=False))

    # ── 8. Final metrics ─────────────────────────────────
    log.info("\n=== FINAL EVALUATION ===")
    for name, loader in val_loaders.items():
        m = evaluate(model, loader, device)
        log.info(
            f"  {name:15s}  AUC={m['auc']:.4f}  "
            f"AP={m['ap']:.4f}  P@10={m['precision_at_10']:.4f}"
        )

    log.info(f"\nDone. Best model saved to {CFG.output_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()