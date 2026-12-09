"""Map clinical-trial drugs to target protein sequences (ChEMBL + UniProt).

Supports:
1. Optional user-provided local mapping TSV/CSV (e.g., DrugBank or custom biologics)
2. ChEMBL REST API lookup by standard InChIKey (derived from SMILES via RDKit)
   or normalized drug name -> mechanism of action -> target UniProt accessions
3. UniProt REST API lookup -> canonical amino-acid sequence, gene symbol, protein name
4. Persistent incremental JSON caching so interrupted runs resume cleanly
"""

from __future__ import annotations

import ast
import csv
import json
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import quote

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore

try:
    from rdkit import Chem
    from rdkit.Chem.inchi import MolToInchiKey
except ImportError:  # pragma: no cover
    Chem = None  # type: ignore
    MolToInchiKey = None  # type: ignore


CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
UNIPROT_BASE = "https://rest.uniprot.org/uniprotkb"

# Common non-drug arm descriptors or noise tokens in ClinicalTrials.gov strings
_NOISE_PATTERNS = [
    r"\([^)]*\)",  # parenthetical lab codes / doses like (bay73-4506)
    r"\[[^\]]*\]",
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|ml|iu|units?|mg/m2|mg/kg)\b",
    r"\b(?:sequential|continuous|oral|iv|intravenous|subcutaneous|placebo|"
    r"standard of care|soc|arm\s*[a-z0-9]+|cohort\s*[a-z0-9]+|dose\s*\d+|"
    r"low dose|high dose|combination|monotherapy|regimen|schedule)\b",
]
_NOISE_RE = re.compile("|".join(_NOISE_PATTERNS), flags=re.IGNORECASE)
_SPLIT_RE = re.compile(r"\s*(?:/|\+|;|\bplus\b|\band\b|\bwith\b)\s*", flags=re.IGNORECASE)


@dataclass
class ProteinTarget:
    """Metadata and sequence for a single UniProt protein target."""

    uniprot_id: str
    gene_symbol: str = ""
    protein_name: str = ""
    sequence: str = ""
    mechanism_of_action: str = ""
    source: str = "chembl"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_list_field(raw: str) -> List[str]:
    """Parse a CSV stringified Python list (e.g., drugs or SMILES) safely."""
    if not raw:
        return []
    text = raw.strip()
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple)):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except (ValueError, SyntaxError):
        pass
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1]
        items = [part.strip().strip("'\"") for part in inner.split(",")]
        return [item for item in items if item]
    return [text]


def normalize_drug_names(raw_drugs: str) -> List[str]:
    """Extract clean, deduplicated individual drug names from a trial's drugs cell."""
    raw_items = parse_list_field(raw_drugs)
    seen = set()
    cleaned: List[str] = []

    for entry in raw_items:
        for fragment in _SPLIT_RE.split(entry):
            # Drop trailing arm descriptions after ' - '
            fragment = fragment.split(" - ")[0]
            fragment = _NOISE_RE.sub(" ", fragment)
            fragment = re.sub(r"[^a-zA-Z0-9\-\s]", " ", fragment)
            fragment = re.sub(r"\s+", " ", fragment).strip(" -").lower()
            if len(fragment) < 3 or fragment in {"drug", "control", "saline", "vehicle"}:
                continue
            if fragment not in seen:
                seen.add(fragment)
                cleaned.append(fragment)

    return cleaned


def smiles_to_inchikey(smiles: str) -> Optional[str]:
    """Convert a SMILES string to a standard InChIKey when RDKit is installed."""
    if not smiles or Chem is None or MolToInchiKey is None:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return MolToInchiKey(mol)
    except Exception:
        return None


def load_custom_protein_map(path: Path) -> Dict[str, List[ProteinTarget]]:
    """Load an optional local TSV/CSV mapping drug names or SMILES to proteins.

    Expected columns (case-insensitive):
      - drug_name (or smiles / nctid)
      - uniprot_id
      - sequence
      - optional: gene_symbol, protein_name, mechanism_of_action
    """
    mapping: Dict[str, List[ProteinTarget]] = {}
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    with path.open("r", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        for row in reader:
            norm_row = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            key = (
                norm_row.get("drug_name")
                or norm_row.get("smiles")
                or norm_row.get("nctid")
                or ""
            ).lower()
            uniprot_id = norm_row.get("uniprot_id", "")
            sequence = norm_row.get("sequence", "")
            if not key or not sequence:
                continue
            target = ProteinTarget(
                uniprot_id=uniprot_id or f"CUSTOM_{len(mapping)}",
                gene_symbol=norm_row.get("gene_symbol", ""),
                protein_name=norm_row.get("protein_name", ""),
                sequence=sequence,
                mechanism_of_action=norm_row.get("mechanism_of_action", ""),
                source="custom",
            )
            mapping.setdefault(key, []).append(target)
    return mapping


class ProteinTargetMapper:
    """Cached ChEMBL + UniProt resolver for clinical trial drug-target proteins."""

    def __init__(
        self,
        cache_dir: Path,
        request_delay: float = 0.12,
        timeout: float = 20.0,
        max_targets_per_drug: int = 8,
        custom_map: Optional[Dict[str, List[ProteinTarget]]] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.request_delay = request_delay
        self.timeout = timeout
        self.max_targets_per_drug = max_targets_per_drug
        self.custom_map = custom_map or {}

        self.drug_cache_path = self.cache_dir / "drug_to_uniprot_cache.json"
        self.uniprot_cache_path = self.cache_dir / "uniprot_sequence_cache.json"

        self.drug_cache: Dict[str, List[Dict[str, str]]] = self._load_json(self.drug_cache_path)
        self.uniprot_cache: Dict[str, Dict[str, str]] = self._load_json(self.uniprot_cache_path)
        self._dirty_count = 0
        self._session = requests.Session() if requests is not None else None
        if self._session is not None:
            self._session.headers.update({"Accept": "application/json", "User-Agent": "Murshid804/0.1"})

    @staticmethod
    def _load_json(path: Path) -> Dict[str, Any]:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def save_caches(self) -> None:
        self.drug_cache_path.write_text(
            json.dumps(self.drug_cache, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self.uniprot_cache_path.write_text(
            json.dumps(self.uniprot_cache, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self._dirty_count = 0

    def _maybe_flush(self, interval: int = 25) -> None:
        self._dirty_count += 1
        if self._dirty_count >= interval:
            self.save_caches()

    def _get_json(self, url: str) -> Optional[Dict[str, Any]]:
        if self._session is None:
            raise RuntimeError("requests is required for online ChEMBL/UniProt lookups.")
        for attempt in range(3):
            try:
                resp = self._session.get(url, timeout=self.timeout)
                if resp.status_code == 200:
                    time.sleep(self.request_delay)
                    return resp.json()
                if resp.status_code == 404:
                    return None
                if resp.status_code in {429, 500, 502, 503, 504}:
                    time.sleep(1.0 * (2**attempt))
                    continue
                return None
            except Exception:
                time.sleep(0.5 * (2**attempt))
        return None

    def _resolve_chembl_id(self, drug_name: str, inchikey: Optional[str]) -> Optional[str]:
        if inchikey:
            data = self._get_json(
                f"{CHEMBL_BASE}/molecule.json?molecule_structures__standard_inchi_key={quote(inchikey)}&limit=1"
            )
            molecules = (data or {}).get("molecules") or []
            if molecules:
                return molecules[0].get("molecule_chembl_id")

        if drug_name:
            # Exact preferred name first
            data = self._get_json(
                f"{CHEMBL_BASE}/molecule.json?pref_name__iexact={quote(drug_name)}&limit=1"
            )
            molecules = (data or {}).get("molecules") or []
            if molecules:
                return molecules[0].get("molecule_chembl_id")

            # Fallback to synonym search
            data = self._get_json(
                f"{CHEMBL_BASE}/molecule/search.json?q={quote(drug_name)}&limit=3"
            )
            molecules = (data or {}).get("molecules") or []
            for mol in molecules:
                pref = (mol.get("pref_name") or "").lower()
                if pref == drug_name:
                    return mol.get("molecule_chembl_id")
            if molecules:
                return molecules[0].get("molecule_chembl_id")

        return None

    def _chembl_id_to_uniprot_entries(self, chembl_id: str) -> List[Dict[str, str]]:
        mech_data = self._get_json(
            f"{CHEMBL_BASE}/mechanism.json?molecule_chembl_id={quote(chembl_id)}&limit=20"
        )
        mechanisms = (mech_data or {}).get("mechanisms") or []
        target_to_moa: Dict[str, str] = {}
        for item in mechanisms:
            tid = item.get("target_chembl_id")
            if tid and tid not in target_to_moa:
                target_to_moa[tid] = item.get("mechanism_of_action") or ""

        if not target_to_moa:
            return []

        target_ids = list(target_to_moa.keys())[: self.max_targets_per_drug]
        joined = ",".join(target_ids)
        target_data = self._get_json(
            f"{CHEMBL_BASE}/target.json?target_chembl_id__in={quote(joined)}&limit=50"
        )
        targets = (target_data or {}).get("targets") or []

        results: List[Dict[str, str]] = []
        seen_acc = set()
        for tgt in targets:
            tid = tgt.get("target_chembl_id", "")
            moa = target_to_moa.get(tid, "")
            for comp in tgt.get("target_components") or []:
                acc = comp.get("accession")
                if acc and acc not in seen_acc:
                    seen_acc.add(acc)
                    results.append(
                        {
                            "uniprot_id": acc,
                            "mechanism_of_action": moa,
                            "component_description": comp.get("component_description") or "",
                        }
                    )
                    if len(results) >= self.max_targets_per_drug:
                        return results
        return results

    def fetch_uniprot_sequence(self, uniprot_id: str, offline: bool = False) -> Optional[Dict[str, str]]:
        if uniprot_id in self.uniprot_cache:
            cached = self.uniprot_cache[uniprot_id]
            return cached if cached.get("sequence") else None
        if offline:
            return None

        data = self._get_json(f"{UNIPROT_BASE}/{quote(uniprot_id)}.json")
        if not data:
            self.uniprot_cache[uniprot_id] = {}
            self._maybe_flush()
            return None

        seq = (data.get("sequence") or {}).get("value") or ""
        genes = data.get("genes") or []
        gene_symbol = ""
        if genes:
            gene_symbol = ((genes[0].get("geneName") or {}).get("value")) or ""

        protein_desc = data.get("proteinDescription") or {}
        rec_name = ((protein_desc.get("recommendedName") or {}).get("fullName") or {}).get("value") or ""

        record = {
            "uniprot_id": uniprot_id,
            "gene_symbol": gene_symbol,
            "protein_name": rec_name,
            "sequence": seq,
        }
        self.uniprot_cache[uniprot_id] = record
        self._maybe_flush()
        return record if seq else None

    def resolve_trial_targets(
        self,
        nctid: str,
        raw_drugs: str,
        raw_smiles: str,
        offline: bool = False,
    ) -> List[ProteinTarget]:
        """Resolve all unique protein targets for a clinical trial row."""
        targets: Dict[str, ProteinTarget] = {}

        # 1. Check custom map by NCT ID first
        for tgt in self.custom_map.get(nctid.lower(), []):
            targets[tgt.uniprot_id] = tgt

        drug_names = normalize_drug_names(raw_drugs)
        smiles_list = parse_list_field(raw_smiles)

        # Pair SMILES with InChIKeys
        inchikeys: List[Optional[str]] = [smiles_to_inchikey(s) for s in smiles_list]

        # Build lookup keys: (cache_key, drug_name, inchikey)
        queries: List[Tuple[str, str, Optional[str]]] = []
        for idx, smi in enumerate(smiles_list):
            if smi.lower() in self.custom_map:
                for tgt in self.custom_map[smi.lower()]:
                    targets[tgt.uniprot_id] = tgt
            ik = inchikeys[idx]
            if ik:
                queries.append((f"ik:{ik}", "", ik))

        for name in drug_names:
            if name in self.custom_map:
                for tgt in self.custom_map[name]:
                    targets[tgt.uniprot_id] = tgt
            queries.append((f"name:{name}", name, None))

        for cache_key, name, ik in queries:
            if cache_key in self.drug_cache:
                uniprot_entries = self.drug_cache[cache_key]
            elif offline:
                continue
            else:
                chembl_id = self._resolve_chembl_id(name, ik)
                uniprot_entries = self._chembl_id_to_uniprot_entries(chembl_id) if chembl_id else []
                self.drug_cache[cache_key] = uniprot_entries
                self._maybe_flush()

            for entry in uniprot_entries:
                uid = entry.get("uniprot_id", "")
                if not uid or uid in targets:
                    continue
                seq_rec = self.fetch_uniprot_sequence(uid, offline=offline)
                if not seq_rec or not seq_rec.get("sequence"):
                    continue
                targets[uid] = ProteinTarget(
                    uniprot_id=uid,
                    gene_symbol=seq_rec.get("gene_symbol", ""),
                    protein_name=seq_rec.get("protein_name") or entry.get("component_description", ""),
                    sequence=seq_rec["sequence"],
                    mechanism_of_action=entry.get("mechanism_of_action", ""),
                    source="chembl_uniprot",
                )
                if len(targets) >= self.max_targets_per_drug:
                    return list(targets.values())

        return list(targets.values())


def collect_trial_rows(csv_paths: Sequence[Path]) -> List[Dict[str, str]]:
    """Read standard HINT phase CSV files into dictionaries."""
    rows: List[Dict[str, str]] = []
    for path in csv_paths:
        with path.open("r", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                rows.append(row)
    return rows
