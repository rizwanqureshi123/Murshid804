"""Map clinical-trial drugs to target protein sequences (ChEMBL + UniProt).

Fast batched implementation:
1. Deduplicates all unique SMILES/InChIKeys and normalized drug names across the dataset.
2. Silences RDKit stderr spam (e.g., metal-coordination complexes) and validates InChIKeys.
3. Queries ChEMBL in bulk (`__in` batches for InChIKey, uppercase pref_name, mechanisms,
   and targets) and UniProt in bulk (`/uniprotkb/accessions?accessions=...`), reducing
   Phase I mapping from hours to ~1 minute.
4. Persists incremental JSON caches so interrupted runs resume cleanly.
"""

from __future__ import annotations

import ast
import csv
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import quote

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.inchi import MolToInchiKey

    RDLogger.DisableLog("rdApp.*")
except ImportError:  # pragma: no cover
    Chem = None  # type: ignore
    MolToInchiKey = None  # type: ignore


CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
UNIPROT_BASE = "https://rest.uniprot.org/uniprotkb"

_NOISE_PATTERNS = [
    r"\([^)]*\)",
    r"\[[^\]]*\]",
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|ml|iu|units?|mg/m2|mg/kg)\b",
    r"\b(?:sequential|continuous|oral|iv|intravenous|subcutaneous|placebo|"
    r"standard of care|soc|arm\s*[a-z0-9]+|cohort\s*[a-z0-9]+|dose\s*\d+|"
    r"low dose|high dose|combination|monotherapy|regimen|schedule)\b",
]
_NOISE_RE = re.compile("|".join(_NOISE_PATTERNS), flags=re.IGNORECASE)
_SPLIT_RE = re.compile(r"\s*(?:/|\+|;|\bplus\b|\band\b|\bwith\b)\s*", flags=re.IGNORECASE)
_INCHIKEY_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")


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
    """Convert a SMILES string to a validated 27-char standard InChIKey."""
    if not smiles or Chem is None or MolToInchiKey is None:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        ik = MolToInchiKey(mol)
        if ik and _INCHIKEY_RE.match(ik):
            return ik
    except Exception:
        return None
    return None


def chunked(items: Sequence[str], size: int) -> List[List[str]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def load_custom_protein_map(path: Path) -> Dict[str, List[ProteinTarget]]:
    """Load an optional local TSV/CSV mapping drug names/SMILES/NCTIDs to proteins."""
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


def _parse_uniprot_entry(data: Dict[str, Any]) -> Optional[Dict[str, str]]:
    uid = data.get("primaryAccession") or ""
    seq = (data.get("sequence") or {}).get("value") or ""
    if not uid or not seq:
        return None
    genes = data.get("genes") or []
    gene_symbol = ""
    if genes:
        gene_symbol = ((genes[0].get("geneName") or {}).get("value")) or ""
    protein_desc = data.get("proteinDescription") or {}
    rec_name = ((protein_desc.get("recommendedName") or {}).get("fullName") or {}).get("value") or ""
    return {
        "uniprot_id": uid,
        "gene_symbol": gene_symbol,
        "protein_name": rec_name,
        "sequence": seq,
    }


class ProteinTargetMapper:
    """Fast batched ChEMBL + UniProt resolver with persistent JSON caching."""

    def __init__(
        self,
        cache_dir: Path,
        request_delay: float = 0.05,
        timeout: float = 25.0,
        max_targets_per_drug: int = 8,
        batch_size: int = 40,
        max_workers: int = 4,
        custom_map: Optional[Dict[str, List[ProteinTarget]]] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.request_delay = request_delay
        self.timeout = timeout
        self.max_targets_per_drug = max_targets_per_drug
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.custom_map = custom_map or {}

        self.drug_cache_path = self.cache_dir / "drug_to_uniprot_cache.json"
        self.uniprot_cache_path = self.cache_dir / "uniprot_sequence_cache.json"

        self.drug_cache: Dict[str, List[Dict[str, str]]] = self._load_json(self.drug_cache_path)
        self.uniprot_cache: Dict[str, Dict[str, str]] = self._load_json(self.uniprot_cache_path)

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

    def _get_json(self, url: str) -> Optional[Dict[str, Any]]:
        if requests is None:
            raise RuntimeError("requests is required for online ChEMBL/UniProt lookups.")
        headers = {"Accept": "application/json", "User-Agent": "Murshid804/0.2"}
        for attempt in range(3):
            try:
                resp = requests.get(url, headers=headers, timeout=self.timeout)
                if resp.status_code == 200:
                    if self.request_delay > 0:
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

    def _batch_fetch_chembl_ids_by_inchikey(self, inchikeys: Sequence[str]) -> Dict[str, str]:
        ik_to_chembl: Dict[str, str] = {}
        batches = chunked(list(inchikeys), self.batch_size)
        if not batches:
            return ik_to_chembl

        def fetch_batch(batch: List[str]) -> List[Tuple[str, str]]:
            joined = ",".join(batch)
            data = self._get_json(
                f"{CHEMBL_BASE}/molecule.json?molecule_structures__standard_inchi_key__in={quote(joined)}&limit=100"
            )
            found: List[Tuple[str, str]] = []
            for mol in (data or {}).get("molecules") or []:
                cid = mol.get("molecule_chembl_id")
                ik = (mol.get("molecule_structures") or {}).get("standard_inchi_key")
                if cid and ik:
                    found.append((ik, cid))
            return found

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = [pool.submit(fetch_batch, b) for b in batches]
            for fut in as_completed(futures):
                for ik, cid in fut.result():
                    ik_to_chembl.setdefault(ik, cid)
        return ik_to_chembl

    def _batch_fetch_chembl_ids_by_name(self, drug_names: Sequence[str]) -> Dict[str, str]:
        name_to_chembl: Dict[str, str] = {}
        # Filter out names with characters that break comma-separated __in queries
        safe_names = [n for n in drug_names if "," not in n and len(n) <= 80]
        batches = chunked(safe_names, self.batch_size)
        if not batches:
            return name_to_chembl

        def fetch_batch(batch: List[str]) -> List[Tuple[str, str]]:
            upper_joined = ",".join(n.upper() for n in batch)
            data = self._get_json(
                f"{CHEMBL_BASE}/molecule.json?pref_name__in={quote(upper_joined)}&limit=100"
            )
            found: List[Tuple[str, str]] = []
            for mol in (data or {}).get("molecules") or []:
                cid = mol.get("molecule_chembl_id")
                pref = (mol.get("pref_name") or "").strip().lower()
                if cid and pref:
                    found.append((pref, cid))
            return found

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = [pool.submit(fetch_batch, b) for b in batches]
            for fut in as_completed(futures):
                for name, cid in fut.result():
                    name_to_chembl.setdefault(name, cid)
        return name_to_chembl

    def _batch_fetch_mechanisms_and_targets(
        self, chembl_ids: Sequence[str]
    ) -> Dict[str, List[Dict[str, str]]]:
        """Resolve {molecule_chembl_id: [{uniprot_id, mechanism_of_action, component_description}]}."""
        mol_to_target_moa: Dict[str, Dict[str, str]] = {cid: {} for cid in chembl_ids}
        all_target_ids = set()

        # 1. Batch mechanism queries
        mech_batches = chunked(list(chembl_ids), self.batch_size)

        def fetch_mech(batch: List[str]) -> List[Dict[str, Any]]:
            joined = ",".join(batch)
            data = self._get_json(
                f"{CHEMBL_BASE}/mechanism.json?molecule_chembl_id__in={quote(joined)}&limit=1000"
            )
            return (data or {}).get("mechanisms") or []

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for mechs in pool.map(fetch_mech, mech_batches):
                for item in mechs:
                    mcid = item.get("molecule_chembl_id")
                    tid = item.get("target_chembl_id")
                    if mcid in mol_to_target_moa and tid:
                        mol_to_target_moa[mcid].setdefault(tid, item.get("mechanism_of_action") or "")
                        all_target_ids.add(tid)

        # 2. Batch target -> UniProt accession queries
        target_to_components: Dict[str, List[Tuple[str, str]]] = {}
        target_batches = chunked(sorted(all_target_ids), self.batch_size)

        def fetch_targets(batch: List[str]) -> List[Dict[str, Any]]:
            joined = ",".join(batch)
            data = self._get_json(
                f"{CHEMBL_BASE}/target.json?target_chembl_id__in={quote(joined)}&limit=1000"
            )
            return (data or {}).get("targets") or []

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for targets in pool.map(fetch_targets, target_batches):
                for tgt in targets:
                    tid = tgt.get("target_chembl_id")
                    if not tid:
                        continue
                    comps: List[Tuple[str, str]] = []
                    for comp in tgt.get("target_components") or []:
                        acc = comp.get("accession")
                        if acc:
                            comps.append((acc, comp.get("component_description") or ""))
                    target_to_components[tid] = comps

        # 3. Assemble per-molecule UniProt entries
        result: Dict[str, List[Dict[str, str]]] = {}
        for mcid, tmap in mol_to_target_moa.items():
            entries: List[Dict[str, str]] = []
            seen = set()
            for tid, moa in tmap.items():
                for acc, desc in target_to_components.get(tid, []):
                    if acc not in seen:
                        seen.add(acc)
                        entries.append(
                            {
                                "uniprot_id": acc,
                                "mechanism_of_action": moa,
                                "component_description": desc,
                            }
                        )
                        if len(entries) >= self.max_targets_per_drug:
                            break
                if len(entries) >= self.max_targets_per_drug:
                    break
            result[mcid] = entries
        return result

    def _batch_fetch_uniprot_sequences(self, accessions: Sequence[str]) -> None:
        missing = sorted({acc for acc in accessions if acc and acc not in self.uniprot_cache})
        if not missing:
            return
        batches = chunked(missing, 80)

        def fetch_batch(batch: List[str]) -> Dict[str, Dict[str, str]]:
            joined = ",".join(batch)
            data = self._get_json(f"{UNIPROT_BASE}/accessions?accessions={quote(joined)}&format=json")
            found: Dict[str, Dict[str, str]] = {}
            if data is not None:
                for item in data.get("results") or []:
                    rec = _parse_uniprot_entry(item)
                    if rec:
                        found[rec["uniprot_id"]] = rec
            else:
                # Fallback to individual queries if one accession in the batch caused an HTTP 400
                for acc in batch:
                    single = self._get_json(f"{UNIPROT_BASE}/{quote(acc)}.json")
                    if single:
                        rec = _parse_uniprot_entry(single)
                        if rec:
                            found[acc] = rec
            for acc in batch:
                found.setdefault(acc, {})
            return found

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for batch_res in pool.map(fetch_batch, batches):
                self.uniprot_cache.update(batch_res)

    def prefetch_dataset_targets(
        self,
        rows: Sequence[Dict[str, str]],
        offline: bool = False,
        verbose: bool = True,
    ) -> None:
        """Bulk-resolve all unique InChIKeys, drug names, and UniProt sequences for a dataset."""
        if offline:
            return

        unique_iks = set()
        unique_names = set()
        for row in rows:
            for smi in parse_list_field(row.get("smiless", "")):
                ik = smiles_to_inchikey(smi)
                if ik and f"ik:{ik}" not in self.drug_cache:
                    unique_iks.add(ik)
            for name in normalize_drug_names(row.get("drugs", "")):
                if f"name:{name}" not in self.drug_cache:
                    unique_names.add(name)

        if verbose:
            print(
                f"Bulk ChEMBL lookup: {len(unique_iks):,} uncached InChIKeys, "
                f"{len(unique_names):,} uncached drug names (batch_size={self.batch_size})"
            )

        ik_to_cid = self._batch_fetch_chembl_ids_by_inchikey(sorted(unique_iks))
        name_to_cid = self._batch_fetch_chembl_ids_by_name(sorted(unique_names))

        all_cids = sorted(set(ik_to_cid.values()) | set(name_to_cid.values()))
        if verbose:
            print(
                f"Matched {len(ik_to_cid):,}/{len(unique_iks):,} InChIKeys and "
                f"{len(name_to_cid):,}/{len(unique_names):,} drug names -> "
                f"{len(all_cids):,} unique ChEMBL molecules"
            )

        cid_to_entries = self._batch_fetch_mechanisms_and_targets(all_cids) if all_cids else {}

        for ik in unique_iks:
            cid = ik_to_cid.get(ik)
            self.drug_cache[f"ik:{ik}"] = cid_to_entries.get(cid, []) if cid else []
        for name in unique_names:
            cid = name_to_cid.get(name)
            self.drug_cache[f"name:{name}"] = cid_to_entries.get(cid, []) if cid else []

        needed_uniprot = {
            entry["uniprot_id"]
            for entries in self.drug_cache.values()
            for entry in entries
            if entry.get("uniprot_id")
        }
        uncached_uniprot = [u for u in needed_uniprot if u not in self.uniprot_cache]
        if verbose:
            print(f"Bulk UniProt lookup: {len(uncached_uniprot):,} uncached accessions")

        if uncached_uniprot:
            self._batch_fetch_uniprot_sequences(uncached_uniprot)

        self.save_caches()

    def resolve_trial_targets(
        self,
        nctid: str,
        raw_drugs: str,
        raw_smiles: str,
        offline: bool = False,
    ) -> List[ProteinTarget]:
        """Resolve all unique protein targets for a single trial row from caches/custom map."""
        targets: Dict[str, ProteinTarget] = {}

        for tgt in self.custom_map.get(nctid.lower(), []):
            targets[tgt.uniprot_id] = tgt

        drug_names = normalize_drug_names(raw_drugs)
        smiles_list = parse_list_field(raw_smiles)

        cache_keys: List[str] = []
        for smi in smiles_list:
            if smi.lower() in self.custom_map:
                for tgt in self.custom_map[smi.lower()]:
                    targets[tgt.uniprot_id] = tgt
            ik = smiles_to_inchikey(smi)
            if ik:
                cache_keys.append(f"ik:{ik}")

        for name in drug_names:
            if name in self.custom_map:
                for tgt in self.custom_map[name]:
                    targets[tgt.uniprot_id] = tgt
            cache_keys.append(f"name:{name}")

        # If caller invokes resolve_trial_targets directly without prefetch, populate missing keys
        if not offline:
            missing_keys = [k for k in cache_keys if k not in self.drug_cache]
            if missing_keys:
                self.prefetch_dataset_targets(
                    [{"nctid": nctid, "drugs": raw_drugs, "smiless": raw_smiles}],
                    offline=False,
                    verbose=False,
                )

        for key in cache_keys:
            for entry in self.drug_cache.get(key, []):
                uid = entry.get("uniprot_id", "")
                if not uid or uid in targets:
                    continue
                seq_rec = self.uniprot_cache.get(uid) or {}
                if not seq_rec.get("sequence"):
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
