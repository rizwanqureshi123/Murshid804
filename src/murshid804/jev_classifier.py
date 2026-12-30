"""TypeSafe AI Jev (System One) clinical trial pass/fail decision classifier.

Supports:
  1. Zero-shot Jev classification from clinical trial protocol + drug + target protein metadata
  2. Hybrid Jev classification conditioned on Protein-HINT calibrated risk & attention signals
  3. Validation-fitted calibrated fusion (convex blend + regularized logistic meta-classifier)
     with zero test-set leakage
  4. Confidence-gated triage (auto-decide high-confidence PASS/FAIL, defer borderline trials)
  5. Persistent JSONL response caching (never re-bill the same trial) + offline `--dry-run` mode
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_JEV_MODEL = "jev-latest"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LOCAL_KEV_URL = "http://127.0.0.1:8000"

_NCT_PATTERN = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)


def _parse_drug_list(raw_drugs: Any) -> List[str]:
    """Parse TOP-style stringified drug lists or plain sequences into clean drug strings."""
    if isinstance(raw_drugs, (list, tuple)):
        return [str(x).strip() for x in raw_drugs if str(x).strip()]
    text = str(raw_drugs or "").strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple)):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    return [p.strip() for p in re.split(r"[;,|]", text) if p.strip()]


def deidentify_text(
    text: str,
    drugs: Sequence[str] = (),
    sponsor: str = "",
    nctid: str = "",
    targets: Sequence[str] = (),
) -> str:
    """Scrub trial identifiers, drug names, sponsor names, and optional target names from free text."""
    if not text:
        return text
    out = _NCT_PATTERN.sub("[TRIAL_ID]", text)
    if nctid and len(nctid.strip()) >= 6:
        out = re.sub(re.escape(nctid.strip()), "[TRIAL_ID]", out, flags=re.IGNORECASE)

    # Mask drug names longest-first so multi-word combinations match before substrings
    drug_tokens: List[Tuple[str, str]] = []
    for idx, d in enumerate(drugs, start=1):
        clean_d = str(d or "").strip()
        if len(clean_d) >= 3:
            drug_tokens.append((clean_d, f"[DRUG_{idx}]"))
            # Also scrub parenthetical or slash-separated sub-names >= 4 chars
            for sub in re.split(r"[/(),+]+", clean_d):
                sub_c = sub.strip()
                if len(sub_c) >= 4 and sub_c.lower() != clean_d.lower():
                    drug_tokens.append((sub_c, f"[DRUG_{idx}]"))
    drug_tokens.sort(key=lambda kv: len(kv[0]), reverse=True)
    for tok, repl in drug_tokens:
        out = re.sub(rf"(?<!\w){re.escape(tok)}(?!\w)", repl, out, flags=re.IGNORECASE)

    clean_sponsor = str(sponsor or "").strip()
    if len(clean_sponsor) >= 4:
        out = re.sub(rf"(?<!\w){re.escape(clean_sponsor)}(?!\w)", "[SPONSOR]", out, flags=re.IGNORECASE)

    tgt_tokens = sorted({str(t).strip() for t in targets if str(t or "").strip() and len(str(t).strip()) >= 3}, key=len, reverse=True)
    for idx, tok in enumerate(tgt_tokens, start=1):
        out = re.sub(rf"(?<!\w){re.escape(tok)}(?!\w)", f"[TARGET_{idx}]", out, flags=re.IGNORECASE)

    return out


def compute_state_hash(state: Dict[str, Any]) -> str:
    """Stable SHA-256 fingerprint of a trial's input state for strict cache invalidation."""
    canonical = json.dumps(state, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass
class JevDecisionResult:
    """Structured decision returned by Jev / local Kev for a single clinical trial."""

    nctid: str
    mode: str
    model: str
    pass_probability: float
    decision: str
    decision_confidence: float
    decision_probabilities: Dict[str, float]
    primary_risk: str
    primary_risk_probabilities: Dict[str, float]
    feasibility_score: float
    hint_probability: Optional[float] = None
    multiscale_scores: Optional[Dict[str, float]] = None
    state_hash: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_trial_state(
    trial_row: Dict[str, str],
    protein_meta: Optional[List[Dict[str, Any]]] = None,
    hint_signal: Optional[Dict[str, Any]] = None,
    multiscale_dossier: Optional[Dict[str, Any]] = None,
    max_criteria_chars: int = 2400,
    protocol_text: Optional[str] = None,
    omit_nctid: bool = False,
    deidentify: bool = False,
    mask_targets: bool = False,
    sponsor_name: str = "",
) -> Dict[str, Any]:
    """Assemble a concise, structured 5-scale state payload for Jev / Kev evaluation.

    When `deidentify=True` (Experiment 8 / Config E), strips all explicit trial and entity
    identifiers (`nctid`, drug names -> `[DRUG_k]`, sponsor names -> `[SPONSOR]`, and any
    matching occurrences in eligibility criteria and protocol text) to test LLM reasoning
    without trial/drug identity lookup. When `mask_targets=True`, additionally anonymizes
    target identifiers (`uniprot_id`, `gene_symbol`, `protein_name` -> `[TARGET_k]`).
    """
    drugs_list = _parse_drug_list(trial_row.get("drugs", ""))
    target_names_for_scrub: List[str] = []
    if mask_targets:
        for item in (protein_meta or [])[:6]:
            for k in ("uniprot_id", "gene_symbol", "protein_name"):
                v = str(item.get(k, "")).strip()
                if v:
                    target_names_for_scrub.append(v)

    criteria_text = (trial_row.get("criteria") or "").strip()
    if deidentify:
        criteria_text = deidentify_text(
            criteria_text,
            drugs=drugs_list,
            sponsor=sponsor_name or str(trial_row.get("sponsor", "")),
            nctid=str(trial_row.get("nctid", "")),
            targets=target_names_for_scrub if mask_targets else (),
        )
    if len(criteria_text) > max_criteria_chars:
        criteria_text = criteria_text[:max_criteria_chars] + " ...[truncated]"

    targets_summary: List[Dict[str, str]] = []
    for idx, item in enumerate((protein_meta or [])[:6], start=1):
        if mask_targets:
            targets_summary.append(
                {
                    "target_id": f"[TARGET_{idx}]",
                    "mechanism_of_action": str(item.get("mechanism_of_action", "")),
                }
            )
        else:
            targets_summary.append(
                {
                    "uniprot_id": str(item.get("uniprot_id", "")),
                    "gene_symbol": str(item.get("gene_symbol", "")),
                    "protein_name": str(item.get("protein_name", "")),
                    "mechanism_of_action": str(item.get("mechanism_of_action", "")),
                }
            )

    state: Dict[str, Any] = {}
    if not omit_nctid and not deidentify:
        state["nctid"] = trial_row.get("nctid", "")

    if deidentify:
        drugs_repr = repr([f"[DRUG_{i}]" for i in range(1, max(len(drugs_list), 1) + 1)]) if drugs_list else "[]"
    else:
        drugs_repr = trial_row.get("drugs", "")

    state.update(
        {
            "phase": trial_row.get("phase", ""),
            "diseases": trial_row.get("diseases", ""),
            "icdcodes": trial_row.get("icdcodes", ""),
            "drugs": drugs_repr,
            "scale2_target_proteins": targets_summary if targets_summary else "unmapped",
            "scale5_eligibility_criteria": criteria_text,
        }
    )

    if multiscale_dossier:
        state["multiscale_biology"] = {
            "scale3_reactome_pathways": multiscale_dossier.get("scale3_pathways", []),
            "scale3_pathway_count": multiscale_dossier.get("scale3_pathway_count", 0),
            "scale3_string_ppi_degree": multiscale_dossier.get("scale3_ppi_degree", 0),
            "scale4_safety_liability_count": multiscale_dossier.get("scale4_safety_liability_count", 0),
            "scale4_safety_liabilities": multiscale_dossier.get("scale4_safety_liabilities", []),
            "scale4_gnomad_lof_oe": multiscale_dossier.get("scale4_lof_oe"),
            "scale5_sm_tractability": multiscale_dossier.get("scale5_sm_tractability", 0.0),
            "scale5_ab_tractability": multiscale_dossier.get("scale5_ab_tractability", 0.0),
            "scale5_genetic_disease_match": multiscale_dossier.get("scale5_genetic_disease_match", 0.0),
            "scale5_matched_disease": multiscale_dossier.get("scale5_matched_disease", ""),
        }

    if protocol_text:
        clean_proto = protocol_text
        if deidentify:
            clean_proto = deidentify_text(
                clean_proto,
                drugs=drugs_list,
                sponsor=sponsor_name or str(trial_row.get("sponsor", "")),
                nctid=str(trial_row.get("nctid", "")),
                targets=target_names_for_scrub if mask_targets else (),
            )
        state["scale5_prestart_protocol"] = clean_proto[:900]

    if hint_signal is not None:
        p_cal = float(hint_signal.get("prob_calibrated", hint_signal.get("prob_raw", 0.5)))
        state["protein_hint_assessment"] = {
            "predicted_pass_probability": round(p_cal, 4),
            "distance_from_decision_boundary": round(abs(p_cal - 0.5), 4),
            "has_mapped_protein_target": bool(hint_signal.get("has_protein_target", False)),
            "attn_dti_to_final": hint_signal.get("attn_dti_to_final"),
            "attn_pk_to_final": hint_signal.get("attn_pk_to_final"),
            "attn_aug_to_final": hint_signal.get("attn_aug_to_final"),
            "attn_protein_disease_to_aug": hint_signal.get("attn_protein_disease_to_aug"),
            "attn_risk_disease_to_aug": hint_signal.get("attn_risk_disease_to_aug"),
        }

    return state


def _extract_noul_prob(noul_obj: Any) -> float:
    for attr in ("noul", "probability", "prob", "yes_probability", "value"):
        val = getattr(noul_obj, attr, None)
        if isinstance(val, (int, float)):
            return float(max(0.0, min(1.0, val)))
    if isinstance(noul_obj, dict):
        for key in ("noul", "probability", "prob", "yes_probability", "value"):
            val = noul_obj.get(key)
            if isinstance(val, (int, float)):
                return float(max(0.0, min(1.0, val)))
    return 0.5


def _extract_choice(choice_obj: Any, default_label: str) -> Tuple[str, float, Dict[str, float]]:
    label = getattr(choice_obj, "choice", None)
    probs = getattr(choice_obj, "probabilities", None)
    conf = getattr(choice_obj, "confidence", None)

    if isinstance(choice_obj, dict):
        label = choice_obj.get("choice", label)
        probs = choice_obj.get("probabilities", probs)
        conf = choice_obj.get("confidence", conf)

    probs_dict: Dict[str, float] = {}
    if isinstance(probs, dict):
        probs_dict = {str(k): float(v) for k, v in probs.items()}

    if label is None and probs_dict:
        label = max(probs_dict.items(), key=lambda kv: kv[1])[0]
    label_str = str(label) if label is not None else default_label

    if isinstance(conf, (int, float)):
        conf_val = float(max(0.0, min(1.0, conf)))
    elif probs_dict:
        conf_val = float(max(probs_dict.values()))
    else:
        conf_val = 0.5

    return label_str, conf_val, probs_dict


def _extract_score(score_obj: Any) -> float:
    for attr in ("score", "value", "expected_score"):
        val = getattr(score_obj, attr, None)
        if isinstance(val, (int, float)):
            return float(val)
    if isinstance(score_obj, dict):
        for key in ("score", "value", "expected_score"):
            val = score_obj.get(key)
            if isinstance(val, (int, float)):
                return float(val)
    return 0.5


class JevTrialClassifier:
    """TypeSafe AI Jev System One wrapper with JSONL caching & dry-run support."""

    def __init__(
        self,
        model: str = DEFAULT_JEV_MODEL,
        provider: str = "typesafe",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        cache_path: Optional[Path] = None,
        dry_run: bool = False,
        request_delay: float = 0.05,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.provider = provider.lower()
        self.dry_run = dry_run
        self.request_delay = request_delay
        self.max_retries = max_retries
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._cache: Dict[str, JevDecisionResult] = {}

        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._load_cache()

        self._client = None
        if not self.dry_run:
            self._init_client(api_key=api_key, base_url=base_url)

    def _init_client(self, api_key: Optional[str], base_url: Optional[str]) -> None:
        try:
            from typesafe_sdk import TypeSafeClient
        except ImportError as exc:
            raise RuntimeError(
                "typesafe-sdk is not installed. Run `pip install typesafe-sdk` "
                "(or pass --dry-run to test the pipeline offline)."
            ) from exc

        kwargs: Dict[str, Any] = {}
        if self.provider == "local":
            # Free local open-source System One server (e.g., jaredpalmer/kev or Cloudflare Clef)
            kwargs["api_key"] = api_key or os.environ.get("LOCAL_KEV_API_KEY", "local-open-source")
            kwargs["base_url"] = base_url or os.environ.get("LOCAL_KEV_BASE_URL", DEFAULT_LOCAL_KEV_URL)
        elif self.provider == "openrouter":
            resolved_key = api_key or os.environ.get("OPENROUTER_API_KEY")
            if not resolved_key:
                raise RuntimeError("Set OPENROUTER_API_KEY or pass --api-key for provider=openrouter.")
            kwargs["api_key"] = resolved_key
            kwargs["base_url"] = base_url or OPENROUTER_BASE_URL
            if "/" not in self.model and not self.model.startswith("~"):
                self.model = f"typesafe/{self.model}"
        else:
            resolved_key = api_key or os.environ.get("TYPESAFE_API_KEY")
            if not resolved_key:
                raise RuntimeError("Set TYPESAFE_API_KEY or pass --api-key for provider=typesafe.")
            kwargs["api_key"] = resolved_key
            if base_url:
                kwargs["base_url"] = base_url

        self._client = TypeSafeClient(**kwargs)

    @staticmethod
    def _cache_key(nctid: str, mode: str, model: str, state_hash: str = "") -> str:
        return f"{nctid}::{mode}::{model}::{state_hash}"

    def _load_cache(self) -> None:
        if self.cache_path is None or not self.cache_path.exists():
            return
        with self.cache_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    res = JevDecisionResult(**data)
                    if res.state_hash:
                        self._cache[self._cache_key(res.nctid, res.mode, res.model, res.state_hash)] = res
                except Exception:
                    continue

    def _append_cache(self, result: JevDecisionResult) -> None:
        self._cache[self._cache_key(result.nctid, result.mode, result.model, result.state_hash)] = result
        if self.cache_path is None:
            return
        with self.cache_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result.to_dict()) + "\n")

    def _simulate_dry_run(
        self,
        nctid: str,
        mode: str,
        state: Dict[str, Any],
        hint_signal: Optional[Dict[str, Any]],
        state_hash: str = "",
    ) -> JevDecisionResult:
        """Deterministic offline simulator for pipeline testing without API calls."""
        if hint_signal is not None:
            base_p = float(hint_signal.get("prob_calibrated", hint_signal.get("prob_raw", 0.5)))
        else:
            has_targets = isinstance(state.get("scale2_target_proteins"), list) and len(
                state["scale2_target_proteins"]
            ) > 0
            ms = state.get("multiscale_biology") or {}
            gen_bonus = 0.08 * float(ms.get("scale5_genetic_disease_match", 0.0))
            safety_pen = 0.02 * min(int(ms.get("scale4_safety_liability_count", 0)), 5)
            base_p = (0.56 if has_targets else 0.48) + gen_bonus - safety_pen

        base_p = max(0.02, min(0.98, base_p))
        if base_p >= 0.62:
            decision = "PASS"
        elif base_p <= 0.38:
            decision = "FAIL"
        else:
            decision = "BORDERLINE_REVIEW"

        conf = abs(base_p - 0.5) * 2.0
        return JevDecisionResult(
            nctid=nctid,
            mode=mode,
            model=f"{self.model}-dry-run",
            pass_probability=round(base_p, 6),
            decision=decision,
            decision_confidence=round(conf, 4),
            decision_probabilities={
                "PASS": round(base_p, 4),
                "FAIL": round(1.0 - base_p, 4),
                "BORDERLINE_REVIEW": round(max(0.0, 1.0 - conf), 4),
            },
            primary_risk="low_risk" if base_p >= 0.55 else "efficacy_risk",
            primary_risk_probabilities={"low_risk": round(base_p, 4), "efficacy_risk": round(1.0 - base_p, 4)},
            feasibility_score=round(base_p, 4),
            hint_probability=None if hint_signal is None else float(hint_signal.get("prob_calibrated", 0.5)),
            multiscale_scores={
                "scale1_molecular_pk": round(base_p, 3),
                "scale2_target_protein": round(base_p, 3),
                "scale3_pathway_network": round(base_p, 3),
                "scale4_organ_safety": round(base_p, 3),
                "scale5_clinical_genetics": round(base_p, 3),
            },
            state_hash=state_hash,
        )

    def classify_trial(
        self,
        trial_row: Dict[str, str],
        protein_meta: Optional[List[Dict[str, Any]]] = None,
        hint_signal: Optional[Dict[str, Any]] = None,
        multiscale_dossier: Optional[Dict[str, Any]] = None,
        mode: str = "hybrid",
        protocol_text: Optional[str] = None,
        omit_nctid: bool = False,
        deidentify: bool = False,
        mask_targets: bool = False,
        sponsor_name: str = "",
    ) -> JevDecisionResult:
        nctid = trial_row["nctid"]
        effective_model = f"{self.model}-dry-run" if self.dry_run else self.model
        state = build_trial_state(
            trial_row=trial_row,
            protein_meta=protein_meta,
            hint_signal=hint_signal if mode == "hybrid" else None,
            multiscale_dossier=multiscale_dossier,
            max_criteria_chars=650 if protocol_text else 2400,
            protocol_text=protocol_text,
            omit_nctid=omit_nctid,
            deidentify=deidentify,
            mask_targets=mask_targets,
            sponsor_name=sponsor_name,
        )
        state_hash = compute_state_hash(state)
        key = self._cache_key(nctid, mode, effective_model, state_hash)
        if key in self._cache:
            return self._cache[key]

        if self.dry_run:
            result = self._simulate_dry_run(
                nctid, mode, state, hint_signal if mode == "hybrid" else None, state_hash=state_hash
            )
            self._append_cache(result)
            return result

        from typesafe_sdk import Choice, Noul, Score

        rubric_5 = ["very_weak", "weak", "uncertain", "strong", "very_strong"]
        questions = {
            "pass_trial": Noul(
                instructions=(
                    "Using multiscale biological reasoning across molecular PK/safety, drug-target "
                    "protein mechanism, Reactome/STRING pathway context, organ safety liabilities "
                    "and gnomAD essentiality, human genetic disease support, clinical eligibility "
                    "criteria, and any Protein-HINT risk scores in state, will this trial pass?"
                )
            ),
            "decision": Choice(
                instructions="Select the final clinical trial go/no-go decision from all multiscale evidence.",
                criteria={
                    "PASS": "Strong biological, genetic, safety, and protocol evidence supporting success.",
                    "FAIL": "Clear molecular, safety, pathway, genetic, or recruitment red flags.",
                    "BORDERLINE_REVIEW": "Mixed or uncertain multiscale signals requiring human clinical review.",
                },
            ),
            "primary_risk": Choice(
                instructions="Identify the primary biological or clinical scale driving failure risk.",
                criteria={
                    "low_risk": "Coherent multiscale support across target, pathway, safety, and trial design.",
                    "scale1_molecular_pk_toxicity": "Chemistry, PK/ADMET, or dose-limiting toxicity risk.",
                    "scale2_target_engagement": "Weak, unmapped, or non-selective drug-protein target fit.",
                    "scale3_pathway_redundancy": "High PPI hubness or pathway bypass/resistance liability.",
                    "scale4_organ_safety_essentiality": "Curated organ safety liabilities or essential-gene toxicity.",
                    "scale5_clinical_genetics_recruitment": "Weak target-disease genetics or overly restrictive cohort criteria.",
                },
            ),
            "feasibility": Score(
                instructions="Rate overall likelihood of meeting primary endpoints.",
                criteria=["very_unlikely", "unlikely", "uncertain", "likely", "very_likely"],
            ),
            "scale1_molecular_pk": Score(
                instructions="Rate Scale 1 (Molecular chemistry & ADMET/PK safety) support for trial success.",
                criteria=rubric_5,
            ),
            "scale2_target_protein": Score(
                instructions="Rate Scale 2 (Drug-target protein mechanism coherence) support for trial success.",
                criteria=rubric_5,
            ),
            "scale3_pathway_network": Score(
                instructions="Rate Scale 3 (Reactome pathway & STRING PPI network) support vs bypass/hub risk.",
                criteria=rubric_5,
            ),
            "scale4_organ_safety": Score(
                instructions="Rate Scale 4 (Organ safety liabilities & gnomAD essentiality) tolerability.",
                criteria=rubric_5,
            ),
            "scale5_clinical_genetics": Score(
                instructions="Rate Scale 5 (Open Targets genetic evidence, tractability & eligibility feasibility).",
                criteria=rubric_5,
            ),
        }

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                response = self._client.system_one(
                    state=state,
                    questions=questions,
                    model=self.model,
                )
                time.sleep(self.request_delay)

                pass_prob = _extract_noul_prob(response.nouls["pass_trial"])
                decision, decision_conf, decision_probs = _extract_choice(
                    response.choices["decision"], default_label="PASS" if pass_prob >= 0.5 else "FAIL"
                )
                primary_risk, _, risk_probs = _extract_choice(
                    response.choices["primary_risk"], default_label="scale5_clinical_genetics_recruitment"
                )
                feasibility = _extract_score(response.scores["feasibility"])
                scale_scores = {
                    k: round(_extract_score(response.scores[k]), 4)
                    for k in (
                        "scale1_molecular_pk",
                        "scale2_target_protein",
                        "scale3_pathway_network",
                        "scale4_organ_safety",
                        "scale5_clinical_genetics",
                    )
                    if k in getattr(response, "scores", {})
                }

                result = JevDecisionResult(
                    nctid=nctid,
                    mode=mode,
                    model=self.model,
                    pass_probability=round(pass_prob, 6),
                    decision=decision,
                    decision_confidence=round(decision_conf, 4),
                    decision_probabilities=decision_probs,
                    primary_risk=primary_risk,
                    primary_risk_probabilities=risk_probs,
                    feasibility_score=round(feasibility, 4),
                    hint_probability=(
                        None
                        if hint_signal is None
                        else float(hint_signal.get("prob_calibrated", hint_signal.get("prob_raw", 0.5)))
                    ),
                    multiscale_scores=scale_scores or None,
                    state_hash=state_hash,
                )
                self._append_cache(result)
                return result
            except Exception as exc:
                last_err = exc
                time.sleep(1.0 * (2**attempt))

        raise RuntimeError(f"Jev/Kev API call failed for {nctid} after {self.max_retries} retries: {last_err}")

    def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            self._client.close()


def _log_loss(labels: Sequence[int], probs: Sequence[float]) -> float:
    eps = 1e-7
    total = 0.0
    for y, p in zip(labels, probs):
        pc = max(eps, min(1.0 - eps, float(p)))
        total += -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))
    return total / max(len(labels), 1)


def _brier(labels: Sequence[int], probs: Sequence[float]) -> float:
    return sum((float(p) - float(y)) ** 2 for y, p in zip(labels, probs)) / max(len(labels), 1)


def fit_convex_fusion_weight(
    val_labels: Sequence[int],
    val_p_hint: Sequence[float],
    val_p_jev: Sequence[float],
    objective: str = "brier",
    steps: int = 101,
) -> Tuple[float, float]:
    """Find optimal weight w in [0, 1] for `w * p_hint + (1 - w) * p_jev` strictly on validation data."""
    if len(val_labels) == 0:
        return 0.5, 0.25
    best_w = 0.5
    best_score = float("inf")
    scorer = _log_loss if objective == "logloss" else _brier

    for step in range(steps):
        w = step / (steps - 1)
        blended = [w * ph + (1.0 - w) * pj for ph, pj in zip(val_p_hint, val_p_jev)]
        score = scorer(val_labels, blended)
        if score < best_score:
            best_score = score
            best_w = w

    return best_w, best_score


def apply_convex_fusion(
    p_hint: Sequence[float],
    p_jev: Sequence[float],
    weight_hint: float,
) -> List[float]:
    return [weight_hint * ph + (1.0 - weight_hint) * pj for ph, pj in zip(p_hint, p_jev)]
