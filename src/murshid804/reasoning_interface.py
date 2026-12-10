"""Dual-Process (System 1 + System 2) Grounded LLM Reasoning & Q&A Interface for Murshid804.

Architecture:
  - System 1 (Calibrated Multiscale Predictor + Kev-4B / Clinical-Kev-4B):
      Provides strictly calibrated P(Pass), confidence-gated triage (PASS / FAIL /
      BORDERLINE_REVIEW), 5-scale biological scores, primary failure-scale attribution,
      and curated mechanistic evidence (targets, Reactome/STRING, Open Targets safety
      liabilities & gnomAD LoF, target-disease genetics, strictly pre-start protocol design).
  - System 2 (Grounded Natural-Language Reasoning & Interactive Q&A):
      Generates clinically legible mechanistic explanations and answers follow-up questions
      strictly grounded in System 1 outputs (preventing LLM probability hallucination).
      Supports free local open-source backends (Ollama, vLLM / OpenAI-compatible servers)
      with a zero-dependency deterministic evidence-grounded synthesizer fallback.
"""

from __future__ import annotations

import csv
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from murshid804.protein_mapping import parse_list_field
from murshid804.stats_and_plots import classify_therapeutic_area


RISK_SCALE_LABELS: Dict[str, str] = {
    "low_risk": "Low Overall Biological Risk",
    "scale1_molecular_pk_toxicity": "Scale 1: Molecular Chemistry / PK / ADMET Toxicity",
    "scale2_target_engagement": "Scale 2: Drug-Target Protein Engagement & Selectivity",
    "scale3_pathway_redundancy": "Scale 3: Pathway Redundancy & PPI Network Bypass",
    "scale4_organ_safety_essentiality": "Scale 4: Organ Safety Liabilities & Essential-Gene Toxicity",
    "scale5_clinical_genetics_recruitment": "Scale 5: Target-Disease Genetics & Protocol / Recruitment Feasibility",
}


def compute_triage_band(prob: float, tau: float = 0.40) -> Tuple[str, float]:
    """Return confidence-gated triage label and confidence = |2p - 1|."""
    conf = abs(float(prob) - 0.5) * 2.0
    if conf >= tau:
        return ("AUTO_PASS" if prob >= 0.5 else "AUTO_FAIL"), round(conf, 4)
    return "BORDERLINE_REVIEW", round(conf, 4)


class TrialDossierStore:
    """Loads completed Murshid804 System 1 predictions and 5-scale biological dossiers."""

    def __init__(
        self,
        data_dir: Path,
        results_dir: Path,
        phases: Sequence[str] = ("I", "II", "III"),
    ) -> None:
        self.data_dir = Path(data_dir)
        self.results_dir = Path(results_dir)
        self.trials: Dict[str, Dict[str, Any]] = {}
        self._load_all(phases)

    @staticmethod
    def _load_json(path: Path) -> Dict[str, Any]:
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    @staticmethod
    def _load_jsonl_by_nctid(path: Path) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        if not path.exists():
            return out
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("nctid"):
                    out[rec["nctid"]] = rec
            except Exception:
                continue
        return out

    def _load_all(self, phases: Sequence[str]) -> None:
        protocol_cache = self._load_json(self.results_dir / "protocol_cache" / "ctgov_v2_protocol_cache.json")

        for phase in phases:
            csv_path = self.data_dir / f"phase_{phase}_test.csv"
            if not csv_path.exists():
                continue

            prot_meta = self._load_json(self.results_dir / "protein_cache" / f"phase_{phase}_protein_metadata.json")
            ms_cache = self._load_json(self.results_dir / "multiscale_cache" / f"phase_{phase}_multiscale.json")
            hyb_sigs = self._load_json(
                self.results_dir / "multiscale_hybrid" / f"phase_{phase}" / "test_hybrid_signals.json"
            )

            # Prefer Clinical-Kev-4B if evaluated, else base Kev-4B
            clin_dir = self.results_dir / "clinical_kev_4b" / f"phase_{phase}"
            base_dir = self.results_dir / "kev_local" / f"phase_{phase}"
            kev_dir = clin_dir if (clin_dir / "jev_comparison_report.json").exists() else base_dir
            kev_source = "Clinical-Kev-4B (LoRA)" if kev_dir == clin_dir else "Kev-4B (Base)"
            kev_hyb = self._load_jsonl_by_nctid(kev_dir / "test_hybrid_decisions.jsonl")
            kev_zs = self._load_jsonl_by_nctid(kev_dir / "test_zeroshot_decisions.jsonl")
            kev_stack = self._load_json(kev_dir / "test_stack_probs.json")

            with csv_path.open("r", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    nid = (row.get("nctid") or "").strip()
                    if not nid:
                        continue
                    sig = hyb_sigs.get(nid) or {}
                    krec = kev_hyb.get(nid) or kev_zs.get(nid) or {}
                    p_hyb = float(sig.get("prob_calibrated", 0.5))
                    p_stack = float(kev_stack.get(nid, p_hyb)) if kev_stack else p_hyb
                    triage, conf = compute_triage_band(p_stack)
                    ms_dos = (ms_cache.get(nid) or {}).get("dossier") or {}
                    tgts = prot_meta.get(nid) or []
                    proto = protocol_cache.get(nid) or {}

                    lbl_raw = str(row.get("label", "")).strip()
                    label = int(lbl_raw) if lbl_raw in {"0", "1"} else None

                    self.trials[nid] = {
                        "nctid": nid,
                        "cohort": f"TOP Phase {phase} (Held-Out Test)",
                        "phase": phase,
                        "ground_truth_label": label,
                        "therapeutic_area": classify_therapeutic_area(
                            row.get("icdcodes", ""), row.get("diseases", "")
                        ),
                        "drugs": parse_list_field(row.get("drugs", "")),
                        "diseases": parse_list_field(row.get("diseases", "")),
                        "icdcodes": row.get("icdcodes", ""),
                        "criteria_excerpt": (row.get("criteria") or "")[:1200],
                        "system1_prediction": {
                            "pass_probability": round(p_stack, 4),
                            "hybrid_probability": round(p_hyb, 4),
                            "confidence": conf,
                            "triage_decision": triage,
                            "kev_model": kev_source,
                            "kev_decision": krec.get("decision", triage),
                            "kev_primary_risk": krec.get("primary_risk", "unknown"),
                            "kev_primary_risk_label": RISK_SCALE_LABELS.get(
                                krec.get("primary_risk", ""), krec.get("primary_risk", "Unknown")
                            ),
                            "kev_multiscale_scores": krec.get("multiscale_scores") or {},
                            "gnn_prob_mean": sig.get("gnn_prob_mean"),
                            "gnn_prob_std": sig.get("gnn_prob_std"),
                        },
                        "biological_evidence": {
                            "scale2_targets": [
                                {
                                    "gene_symbol": t.get("gene_symbol", ""),
                                    "uniprot_id": t.get("uniprot_id", ""),
                                    "protein_name": t.get("protein_name", ""),
                                    "mechanism_of_action": t.get("mechanism_of_action", ""),
                                }
                                for t in tgts[:6]
                            ],
                            "scale3_pathway_count": ms_dos.get("scale3_pathway_count", 0),
                            "scale3_pathways": (ms_dos.get("scale3_pathways") or [])[:6],
                            "scale3_ppi_degree": ms_dos.get("scale3_ppi_degree", 0),
                            "scale4_safety_liability_count": ms_dos.get("scale4_safety_liability_count", 0),
                            "scale4_safety_liabilities": (ms_dos.get("scale4_safety_liabilities") or [])[:6],
                            "scale4_gnomad_lof_oe": ms_dos.get("scale4_lof_oe"),
                            "scale5_genetic_disease_match": ms_dos.get("scale5_genetic_disease_match", 0.0),
                            "scale5_matched_disease": ms_dos.get("scale5_matched_disease", ""),
                            "scale5_sm_tractability": ms_dos.get("scale5_sm_tractability", 0.0),
                            "scale5_ab_tractability": ms_dos.get("scale5_ab_tractability", 0.0),
                        },
                        "prestart_protocol": {
                            "brief_title": proto.get("brief_title", ""),
                            "lead_sponsor": proto.get("lead_sponsor", ""),
                            "sponsor_class": proto.get("sponsor_class", ""),
                            "allocation": proto.get("allocation", ""),
                            "masking": proto.get("masking", ""),
                            "intervention_model": proto.get("intervention_model", ""),
                            "has_control_arm": proto.get("has_control_arm"),
                            "has_dmc": proto.get("has_dmc"),
                            "num_arms": proto.get("num_arms"),
                            "num_locations": proto.get("num_locations"),
                            "num_countries": proto.get("num_countries"),
                            "primary_outcomes_text": (proto.get("primary_outcomes_text") or "")[:400],
                        },
                    }

    def get(self, nctid: str) -> Optional[Dict[str, Any]]:
        return self.trials.get(nctid.strip().upper())

    def search(self, query: str = "", phase: str = "", limit: int = 40) -> List[Dict[str, Any]]:
        q = query.strip().lower()
        ph = phase.strip().upper()
        matches: List[Dict[str, Any]] = []
        for rec in self.trials.values():
            if ph and rec["phase"] != ph:
                continue
            if q:
                genes = " ".join(t.get("gene_symbol", "") for t in rec["biological_evidence"]["scale2_targets"])
                hay = " ".join(
                    [
                        rec["nctid"],
                        rec["therapeutic_area"],
                        " ".join(rec["drugs"]),
                        " ".join(rec["diseases"]),
                        genes,
                        rec["prestart_protocol"].get("brief_title", ""),
                    ]
                ).lower()
                if q not in hay:
                    continue
            matches.append(
                {
                    "nctid": rec["nctid"],
                    "phase": rec["phase"],
                    "therapeutic_area": rec["therapeutic_area"],
                    "drugs": rec["drugs"][:3],
                    "diseases": rec["diseases"][:2],
                    "targets": [t["gene_symbol"] for t in rec["biological_evidence"]["scale2_targets"][:3] if t.get("gene_symbol")],
                    "pass_probability": rec["system1_prediction"]["pass_probability"],
                    "triage_decision": rec["system1_prediction"]["triage_decision"],
                    "primary_risk": rec["system1_prediction"]["kev_primary_risk"],
                    "ground_truth_label": rec["ground_truth_label"],
                }
            )
            if len(matches) >= limit:
                break
        return matches


def build_grounded_system_prompt(dossier: Dict[str, Any]) -> str:
    """Build a strict evidence-grounded System 2 prompt anchored to Murshid804 System 1 outputs."""
    compact_payload = {
        "nctid": dossier.get("nctid"),
        "phase": dossier.get("phase"),
        "therapeutic_area": dossier.get("therapeutic_area"),
        "drugs": dossier.get("drugs"),
        "diseases": dossier.get("diseases"),
        "system1_prediction": dossier.get("system1_prediction"),
        "biological_evidence": dossier.get("biological_evidence"),
        "prestart_protocol": dossier.get("prestart_protocol"),
    }
    return (
        "You are Murshid804 System-2 Clinical Trial Reasoning Copilot, a translational medicine and "
        "biostatistics assistant.\n\n"
        "STRICT GROUNDING RULES:\n"
        "1. NEVER contradict or alter the System 1 calibrated pass probability, triage decision, or "
        "primary biological risk scale provided in the JSON dossier below.\n"
        "2. Cite ONLY the drugs, target genes, safety liabilities, genetic disease matches, pathways, "
        "and pre-start protocol attributes present in the dossier. If a field is missing or unmapped, "
        "state that explicitly rather than fabricating data.\n"
        "3. Never leak or rely on post-hoc ground truth outcomes unless the user explicitly asks to "
        "compare the prediction against the historical outcome.\n"
        "4. Organize responses clearly with: (a) Calibrated Prediction & Triage Summary, "
        "(b) Multiscale Biological & Protocol Mechanistic Reasoning (Scales 1-5+), and "
        "(c) Concrete De-Risking Recommendations.\n\n"
        f"GROUNDED TRIAL DOSSIER (JSON):\n{json.dumps(compact_payload, indent=2)}"
    )


def synthesize_deterministic_brief(
    dossier: Dict[str, Any],
    question: Optional[str] = None,
) -> str:
    """Zero-dependency, hallucination-free mechanistic reasoning brief strictly from System 1 evidence."""
    nid = dossier.get("nctid", "UNKNOWN")
    phase = dossier.get("phase", "?")
    ta = dossier.get("therapeutic_area", "Unknown")
    drugs = ", ".join(dossier.get("drugs") or ["Unspecified"])
    diseases = ", ".join(dossier.get("diseases") or ["Unspecified"])

    s1 = dossier.get("system1_prediction") or {}
    p_pass = float(s1.get("pass_probability", 0.5))
    conf = float(s1.get("confidence", abs(p_pass - 0.5) * 2.0))
    triage = s1.get("triage_decision", "BORDERLINE_REVIEW")
    risk_key = s1.get("kev_primary_risk", "unknown")
    risk_lbl = s1.get("kev_primary_risk_label", risk_key)
    scale_scores = s1.get("kev_multiscale_scores") or {}

    bio = dossier.get("biological_evidence") or {}
    targets = bio.get("scale2_targets") or []
    gene_list = [t.get("gene_symbol") or t.get("uniprot_id", "") for t in targets if t.get("gene_symbol") or t.get("uniprot_id")]
    moas = sorted({t.get("mechanism_of_action", "") for t in targets if t.get("mechanism_of_action")})
    n_pathways = int(bio.get("scale3_pathway_count") or 0)
    ppi_deg = int(bio.get("scale3_ppi_degree") or 0)
    n_safety = int(bio.get("scale4_safety_liability_count") or 0)
    safety_items = bio.get("scale4_safety_liabilities") or []
    lof_oe = bio.get("scale4_gnomad_lof_oe")
    gen_match = float(bio.get("scale5_genetic_disease_match") or 0.0)
    matched_dis = bio.get("scale5_matched_disease") or ""

    proto = dossier.get("prestart_protocol") or {}
    title = proto.get("brief_title") or ""
    sponsor = proto.get("lead_sponsor") or "Unspecified"
    sponsor_cls = proto.get("sponsor_class") or ""
    alloc = proto.get("allocation") or "Unspecified"
    mask = proto.get("masking") or "Unspecified"
    n_locs = proto.get("num_locations")
    n_countries = proto.get("num_countries")

    lines: List[str] = []
    if question:
        lines.append(f"### Answer to: \"{question.strip()}\"")
        lines.append("")

    # 1. Executive Prediction & Triage
    verdict_phrase = (
        "a favorable probability of phase transition"
        if p_pass >= 0.65
        else ("an elevated risk of clinical attrition" if p_pass <= 0.35 else "a mixed/borderline risk profile requiring expert committee review")
    )
    lines.append(f"### 1. System 1 Calibrated Assessment — `{nid}` (Phase {phase}, {ta})")
    if title:
        lines.append(f"- **Study Title:** {title}")
    lines.append(f"- **Intervention / Indication:** {drugs} → {diseases}")
    lines.append(
        f"- **Calibrated Pass Probability:** **{p_pass * 100:.1f}%** (`P(Pass) = {p_pass:.4f}`), "
        f"indicating {verdict_phrase}."
    )
    lines.append(f"- **Confidence-Gated Triage:** **`{triage}`** (confidence = `{conf:.2f}`).")
    lines.append(f"- **Primary Biological Failure-Scale Attribution (`{s1.get('kev_model', 'Kev-4B')}`):** **{risk_lbl}** (`{risk_key}`).")

    # 2. Multiscale Mechanistic Reasoning
    lines.append("")
    lines.append("### 2. Multiscale Biological & Protocol Reasoning (Scales 1–5+)")
    if gene_list:
        moa_txt = f" ({'; '.join(moas[:2])})" if moas else ""
        lines.append(f"- **Scale 2 (Target Proteins & ESM-2):** Mapped to **{', '.join(gene_list[:5])}**{moa_txt}.")
    else:
        lines.append("- **Scale 2 (Target Proteins & ESM-2):** **Unmapped small-molecule target** in ChEMBL/UniProt — increases target-engagement uncertainty.")

    lines.append(
        f"- **Scale 3 (Pathways & PPI Network):** `{n_pathways}` curated Reactome pathways; "
        f"STRING high-confidence PPI degree = `{ppi_deg}`"
        + (" (high hub connectivity: monitor pleiotropic/bypass risk)." if ppi_deg >= 20 else ".")
    )

    safety_detail = f" (e.g., {', '.join(str(x) for x in safety_items[:3])})" if safety_items else ""
    lof_txt = f"; gnomAD LoF o/e = `{lof_oe:.2f}`" if isinstance(lof_oe, (int, float)) else ""
    if n_safety >= 10:
        lines.append(
            f"- **Scale 4 (Organ Safety & Essentiality):** **HIGH ALERT — `{n_safety}` Open Targets organ safety liabilities**{safety_detail}{lof_txt}. "
            "Elevated on-target toxicity burden substantially raises late-phase attrition risk."
        )
    elif n_safety > 0:
        lines.append(
            f"- **Scale 4 (Organ Safety & Essentiality):** `{n_safety}` Open Targets safety liability annotation(s){safety_detail}{lof_txt}."
        )
    else:
        lines.append(f"- **Scale 4 (Organ Safety & Essentiality):** `0` curated Open Targets organ safety liabilities recorded{lof_txt}.")

    if gen_match >= 0.60:
        lines.append(
            f"- **Scale 5 (Human Genetic Evidence):** **Strong target–disease genetic match (`{gen_match:.2f}`)**"
            + (f" matching *{matched_dis}*" if matched_dis else "")
            + ", historically associated with ~2x higher clinical approval odds."
        )
    elif gen_match > 0.0:
        lines.append(
            f"- **Scale 5 (Human Genetic Evidence):** Modest/weak target–disease genetic support (`{gen_match:.2f}`"
            + (f", matched: *{matched_dis}*" if matched_dis else "")
            + ") — efficacy translation requires strong biomarker validation."
        )
    else:
        lines.append("- **Scale 5 (Human Genetic Evidence):** No direct Open Targets genetic link detected for the listed indication (`0.00`).")

    loc_txt = f", {n_locs} sites across {n_countries} countries" if n_locs else ""
    lines.append(
        f"- **Scale 5+ (Pre-Start Protocol Design):** Sponsor `{sponsor}` ({sponsor_cls or 'N/A'}), "
        f"allocation `{alloc}`, masking `{mask}`"
        + (", DMC present" if proto.get("has_dmc") else "")
        + f"{loc_txt}."
    )

    if scale_scores:
        score_bits = ", ".join(f"`{k}`={v:.2f}" for k, v in scale_scores.items())
        lines.append(f"- **System One 5-Scale Decomposed Scores:** {score_bits}.")

    # 3. Actionable De-Risking Recommendations
    lines.append("")
    lines.append("### 3. Actionable Translational & De-Risking Recommendations")
    recs: List[str] = []
    if n_safety >= 10 or risk_key == "scale4_organ_safety_essentiality":
        recs.append(
            f"Prioritize proactive organ-safety monitoring and dose-optimization/therapeutic-index gating given {n_safety} curated target safety liabilities."
        )
    if not gene_list or risk_key == "scale2_target_engagement":
        recs.append(
            "Incorporate pharmacodynamic target-engagement biomarkers and exposure-response modeling to confirm selective on-target modulation."
        )
    if gen_match < 0.45:
        recs.append(
            "Strengthen patient stratification with genetic or molecular response biomarkers to compensate for limited human genetic target-disease validation."
        )
    if str(alloc).upper() != "RANDOMIZED" and phase in {"II", "III"}:
        recs.append(
            "Evaluate adding a randomized comparator/control arm and independent Data Monitoring Committee (DMC) to reduce efficacy readout bias."
        )
    if triage == "BORDERLINE_REVIEW":
        recs.append(
            "Because Murshid804 places this trial in `BORDERLINE_REVIEW`, route to a human clinical-development review board before capital commitment."
        )
    if not recs:
        recs.append(
            "Multiscale biological, genetic, safety, and protocol indicators align favorably; maintain standard DMC oversight and prespecified primary endpoint rigor."
        )
    for r in recs:
        lines.append(f"- {r}")

    if question and any(tok in question.lower() for tok in ("actual", "outcome", "truth", "really", "happen")):
        gt = dossier.get("ground_truth_label")
        if gt is not None:
            lines.append("")
            lines.append(
                f"*(Historical TOP ground-truth outcome requested: **{'PASS (1)' if gt == 1 else 'FAIL (0)'}**.)*"
            )

    return "\n".join(lines)


class MurshidReasoningClient:
    """System 2 LLM reasoning client supporting Ollama, OpenAI-compatible servers, or deterministic fallback."""

    def __init__(
        self,
        backend: str = "auto",
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 45.0,
    ) -> None:
        self.backend = backend.lower().strip()
        self.model = model
        self.base_url = base_url
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout

    def _call_ollama(self, messages: List[Dict[str, str]]) -> Tuple[str, str]:
        url = (self.base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        model = self.model or os.environ.get("MURSHID_OLLAMA_MODEL", "")
        if not model:
            # Discover first installed Ollama model automatically
            req = urllib.request.Request(f"{url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                tags = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in (tags.get("models") or []) if m.get("name")]
            if not models:
                raise RuntimeError("No models installed in local Ollama.")
            preferred = [m for m in models if any(k in m.lower() for k in ("qwen", "llama", "mistral", "gemma"))]
            model = preferred[0] if preferred else models[0]

        payload = json.dumps({"model": model, "messages": messages, "stream": False}).encode("utf-8")
        req = urllib.request.Request(
            f"{url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = ((data.get("message") or {}).get("content") or "").strip()
        if not content:
            raise RuntimeError("Empty response from Ollama.")
        return content, f"ollama/{model}"

    def _call_openai_compat(self, messages: List[Dict[str, str]]) -> Tuple[str, str]:
        url = (self.base_url or os.environ.get("OPENAI_BASE_URL", "")).rstrip("/")
        if not url:
            raise RuntimeError("Set --base-url or OPENAI_BASE_URL for openai-compatible backend.")
        model = self.model or os.environ.get("MURSHID_LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = json.dumps({"model": model, "messages": messages, "temperature": 0.2}).encode("utf-8")
        endpoint = url if url.endswith("/chat/completions") else f"{url}/chat/completions"
        req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        if not content:
            raise RuntimeError("Empty response from OpenAI-compatible server.")
        return content, f"openai-compat/{model}"

    def reason(
        self,
        dossier: Dict[str, Any],
        question: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Generate grounded natural-language mechanistic reasoning or answer a follow-up question."""
        sys_prompt = build_grounded_system_prompt(dossier)
        user_msg = (
            question.strip()
            if question and question.strip()
            else (
                "Provide a concise, evidence-grounded clinical trial outcome reasoning report covering: "
                "1) System 1 calibrated prediction & triage interpretation, "
                "2) Multiscale biological & pre-start protocol risk drivers (Scales 1-5+), and "
                "3) Concrete translational de-risking recommendations."
            )
        )
        messages: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        for turn in (history or [])[-8:]:
            if turn.get("role") in {"user", "assistant"} and turn.get("content"):
                messages.append({"role": turn["role"], "content": str(turn["content"])})
        messages.append({"role": "user", "content": user_msg})

        if self.backend == "deterministic":
            return {
                "answer": synthesize_deterministic_brief(dossier, question=question),
                "backend_used": "deterministic-grounded",
            }

        if self.backend == "ollama":
            text, used = self._call_ollama(messages)
            return {"answer": text, "backend_used": used}

        if self.backend in {"openai", "vllm", "openai-compat"}:
            text, used = self._call_openai_compat(messages)
            return {"answer": text, "backend_used": used}

        # Auto mode: try local Ollama -> OpenAI-compatible env -> deterministic grounded fallback
        try:
            text, used = self._call_ollama(messages)
            return {"answer": text, "backend_used": used}
        except Exception:
            pass
        if self.base_url or os.environ.get("OPENAI_BASE_URL"):
            try:
                text, used = self._call_openai_compat(messages)
                return {"answer": text, "backend_used": used}
            except Exception:
                pass
        return {
            "answer": synthesize_deterministic_brief(dossier, question=question),
            "backend_used": "deterministic-grounded (no local Ollama/LLM server detected)",
        }
