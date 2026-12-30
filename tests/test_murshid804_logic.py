"""Verification tests for Murshid804 core logic (runs with stdlib only)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from murshid804.evaluation import (
    compute_binary_metrics_pure,
    compute_ece,
    compute_triage_curve,
    evaluate_predictions_report,
)
from murshid804.jev_classifier import (
    JevTrialClassifier,
    apply_convex_fusion,
    build_trial_state,
    fit_convex_fusion_weight,
)
from murshid804.protein_hint_model import (
    PROTEIN_HINT_EDGES,
    PROTEIN_HINT_NODES,
    build_protein_hint_adjacency_spec,
)
from murshid804.protein_mapping import (
    ProteinTargetMapper,
    load_custom_protein_map,
    normalize_drug_names,
    parse_list_field,
)


class TestProteinMapping(unittest.TestCase):
    def test_normalize_combination_drugs(self):
        raw = "['regorafenib (bay73-4506) - sequential / cisplatin / pemetrexed', 'cisplatin + placebo']"
        names = normalize_drug_names(raw)
        self.assertIn("regorafenib", names)
        self.assertIn("cisplatin", names)
        self.assertIn("pemetrexed", names)
        self.assertNotIn("placebo", names)

    def test_parse_list_field(self):
        self.assertEqual(parse_list_field("['CCO', 'CCN']"), ["CCO", "CCN"])

    def test_custom_protein_map_and_offline_resolver(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tsv = tmp_path / "custom.tsv"
            tsv.write_text(
                "drug_name\tuniprot_id\tgene_symbol\tprotein_name\tsequence\tmechanism_of_action\n"
                "regorafenib\tP35968\tKDR\tVEGFR2\tMQSKVLLAVALWLCVETRA\tVEGFR2 inhibitor\n",
                encoding="utf-8",
            )
            cmap = load_custom_protein_map(tsv)
            mapper = ProteinTargetMapper(cache_dir=tmp_path / "cache", custom_map=cmap)
            targets = mapper.resolve_trial_targets(
                nctid="NCT01187615",
                raw_drugs="['regorafenib (bay73-4506) - sequential / cisplatin']",
                raw_smiles="['CCO']",
                offline=True,
            )
            self.assertEqual(len(targets), 1)
            self.assertEqual(targets[0].uniprot_id, "P35968")
            self.assertEqual(targets[0].gene_symbol, "KDR")

    def test_batched_prefetch_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            mapper = ProteinTargetMapper(cache_dir=Path(tmp), request_delay=0.0, max_workers=2)

            def fake_get_json(url: str):
                if "pref_name__in=" in url:
                    return {"molecules": [{"molecule_chembl_id": "CHEMBL1946170", "pref_name": "REGORAFENIB"}]}
                if "mechanism.json" in url:
                    return {
                        "mechanisms": [
                            {
                                "molecule_chembl_id": "CHEMBL1946170",
                                "target_chembl_id": "CHEMBL279",
                                "mechanism_of_action": "VEGFR2 inhibitor",
                            }
                        ]
                    }
                if "target.json" in url:
                    return {
                        "targets": [
                            {
                                "target_chembl_id": "CHEMBL279",
                                "target_components": [{"accession": "P35968", "component_description": "VEGFR2"}],
                            }
                        ]
                    }
                if "uniprotkb/accessions" in url:
                    return {
                        "results": [
                            {
                                "primaryAccession": "P35968",
                                "sequence": {"value": "MQSKVLLAVALWLCVETRA"},
                                "genes": [{"geneName": {"value": "KDR"}}],
                                "proteinDescription": {
                                    "recommendedName": {"fullName": {"value": "VEGFR-2"}}
                                },
                            }
                        ]
                    }
                return {}

            mapper._get_json = fake_get_json  # type: ignore[method-assign]
            rows = [{"nctid": "NCT01187615", "drugs": "['regorafenib']", "smiless": "['CCO']"}]
            mapper.prefetch_dataset_targets(rows, offline=False, verbose=False)
            targets = mapper.resolve_trial_targets("NCT01187615", "['regorafenib']", "['CCO']", offline=True)
            self.assertEqual(len(targets), 1)
            self.assertEqual(targets[0].uniprot_id, "P35968")
            self.assertEqual(targets[0].gene_symbol, "KDR")
            self.assertEqual(targets[0].mechanism_of_action, "VEGFR2 inhibitor")


class TestProteinHINTTopology(unittest.TestCase):
    def test_16_node_symmetric_adjacency(self):
        nodes, adj, str2num = build_protein_hint_adjacency_spec()
        self.assertEqual(len(nodes), 16)
        self.assertEqual(nodes[-1], "final")
        for key in ("protein", "DTI", "protein_disease"):
            self.assertIn(key, str2num)

        n = len(nodes)
        for i in range(n):
            self.assertEqual(adj[i][i], float(n))
            for j in range(n):
                self.assertEqual(adj[i][j], adj[j][i])

        for u, v in PROTEIN_HINT_EDGES:
            self.assertEqual(adj[str2num[u]][str2num[v]], 1.0)


class TestJevClassifierAndEvaluation(unittest.TestCase):
    def test_state_builder_and_dry_run_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "cache.jsonl"
            clf = JevTrialClassifier(cache_path=cache_file, dry_run=True)
            row = {
                "nctid": "NCT00000001",
                "phase": "phase 1",
                "diseases": "['lung cancer']",
                "icdcodes": "[['C34']]",
                "drugs": "['osimertinib']",
                "criteria": "Inclusion Criteria: EGFR mutation positive.",
            }
            signal = {"prob_calibrated": 0.78, "has_protein_target": True, "attn_dti_to_final": 0.82}
            state = build_trial_state(
                row,
                [{"uniprot_id": "P00533", "gene_symbol": "EGFR"}],
                signal,
                multiscale_dossier={"scale3_pathways": ["Signaling by EGFR"], "scale5_genetic_disease_match": 0.91},
            )
            self.assertIn("protein_hint_assessment", state)
            self.assertIn("multiscale_biology", state)
            self.assertEqual(state["scale2_target_proteins"][0]["gene_symbol"], "EGFR")
            self.assertAlmostEqual(state["multiscale_biology"]["scale5_genetic_disease_match"], 0.91, places=4)

            r1 = clf.classify_trial(row, [{"uniprot_id": "P00533"}], signal, mode="hybrid")
            self.assertEqual(r1.decision, "PASS")
            self.assertAlmostEqual(r1.pass_probability, 0.78, places=4)

            # Reloading from cache returns identical result
            clf2 = JevTrialClassifier(cache_path=cache_file, dry_run=True)
            r2 = clf2.classify_trial(row, [{"uniprot_id": "P00533"}], signal, mode="hybrid")
            self.assertEqual(r1.to_dict(), r2.to_dict())

    def test_convex_fusion_and_metrics(self):
        y = [1, 1, 0, 0, 1, 0]
        p_hint = [0.85, 0.70, 0.25, 0.30, 0.80, 0.20]
        p_jev = [0.60, 0.55, 0.45, 0.50, 0.55, 0.45]
        w, score = fit_convex_fusion_weight(y, p_hint, p_jev, objective="brier")
        self.assertGreater(w, 0.7)
        self.assertLess(score, 0.10)

        blended = apply_convex_fusion(p_hint, p_jev, w)
        metrics = compute_binary_metrics_pure(y, blended)
        self.assertAlmostEqual(metrics["roc_auc"], 1.0, places=4)
        self.assertAlmostEqual(metrics["pr_auc"], 1.0, places=4)
        self.assertLess(compute_ece(y, blended), 0.30)

        triage = compute_triage_curve(y, blended, [abs(p - 0.5) * 2 for p in blended])
        self.assertEqual(triage[0]["coverage"], 1.0)

        report = evaluate_predictions_report("I", y, blended, bootstrap=50)
        self.assertEqual(report["trials"], 6)
        self.assertIn("brier_score", report["confidence_intervals"])

    def test_jev_cli_dry_run_end_to_end_on_real_phase1_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "jev_out"
            cmd = [
                sys.executable,
                str(PROJECT_DIR / "scripts" / "run_jev_decision_layer.py"),
                "--phase",
                "I",
                "--dry-run",
                "--limit",
                "25",
                "--bootstrap",
                "50",
                "--output-dir",
                str(out_dir),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertIn("Phase I Decision Layer Comparison", proc.stdout)
            report = json.loads((out_dir / "jev_comparison_report.json").read_text(encoding="utf-8"))
            self.assertIn("Jev Zero-Shot", report)
            self.assertIn("Jev Hybrid Direct", report)
            self.assertEqual(report["Jev Zero-Shot"]["trials"], 25)


from murshid804.protein_hint_v2 import (
    compute_train_target_priors,
    extract_trial_prior_vector,
    select_validation_f1_threshold,
)


class TestProteinHINTv2Helpers(unittest.TestCase):
    def test_train_only_target_priors_and_threshold(self):
        meta = {
            "NCT1": [{"uniprot_id": "P1"}],
            "NCT2": [{"uniprot_id": "P1"}],
            "NCT3": [{"uniprot_id": "P2"}],
            "NCT_TEST": [{"uniprot_id": "P1"}],
            "NCT_UNMAPPED": [],
        }
        priors = compute_train_target_priors(["NCT1", "NCT2", "NCT3"], [1, 1, 0], meta, smoothing_m=2.0)
        vec_p1 = extract_trial_prior_vector("NCT_TEST", meta, priors, has_embedding=True)
        vec_un = extract_trial_prior_vector("NCT_UNMAPPED", meta, priors, has_embedding=False)
        self.assertEqual(vec_p1[0], 1.0)
        self.assertEqual(vec_un[0], 0.0)
        self.assertGreater(vec_p1[2], 0.0)  # P1 succeeded 2/2 > global 2/3
        self.assertAlmostEqual(vec_un[2], 0.0, places=6)

        thr, f1 = select_validation_f1_threshold([1, 1, 0, 0], [0.42, 0.45, 0.30, 0.35])
        self.assertAlmostEqual(f1, 1.0, places=4)
        self.assertGreater(thr, 0.35)
        self.assertLessEqual(thr, 0.42)


from murshid804.multiscale_bio import (
    MULTISCALE_FEATURE_NAMES,
    MultiscaleBioFetcher,
    match_target_disease_scores,
)


class TestMultiscaleBiology(unittest.TestCase):
    def test_disease_matching_and_trial_aggregation(self):
        assoc = [
            {
                "score": 0.88,
                "disease": {"name": "non-small cell lung carcinoma"},
                "datatypeScores": [{"id": "somatic_mutation", "score": 0.92}],
            },
            {
                "score": 0.40,
                "disease": {"name": "type 2 diabetes mellitus"},
                "datatypeScores": [{"id": "genetic_association", "score": 0.35}],
            },
        ]
        ov, gen, matched = match_target_disease_scores("['small cell lung carcinoma']", assoc)
        self.assertEqual(matched, "non-small cell lung carcinoma")
        self.assertAlmostEqual(ov, 0.88, places=4)
        self.assertAlmostEqual(gen, 0.92, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            fetcher = MultiscaleBioFetcher(cache_dir=Path(tmp))
            fetcher.ot_cache["P00533"] = {
                "ensembl_id": "ENSG00000146648",
                "approved_symbol": "EGFR",
                "pathway_count": 24,
                "top_level_pathways": ["Signal Transduction"],
                "safety_liability_count": 2,
                "safety_events": ["cardiotoxicity", "rash"],
                "sm_tractability": 1.0,
                "ab_tractability": 1.0,
                "lof_oe": 0.25,
                "associated_diseases": assoc,
            }
            fetcher.string_cache["P00533"] = {"ppi_degree": 25, "mean_ppi_score": 0.95}
            rec = fetcher.build_trial_multiscale_record(
                nctid="NCT01187615",
                diseases_text="['small cell lung carcinoma']",
                protein_targets=[{"uniprot_id": "P00533"}],
            )
            self.assertTrue(rec["has_multiscale"])
            self.assertEqual(len(rec["features"]), len(MULTISCALE_FEATURE_NAMES))
            self.assertGreater(rec["features"][4], 0.7)  # 1 - 0.25 = 0.75 LoF intolerance
            self.assertAlmostEqual(rec["features"][7], 0.92, places=4)


from murshid804.outcome_labeling import (
    classify_why_stopped,
    detect_phase_progressions,
    parse_pvalue,
    resolve_trial_outcome_tier1,
)


class TestOutcomeLabeling(unittest.TestCase):
    def test_why_stopped_and_pvalue_parsing(self):
        self.assertEqual(classify_why_stopped("Terminated due to lack of efficacy")[0], 0)
        self.assertEqual(classify_why_stopped("Closed early due to COVID-19 pandemic"), (None, "why_stopped_administrative_censored"))
        self.assertEqual(classify_why_stopped("Poor accrual and slow enrollment")[0], 0)
        self.assertLess(parse_pvalue("<0.001"), 0.001)
        self.assertAlmostEqual(parse_pvalue("= 0.24"), 0.24, places=4)

    def test_phase_progression_and_censoring(self):
        rows = [
            {
                "nctid": "NCT100",
                "status": "completed",
                "why_stop": "",
                "phase": "phase 1",
                "drugs": "['osimertinib']",
                "diseases": "['non-small cell lung cancer']",
                "start_date": "2018-01",
            },
            {
                "nctid": "NCT200",
                "status": "recruiting",
                "why_stop": "",
                "phase": "phase 2",
                "drugs": "['osimertinib']",
                "diseases": "['non-small cell lung cancer']",
                "start_date": "2023-05",
            },
            {
                "nctid": "NCT300",
                "status": "terminated",
                "why_stop": "Business decision by sponsor",
                "phase": "phase 1",
                "drugs": "['drugx']",
                "diseases": "['melanoma']",
                "start_date": "2021-03",
            },
        ]
        prog = detect_phase_progressions(rows)
        self.assertEqual(prog.get("NCT100"), "NCT200")

        r100 = resolve_trial_outcome_tier1(rows[0], prog)
        self.assertEqual(r100.label, 1)
        self.assertEqual(r100.tier, "tier1_verified")

        r200 = resolve_trial_outcome_tier1(rows[1], prog)
        self.assertIsNone(r200.label)
        self.assertEqual(r200.censor_status, "right_censored_ongoing")

        r300 = resolve_trial_outcome_tier1(rows[2], prog)
        self.assertIsNone(r300.label)
        self.assertEqual(r300.censor_status, "admin_censored")

        # Terminated trial sharing a drug MUST remain label=0 (never overwritten by phase progression)
        term_row = {
            "nctid": "NCT100",
            "status": "terminated",
            "why_stop": "Unacceptable dose-limiting toxicity",
            "phase": "phase 1",
            "drugs": "['osimertinib']",
            "diseases": "['lung cancer']",
            "start_date": "2019-01",
        }
        r_term = resolve_trial_outcome_tier1(term_row, prog)
        self.assertEqual(r_term.label, 0)
        self.assertEqual(r_term.reason, "why_stopped_efficacy_or_safety_failure")

        # Backbone drug + generic cancer word must NOT falsely link unrelated experimental drug
        backbone_rows = [
            {
                "nctid": "NCT501",
                "status": "completed",
                "phase": "phase 1",
                "drugs": "['novel_agent_xyz', 'paclitaxel']",
                "diseases": "['breast cancer']",
                "start_date": "2019-01",
            },
            {
                "nctid": "NCT502",
                "status": "completed",
                "phase": "phase 2",
                "drugs": "['paclitaxel']",
                "diseases": "['ovarian cancer']",
                "start_date": "2021-01",
            },
        ]
        self.assertNotIn("NCT501", detect_phase_progressions(backbone_rows))

    def test_label_extended_trials_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            inp = tmp_path / "ext.csv"
            inp.write_text(
                "nctid,status,why_stop,phase,diseases,drugs,start_date\n"
                "NCT100,completed,,phase 1,['lung cancer'],['osimertinib'],2019-01\n"
                "NCT200,recruiting,,phase 2,['lung cancer'],['osimertinib'],2023-06\n"
                "NCT300,terminated,lack of efficacy,phase 1,['breast cancer'],['drugz'],2022-02\n"
                "NCT400,terminated,COVID-19 pandemic,phase 1,['melanoma'],['drugy'],2021-04\n",
                encoding="utf-8",
            )
            out_dir = tmp_path / "out"
            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_DIR / "scripts" / "label_extended_trials.py"),
                    "--input-csv",
                    str(inp),
                    "--output-dir",
                    str(out_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            summary = json.loads((out_dir / "labeling_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["tier1_verified_count"], 2)  # NCT100=1, NCT300=0
            self.assertEqual(summary["tier1_positive_count"], 1)
            self.assertEqual(summary["censor_status_counts"]["right_censored_ongoing"], 1)
            self.assertEqual(summary["censor_status_counts"]["admin_censored"], 1)

    def test_label_extended_trials_blind_gold_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            inp = tmp_path / "heldout.csv"
            inp.write_text(
                "nctid,status,why_stop,phase,diseases,drugs,start_date,label\n"
                "NCT100,completed,,phase 1,['lung cancer'],['osimertinib'],2019-01,1\n"
                "NCT200,recruiting,,phase 2,['lung cancer'],['osimertinib'],2023-06,1\n"
                "NCT300,terminated,lack of efficacy,phase 1,['breast cancer'],['drugz'],2022-02,0\n",
                encoding="utf-8",
            )
            out_dir = tmp_path / "val_out"
            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_DIR / "scripts" / "label_extended_trials.py"),
                    "--input-csv",
                    str(inp),
                    "--validate-gold-column",
                    "label",
                    "--output-dir",
                    str(out_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            summary = json.loads((out_dir / "labeling_summary.json").read_text(encoding="utf-8"))
            val = summary["validation_against_gold"]
            self.assertEqual(val["gold_total"], 3)
            t1 = val["by_tier"]["tier1_verified"]
            self.assertEqual(t1["labeled_count"], 2)
            self.assertAlmostEqual(t1["accuracy"], 1.0, places=4)
            self.assertAlmostEqual(t1["cohen_kappa"], 1.0, places=4)
            self.assertTrue((out_dir / "labeler_validation_report.md").exists())
            self.assertTrue((out_dir / "labeled_for_eval.csv").exists())

    def test_ctgov_study_json_parsing_for_extended_cohort(self):
        from murshid804.outcome_labeling import extract_outcome_record_from_ctgov_study

        sys.path.insert(0, str(PROJECT_DIR / "scripts"))
        from download_extended_ctgov import parse_ctgov_study_to_row

        fake_study = {
            "hasResults": True,
            "protocolSection": {
                "identificationModule": {"nctId": "NCT09999999"},
                "statusModule": {
                    "overallStatus": "COMPLETED",
                    "startDateStruct": {"date": "2022-05-01"},
                    "completionDateStruct": {"date": "2024-08-15"},
                },
                "designModule": {"enrollmentInfo": {"count": 120}},
                "armsInterventionsModule": {
                    "interventions": [{"type": "DRUG", "name": "Osimertinib"}]
                },
                "conditionsModule": {"conditions": ["Lung Cancer"]},
                "eligibilityModule": {"eligibilityCriteria": "Inclusion Criteria:\nAge >= 18"},
                "descriptionModule": {"briefSummary": "Phase 2 study of osimertinib."},
                "sponsorCollaboratorsModule": {
                    "leadSponsor": {"name": "AstraZeneca", "class": "INDUSTRY"}
                },
                "outcomesModule": {"primaryOutcomes": [{"measure": "Overall Response Rate"}]},
                "referencesModule": {"references": [{"pmid": "39000001", "type": "RESULT"}]},
            },
            "resultsSection": {
                "outcomeMeasuresModule": {
                    "outcomeMeasures": [{"type": "PRIMARY", "analyses": [{"pValue": "0.012"}]}]
                }
            },
        }
        rec = extract_outcome_record_from_ctgov_study(fake_study)
        self.assertEqual(rec["overall_status"], "COMPLETED")
        self.assertEqual(rec["primary_pvalues"], [0.012])
        self.assertEqual(rec["result_pmids"], ["39000001"])

        row = parse_ctgov_study_to_row(
            fake_study,
            phase_str="II",
            drug_to_smiles={"osimertinib": "COc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(NC(=O)C=C)cc1N(C)CCN(C)C"},
            disease_to_icds={"lung cancer": ["C34.9"]},
        )
        self.assertIsNotNone(row)
        self.assertEqual(row["nctid"], "NCT09999999")
        self.assertEqual(row["phase"], "phase 2")
        self.assertIn("C34.9", row["icdcodes"])
        self.assertNotEqual(row["smiless"], "[]")


from murshid804.multiscale_hybrid import (
    aggregate_multiseed_signals,
    compute_train_icd_priors,
    extract_clinical_protocol_features,
    extract_icd_prefixes,
)


class TestMultiscaleHybridHelpers(unittest.TestCase):
    def test_icd_priors_protocol_complexity_and_signal_aggregation(self):
        train_rows = [
            {"nctid": "N1", "label": "1", "icdcodes": "[['C34.1', 'C34.9']]"},
            {"nctid": "N2", "label": "1", "icdcodes": "[['C34.0']]"},
            {"nctid": "N3", "label": "0", "icdcodes": "[['E11.9']]"},
        ]
        self.assertEqual(extract_icd_prefixes("[['C34.1', 'c34.9', 'E11.2']]"), ["C34", "E11"])
        priors = compute_train_icd_priors(train_rows, smoothing_m=2.0)
        row = {
            "nctid": "N_TEST",
            "icdcodes": "[['C34.1']]",
            "diseases": "['lung cancer']",
            "criteria": "Inclusion Criteria:\nAge >= 18\nStage IV\nExclusion Criteria:\nPregnant",
        }
        feats = extract_clinical_protocol_features(row, priors)
        self.assertEqual(len(feats), 7)
        self.assertGreater(feats[0], 0.0)  # C34 rate > global rate

        agg = aggregate_multiseed_signals(
            [
                {"N_TEST": {"prob_calibrated": 0.60, "cos_dti": 0.5}},
                {"N_TEST": {"prob_calibrated": 0.80, "cos_dti": 0.7}},
            ],
            ["N_TEST"],
        )
        self.assertAlmostEqual(agg["N_TEST"]["gnn_prob_mean"], 0.70, places=4)
        self.assertAlmostEqual(agg["N_TEST"]["gnn_prob_std"], 0.10, places=4)


class TestProtocolEnrichmentAndKevLoRA(unittest.TestCase):
    def test_prestart_protocol_zero_leakage_and_kev_jsonl(self):
        from murshid804.protocol_enrichment import (
            PROTOCOL_FEATURE_NAMES,
            build_prestart_protocol_text,
            compute_train_sponsor_priors,
            extract_prestart_protocol_record,
            extract_protocol_feature_vector,
        )

        study = {
            "protocolSection": {
                "identificationModule": {"nctId": "NCT888", "briefTitle": "Study of Drug X"},
                "statusModule": {"overallStatus": "TERMINATED", "whyStopped": "Lack of efficacy"},
                "sponsorCollaboratorsModule": {
                    "leadSponsor": {"name": "AstraZeneca", "class": "INDUSTRY"}
                },
                "oversightModule": {"oversightHasDmc": True},
                "designModule": {
                    "designInfo": {
                        "allocation": "RANDOMIZED",
                        "interventionModel": "PARALLEL",
                        "primaryPurpose": "TREATMENT",
                        "maskingInfo": {"masking": "DOUBLE"},
                    }
                },
                "armsInterventionsModule": {
                    "armGroups": [{"type": "EXPERIMENTAL"}, {"type": "PLACEBO_COMPARATOR"}]
                },
                "outcomesModule": {
                    "primaryOutcomes": [{"measure": "Progression-Free Survival"}],
                    "secondaryOutcomes": [{"measure": "Overall Survival"}],
                },
                "eligibilityModule": {"healthyVolunteers": False, "minimumAge": "18 Years", "sex": "ALL"},
                "contactsLocationsModule": {
                    "locations": [{"country": "United States"}, {"country": "Germany"}]
                },
                "descriptionModule": {"briefSummary": "Randomized Phase 2 oncology trial."},
            },
            "resultsSection": {"outcomeMeasuresModule": {"outcomeMeasures": [{"pValue": "0.99"}]}},
        }
        rec = extract_prestart_protocol_record(study)
        # Strictly zero post-start outcome leakage
        for forbidden in ("overall_status", "why_stopped", "resultsSection", "pValue"):
            self.assertNotIn(forbidden, rec)
        self.assertEqual(rec["allocation"], "RANDOMIZED")
        self.assertTrue(rec["has_control_arm"])
        self.assertEqual(rec["num_countries"], 2)

        txt = build_prestart_protocol_text(rec)
        self.assertIn("Progression-Free Survival", txt)
        self.assertNotIn("TERMINATED", txt)

        cache = {"NCT888": rec, "NCT889": rec}
        sp_priors = compute_train_sponsor_priors(
            [{"nctid": "NCT888", "label": "1"}, {"nctid": "NCT889", "label": "1"}],
            cache,
            smoothing_m=2.0,
        )
        vec = extract_protocol_feature_vector("NCT888", cache, sp_priors)
        self.assertEqual(len(vec), len(PROTOCOL_FEATURE_NAMES))
        self.assertEqual(vec[0], 1.0)  # randomized
        self.assertEqual(vec[1], 1.0)  # double-blinded

        sys.path.insert(0, str(PROJECT_DIR / "scripts"))
        from prepare_kev_lora_dataset import build_kev_record

        kev_rec = build_kev_record(
            row={"nctid": "NCT888", "phase": "phase 2", "diseases": "['lung cancer']", "drugs": "['drug x']", "label": "1"},
            protein_meta=[{"uniprot_id": "P00533", "gene_symbol": "EGFR"}],
            ms_dossier={"scale5_genetic_disease_match": 0.85},
            protocol_rec=rec,
        )
        self.assertIn("state", kev_rec)
        self.assertIn("scale5_prestart_protocol", kev_rec["state"])
        self.assertTrue(kev_rec["questions"]["trial_pass"]["label"])
        self.assertEqual(kev_rec["questions"]["decision"]["label"], "PASS")


class TestStatsAndSubgroups(unittest.TestCase):
    def test_delong_bootstrap_ta_and_case_studies(self):
        from murshid804.stats_and_plots import (
            classify_therapeutic_area,
            delong_roc_test,
            evaluate_therapeutic_area_subgroups,
            extract_clinical_case_studies,
            paired_bootstrap_delta,
            prevalence_normalized_pr_auc,
        )

        y = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        p_weak = [0.51, 0.49, 0.52, 0.48, 0.53, 0.47, 0.54, 0.46, 0.55, 0.45,
                  0.50, 0.51, 0.49, 0.52, 0.48, 0.53, 0.47, 0.54, 0.46, 0.50]
        p_strong = [0.95, 0.92, 0.88, 0.85, 0.80, 0.78, 0.75, 0.72, 0.70, 0.68,
                    0.10, 0.12, 0.15, 0.18, 0.22, 0.25, 0.28, 0.30, 0.32, 0.35]

        dl = delong_roc_test(y, p_weak, p_strong)
        self.assertGreater(dl["auc_b"], 0.95)
        self.assertGreater(dl["delta_auc"], 0.40)
        self.assertLess(dl["p_value"], 0.001)
        self.assertEqual(dl["significance"], "***")

        dl_same = delong_roc_test(y, p_strong, p_strong)
        self.assertEqual(dl_same["delta_auc"], 0.0)
        self.assertEqual(dl_same["p_value"], 1.0)

        bs = paired_bootstrap_delta(y, p_weak, p_strong, n_boot=100, seed=7)
        self.assertGreater(bs["pr_auc"]["delta"], 0.3)
        self.assertLess(bs["brier_score"]["delta"], -0.1)

        self.assertAlmostEqual(prevalence_normalized_pr_auc(0.75, 0.50), 0.50, places=4)
        self.assertEqual(classify_therapeutic_area("[['C34.9']]"), "Oncology")
        self.assertEqual(classify_therapeutic_area("[['G30.9']]"), "Neurology / CNS")
        self.assertEqual(classify_therapeutic_area("[['I10']]"), "Cardiovascular")
        self.assertEqual(classify_therapeutic_area("[['E11.9']]"), "Metabolic / Endocrine")

        rows = [
            {"nctid": f"NCT{i}", "label": str(lbl), "icdcodes": "[['C34.9']]", "diseases": "['lung cancer']", "drugs": "['drug']"}
            for i, lbl in enumerate(y)
        ]
        ta_rep = evaluate_therapeutic_area_subgroups(rows, p_strong, min_n=10)
        self.assertIn("Oncology", ta_rep)
        self.assertGreater(ta_rep["Oncology"]["roc_auc"], 0.95)

        cases = extract_clinical_case_studies(
            rows=rows,
            probs=p_strong,
            protein_meta={f"NCT{i}": [{"gene_symbol": "EGFR"}] for i in range(len(y))},
            multiscale_data={
                f"NCT{i}": {"dossier": {"scale4_safety_liability_count": 2, "scale5_genetic_disease_match": 0.9}}
                for i in range(len(y))
            },
            top_k=3,
        )
        self.assertEqual(len(cases["high_confidence_true_failures"]), 3)
        self.assertEqual(len(cases["high_confidence_true_successes"]), 3)


class TestReviewAuditHardening(unittest.TestCase):
    def test_leave_one_out_priors_eliminate_train_target_leakage(self):
        from murshid804.multiscale_hybrid import compute_train_icd_priors, extract_clinical_protocol_features
        from murshid804.protein_hint_v2 import compute_train_target_priors, extract_trial_prior_vector
        from murshid804.protocol_enrichment import compute_train_sponsor_priors, extract_protocol_feature_vector

        # Singleton target / ICD / sponsor in train MUST get exact 0.0 centered rate under LOO
        meta = {
            "NCT1": [{"uniprot_id": "P_SINGLE"}],
            "NCT2": [{"uniprot_id": "P_SHARED"}],
            "NCT3": [{"uniprot_id": "P_SHARED"}],
        }
        t_priors = compute_train_target_priors(["NCT1", "NCT2", "NCT3"], [1, 1, 0], meta, smoothing_m=5.0)
        # Without LOO, NCT1 leaks its own label=1 -> centered_rate > 0
        v_in = extract_trial_prior_vector("NCT1", meta, t_priors, has_embedding=True, exclude_label=None)
        self.assertGreater(v_in[2], 0.0)
        # With LOO (exclude_label=1), NCT1 has count 0 -> centered_rate == 0.0
        v_loo = extract_trial_prior_vector("NCT1", meta, t_priors, has_embedding=True, exclude_label=1)
        self.assertAlmostEqual(v_loo[2], 0.0, places=6)
        self.assertAlmostEqual(v_loo[3], 0.0, places=6)

        train_rows = [
            {"nctid": "NCT1", "label": "1", "icdcodes": "[['E11.9']]", "diseases": "['diabetes']", "criteria": "Inc"},
            {"nctid": "NCT2", "label": "1", "icdcodes": "[['C34.9']]", "diseases": "['lung']", "criteria": "Inc"},
            {"nctid": "NCT3", "label": "0", "icdcodes": "[['C34.9']]", "diseases": "['lung']", "criteria": "Inc"},
        ]
        icd_p = compute_train_icd_priors(train_rows, smoothing_m=10.0)
        f_icd_loo = extract_clinical_protocol_features(train_rows[0], icd_p, exclude_label=1)
        self.assertAlmostEqual(f_icd_loo[0], 0.0, places=6)

        pcache = {
            "NCT1": {"lead_sponsor": "UniqueBio"},
            "NCT2": {"lead_sponsor": "BigPharma"},
            "NCT3": {"lead_sponsor": "BigPharma"},
        }
        sp_p = compute_train_sponsor_priors(train_rows, pcache, smoothing_m=8.0)
        f_sp_loo = extract_protocol_feature_vector("NCT1", pcache, sp_p, exclude_label=1)
        self.assertAlmostEqual(f_sp_loo[18], 0.0, places=6)
        self.assertAlmostEqual(f_sp_loo[19], 0.0, places=6)

    def test_stricter_primary_efficacy_pvalue_labeling(self):
        from murshid804.outcome_labeling import (
            extract_primary_pvalues_from_ctgov_study,
            resolve_trial_outcome_tier1,
        )

        # Safety/AE primary measure MUST be ignored even with p < 0.001
        safety_study = {
            "resultsSection": {
                "outcomeMeasuresModule": {
                    "outcomeMeasures": [
                        {
                            "type": "PRIMARY",
                            "title": "Number of Participants With Treatment-Emergent Adverse Events",
                            "analyses": [{"pValue": "<0.001"}],
                        }
                    ]
                }
            }
        }
        self.assertEqual(extract_primary_pvalues_from_ctgov_study(safety_study), [])

        # Efficacy primary measure extracted cleanly
        eff_study = {
            "resultsSection": {
                "outcomeMeasuresModule": {
                    "outcomeMeasures": [
                        {
                            "type": "PRIMARY",
                            "title": "Progression-Free Survival (PFS) at 12 Months",
                            "analyses": [{"pValue": "0.012"}],
                        }
                    ]
                }
            }
        }
        self.assertEqual(extract_primary_pvalues_from_ctgov_study(eff_study), [0.012])

        # Phase I p < 0.05 alone must NOT auto-label as PASS (deferred to Tier-2)
        p1_row = {"nctid": "NCTP1", "status": "completed", "phase": "phase 1", "start_date": "2021-01"}
        r_p1 = resolve_trial_outcome_tier1(p1_row, {}, ctgov_record={"primary_pvalues": [0.01], "overall_status": "COMPLETED"})
        self.assertIsNone(r_p1.label)

        # Completed Phase II efficacy p < 0.05 -> PASS; p >= 0.05 -> FAIL
        p2_row = {"nctid": "NCTP2", "status": "completed", "phase": "phase 2", "start_date": "2021-01"}
        r_pass = resolve_trial_outcome_tier1(p2_row, {}, ctgov_record={"primary_pvalues": [0.01], "overall_status": "COMPLETED"})
        self.assertEqual(r_pass.label, 1)
        r_fail = resolve_trial_outcome_tier1(p2_row, {}, ctgov_record={"primary_pvalues": [0.42], "overall_status": "COMPLETED"})
        self.assertEqual(r_fail.label, 0)

    def test_jev_cache_invalidation_on_state_change(self):
        from murshid804.jev_classifier import JevTrialClassifier

        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "cache.jsonl"
            clf = JevTrialClassifier(cache_path=cache_file, dry_run=True)
            row = {"nctid": "NCT999", "phase": "phase 2", "diseases": "['nsclc']", "drugs": "['drugA']", "criteria": "Inc"}

            r1 = clf.classify_trial(row, hint_signal={"prob_calibrated": 0.25}, mode="hybrid")
            r2 = clf.classify_trial(row, hint_signal={"prob_calibrated": 0.85}, mode="hybrid")
            self.assertNotEqual(r1.state_hash, r2.state_hash)
            self.assertLess(r1.pass_probability, 0.35)
            self.assertGreater(r2.pass_probability, 0.75)

            # Reloading from disk hits updated entry for prob=0.85 without returning stale prob=0.25
            clf2 = JevTrialClassifier(cache_path=cache_file, dry_run=True)
            r2_cached = clf2.classify_trial(row, hint_signal={"prob_calibrated": 0.85}, mode="hybrid")
            self.assertEqual(r2_cached.pass_probability, r2.pass_probability)

    def test_pure_pr_auc_exact_tie_handling(self):
        from murshid804.evaluation import _pure_pr_and_roc_auc

        # All tied scores -> AP must equal base rate (2/4 = 0.5) regardless of order
        ap_const, roc_const = _pure_pr_and_roc_auc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5])
        self.assertAlmostEqual(ap_const, 0.5, places=6)
        self.assertAlmostEqual(roc_const, 0.5, places=6)

        # Partial ties: scores [0.9, 0.5, 0.5, 0.1], labels [1, 0, 1, 0]
        # Threshold 0.9: tp=1, n=1, prec=1.0, d_rec=0.5 -> +0.5
        # Threshold 0.5: tp=2, n=3, prec=2/3, d_rec=0.5 -> +1/3
        # Total AP = 5/6 = 0.833333...
        ap_tie, _ = _pure_pr_and_roc_auc([1, 0, 1, 0], [0.9, 0.5, 0.5, 0.1])
        self.assertAlmostEqual(ap_tie, 5.0 / 6.0, places=6)

    def test_dual_process_reasoning_interface(self):
        from murshid804.reasoning_interface import (
            MurshidReasoningClient,
            TrialDossierStore,
            build_grounded_system_prompt,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ddir = tdir / "data"
            rdir = tdir / "results"
            ddir.mkdir()
            (rdir / "protein_cache").mkdir(parents=True)
            (rdir / "multiscale_cache").mkdir(parents=True)
            (rdir / "multiscale_hybrid" / "phase_III").mkdir(parents=True)
            (rdir / "kev_local" / "phase_III").mkdir(parents=True)

            (ddir / "phase_III_test.csv").write_text(
                "nctid,status,why_stop,label,phase,diseases,icdcodes,drugs,smiless,criteria\n"
                "NCT02488525,terminated,toxicity,0,phase 3,['pulmonary hypertension'],\"[['I27.0']]\",['bosentan'],['CC'],Inclusion: adult\n",
                encoding="utf-8",
            )
            (rdir / "protein_cache" / "phase_III_protein_metadata.json").write_text(
                json.dumps({"NCT02488525": [{"gene_symbol": "EDNRA", "uniprot_id": "P25101", "mechanism_of_action": "Antagonist"}]}),
                encoding="utf-8",
            )
            (rdir / "multiscale_cache" / "phase_III_multiscale.json").write_text(
                json.dumps({"NCT02488525": {"dossier": {"scale4_safety_liability_count": 25, "scale5_genetic_disease_match": 0.76}}}),
                encoding="utf-8",
            )
            (rdir / "multiscale_hybrid" / "phase_III" / "test_hybrid_signals.json").write_text(
                json.dumps({"NCT02488525": {"prob_calibrated": 0.200}}),
                encoding="utf-8",
            )
            (rdir / "kev_local" / "phase_III" / "test_hybrid_decisions.jsonl").write_text(
                json.dumps({"nctid": "NCT02488525", "decision": "FAIL", "primary_risk": "scale4_organ_safety_essentiality"}) + "\n",
                encoding="utf-8",
            )

            store = TrialDossierStore(ddir, rdir, phases=("III",))
            dossier = store.get("NCT02488525")
            self.assertIsNotNone(dossier)
            self.assertEqual(dossier["system1_prediction"]["triage_decision"], "AUTO_FAIL")
            self.assertEqual(len(store.search(query="EDNRA")), 1)

            sys_prompt = build_grounded_system_prompt(dossier)
            self.assertIn("NEVER contradict or alter", sys_prompt)
            self.assertIn("EDNRA", sys_prompt)

            client = MurshidReasoningClient(backend="deterministic")
            out = client.reason(dossier, question="Why is this trial high risk?")
            self.assertEqual(out["backend_used"], "deterministic-grounded")
            self.assertIn("20.0%", out["answer"])
            self.assertIn("EDNRA", out["answer"])
            self.assertIn("`25` Open Targets organ safety liabilities", out["answer"])

    def test_oncology_and_subgroup_stratification(self):
        from murshid804.subgroup_analysis import classify_cancer_subtype, run_comprehensive_subgroup_audit

        self.assertEqual(classify_cancer_subtype("[['C34.9']]", "['non-small cell lung cancer']"), ("Lung / Thoracic", "Solid Tumor"))
        self.assertEqual(classify_cancer_subtype("[['C50.9']]", "['metastatic breast cancer']"), ("Breast", "Solid Tumor"))
        self.assertEqual(classify_cancer_subtype("[['C92.0']]", "['acute myeloid leukemia']"), ("Hematologic (Leukemia/Lymphoma/Myeloma)", "Hematologic"))
        self.assertEqual(classify_cancer_subtype("[['I10']]", "['hypertension']"), ("Non-Oncology", "Non-Oncology"))

        rows = []
        probs = []
        base = []
        pmeta = {}
        mdata = {}
        pcache = {}
        for i in range(24):
            y = 1 if i % 2 == 0 else 0
            is_heme = i < 12
            nid = f"NCT_ONC_{i}"
            rows.append({
                "nctid": nid,
                "label": str(y),
                "icdcodes": "[['C92.0']]" if is_heme else "[['C34.9']]",
                "diseases": "['acute myeloid leukemia']" if is_heme else "['lung cancer']",
                "drugs": "['drugA', 'drugB']" if i % 3 == 0 else "['drugA']",
            })
            probs.append(0.85 if y == 1 else 0.20)
            base.append(0.55 if y == 1 else 0.48)
            if i % 2 == 0:
                pmeta[nid] = [{"gene_symbol": "EGFR"}]
                mdata[nid] = {"dossier": {"scale4_safety_liability_count": 6, "scale5_genetic_disease_match": 0.75}}
            pcache[nid] = {"sponsor_class": "INDUSTRY" if i < 12 else "NIH"}

        audit = run_comprehensive_subgroup_audit(
            rows=rows,
            probs=probs,
            baseline_probs=base,
            protein_meta=pmeta,
            multiscale_data=mdata,
            protocol_cache=pcache,
            min_n=6,
        )
        self.assertEqual(audit["oncology_overall"]["n"], 24)
        self.assertIn("Solid Tumor", audit["oncology_broad_class"])
        self.assertIn("Hematologic", audit["oncology_broad_class"])
        self.assertIn("Lung / Thoracic", audit["oncology_subtypes"])
        self.assertIn("Industry Sponsor", audit["sponsor_oncology"])
        self.assertGreater(audit["oncology_broad_class"]["Solid Tumor"]["roc_auc"], 0.95)

    def test_cold_start_dca_and_protocol_audit(self):
        from murshid804.subgroup_analysis import (
            compute_decision_curve,
            extract_protocol_design_groups,
            run_cold_start_and_protocol_audit,
        )

        # Exact Vickers-Elkin Net Benefit math check at pt = 0.5 (odds = 1.0)
        # 4 trials: TP=2, FP=0 -> NB_model = 2/4 - 0 = 0.50; prev=0.5 -> NB_all = 0.5 - 0.5*1 = 0.0
        dca = compute_decision_curve([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], thresholds=[0.50])
        self.assertEqual(len(dca), 1)
        self.assertAlmostEqual(dca[0]["net_benefit_model"], 0.50, places=5)
        self.assertAlmostEqual(dca[0]["net_benefit_all"], 0.0, places=5)
        self.assertAlmostEqual(dca[0]["net_futile_avoided_per_100"], 50.0, places=2)

        # Protocol design classification
        g_rct = extract_protocol_design_groups({
            "allocation": "RANDOMIZED",
            "masking": "DOUBLE",
            "has_control_arm": True,
            "num_countries": 5,
        })
        self.assertEqual(g_rct["allocation"], "Randomized (RCT)")
        self.assertEqual(g_rct["masking"], "Blinded (Single–Quadruple)")
        self.assertEqual(g_rct["control_arm"], "Controlled Arm")
        self.assertEqual(g_rct["geography"], "Multinational (>=2 countries)")

        # Cold-start + within-protocol audit
        rows, probs, base = [], [], []
        pmeta, pcache = {}, {}
        for i in range(20):
            y = 1 if i % 2 == 0 else 0
            nid = f"NCT_CS_{i}"
            is_unseen = i < 10
            rows.append({
                "nctid": nid,
                "label": str(y),
                "smiless": "['NOVEL_SMILES']" if is_unseen else "['SEEN_SMILES']",
            })
            probs.append(0.85 if y == 1 else 0.15)
            base.append(0.55 if y == 1 else 0.48)
            pmeta[nid] = [{"uniprot_id": "P_NEW" if is_unseen else "P_OLD"}]
            pcache[nid] = {
                "allocation": "RANDOMIZED" if i < 10 else "NON_RANDOMIZED",
                "masking": "DOUBLE" if i < 10 else "NONE",
                "has_control_arm": i < 10,
                "num_countries": 4 if i < 10 else 1,
            }

        res = run_cold_start_and_protocol_audit(
            rows=rows,
            probs=probs,
            seen_smiles={"SEEN_SMILES"},
            seen_targets={"P_OLD"},
            protein_meta=pmeta,
            protocol_cache=pcache,
            baseline_probs=base,
            min_n=6,
        )
        self.assertIn("Strictly Unseen Drug (0 SMILES overlap)", res["drug_novelty"])
        self.assertIn("Strictly Unseen Target (0 UniProt overlap)", res["target_novelty"])
        self.assertIn("Randomized (RCT)", res["protocol_allocation"])
        self.assertIn("Open-Label", res["protocol_masking"])
        self.assertGreater(res["drug_novelty"]["Strictly Unseen Drug (0 SMILES overlap)"]["roc_auc"], 0.95)

    def test_protocol_immutable_mode_and_omit_nctid(self):
        from murshid804.jev_classifier import build_trial_state, compute_state_hash
        from murshid804.protocol_enrichment import (
            PROTOCOL_FEATURE_NAMES,
            TIME_DEPENDENT_PROTOCOL_FEATURES,
            build_prestart_protocol_text,
            extract_protocol_feature_vector,
        )

        rec = {
            "nctid": "NCT99999999",
            "title": "Phase II Trial of Drug X",
            "allocation": "RANDOMIZED",
            "masking": "DOUBLE",
            "intervention_model": "PARALLEL",
            "primary_purpose": "TREATMENT",
            "has_control_arm": True,
            "num_arms": 3,
            "sponsor_class": "INDUSTRY",
            "lead_sponsor": "Acme Bio",
            "has_dmc": True,
            "num_primary_outcomes": 1,
            "num_secondary_outcomes": 5,
            "healthy_volunteers": False,
            "min_age_years": 18.0,
            "max_age_years": 75.0,
            "num_locations": 42,
            "num_countries": 9,
            "primary_outcomes_text": "Overall Survival",
            "brief_summary": "Updated summary after protocol amendment.",
        }
        full_txt = build_prestart_protocol_text(rec, strict_immutable_only=False)
        imm_txt = build_prestart_protocol_text(rec, strict_immutable_only=True)
        self.assertIn("sites=42", full_txt)
        self.assertIn("Summary:", full_txt)
        self.assertNotIn("sites=42", imm_txt)
        self.assertNotIn("arms=3", imm_txt)
        self.assertNotIn("Summary:", imm_txt)
        self.assertIn("Title: Phase II Trial of Drug X", imm_txt)
        self.assertIn("randomized", imm_txt)

        vec_imm = extract_protocol_feature_vector("NCT99999999", {"NCT99999999": rec}, {}, strict_immutable_only=True)
        for name, val in zip(PROTOCOL_FEATURE_NAMES, vec_imm):
            if name in TIME_DEPENDENT_PROTOCOL_FEATURES:
                self.assertEqual(val, 0.0, f"Mutable feature {name} was not zeroed in immutable mode")
        self.assertEqual(vec_imm[0], 1.0)  # s5p_is_randomized preserved

        row = {"nctid": "NCT99999999", "phase": "II", "diseases": "['cancer']", "icdcodes": "[['C34']]", "drugs": "['drugX']", "criteria": "Adult"}
        st_with = build_trial_state(row, omit_nctid=False)
        st_without = build_trial_state(row, omit_nctid=True)
        self.assertIn("nctid", st_with)
        self.assertNotIn("nctid", st_without)
        self.assertNotEqual(compute_state_hash(st_with), compute_state_hash(st_without))


class TestExp6AndExp7Helpers(unittest.TestCase):
    def test_stop_reason_tagging_json_rules_and_kappa(self):
        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from exp6_stop_reason_tagging import (
            classify_stop_reason_rules,
            compute_cohens_kappa,
            parse_llm_json,
        )

        # Qwen3 <think> block stripping + JSON extraction
        lbl, rat = parse_llm_json('<think>Checking toxicity cue...</think>\n{"label": "toxicity_safety", "rationale": "Stopped for grade 4 hepatotoxicity"}')
        self.assertEqual(lbl, "toxicity_safety")
        self.assertIn("hepatotoxicity", rat)

        self.assertEqual(classify_stop_reason_rules("Terminated due to poor accrual")[0], "operational_accrual")
        self.assertEqual(classify_stop_reason_rules("Interim analysis showed lack of efficacy")[0], "efficacy_futility")
        self.assertEqual(classify_stop_reason_rules("Unacceptable toxicity and adverse events")[0], "toxicity_safety")
        self.assertEqual(classify_stop_reason_rules("Other")[0], "ambiguous")

        # Exact Cohen's kappa check
        self.assertAlmostEqual(
            compute_cohens_kappa(
                ["toxicity_safety", "efficacy_futility", "operational_accrual", "ambiguous"],
                ["toxicity_safety", "efficacy_futility", "operational_accrual", "ambiguous"],
            ),
            1.0,
            places=6,
        )

    def test_borderline_pair_stats(self):
        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from exp7_borderline_system12_audit import pair_stats

        labels = {"P1": 1, "P2": 1, "N1": 0, "N2": 0}
        hyb = {"P1": 0.4, "P2": 0.6, "N1": 0.5, "N2": 0.3}
        stk = {"P1": 0.7, "P2": 0.4, "N1": 0.5, "N2": 0.3}
        # Pairs: (P1,N1): hyb wrong->stk right (corr); (P1,N2): ok->ok; (P2,N1): right->wrong (rev); (P2,N2): ok->ok
        tot, corr, rev, auc = pair_stats(["P1", "P2", "N1", "N2"], labels, hyb, stk)
        self.assertEqual(tot, 4)
        self.assertEqual(corr, 1)
        self.assertEqual(rev, 1)
        self.assertAlmostEqual(auc, 0.75, places=6)


class TestExp8AndExp9LeakageAudit(unittest.TestCase):
    def test_deidentified_dossier_config_e_and_target_masking(self):
        from murshid804.jev_classifier import build_trial_state, compute_state_hash, deidentify_text
        from murshid804.protocol_enrichment import build_prestart_protocol_text

        rec = {
            "nctid": "NCT02488525",
            "title": "KEYNOTE-024 Study of Pembrolizumab in NSCLC",
            "allocation": "RANDOMIZED",
            "masking": "DOUBLE",
            "intervention_model": "PARALLEL",
            "sponsor_class": "INDUSTRY",
            "lead_sponsor": "Merck Sharp & Dohme",
            "num_arms": 2,
            "num_locations": 142,
            "primary_outcomes_text": "Overall Survival with Pembrolizumab vs Chemotherapy",
            "brief_summary": "A pivotal study evaluating pembrolizumab sponsored by Merck Sharp & Dohme.",
        }
        proto_deid = build_prestart_protocol_text(rec, strict_immutable_only=True, deidentify=True)
        self.assertNotIn("KEYNOTE-024", proto_deid)
        self.assertNotIn("Title:", proto_deid)
        self.assertNotIn("Summary:", proto_deid)
        self.assertNotIn("sites=142", proto_deid)
        self.assertIn("randomized", proto_deid)
        self.assertIn("sponsor=industry", proto_deid)

        row = {
            "nctid": "NCT02488525",
            "phase": "phase 3",
            "diseases": "['non-small cell lung cancer']",
            "icdcodes": "[['C34.9']]",
            "drugs": "['pembrolizumab', 'carboplatin']",
            "criteria": "Patients enrolled in NCT02488525 receiving Pembrolizumab + Carboplatin from Merck Sharp & Dohme targeting PDCD1.",
        }
        pmeta = [
            {
                "uniprot_id": "Q15116",
                "gene_symbol": "PDCD1",
                "protein_name": "Programmed cell death protein 1",
                "mechanism_of_action": "Inhibitor",
            }
        ]

        st_full = build_trial_state(row, protein_meta=pmeta, protocol_text=proto_deid, omit_nctid=False, deidentify=False)
        st_e1 = build_trial_state(
            row,
            protein_meta=pmeta,
            protocol_text=proto_deid,
            deidentify=True,
            mask_targets=False,
            sponsor_name=rec["lead_sponsor"],
        )
        st_e2 = build_trial_state(
            row,
            protein_meta=pmeta,
            protocol_text=proto_deid,
            deidentify=True,
            mask_targets=True,
            sponsor_name=rec["lead_sponsor"],
        )

        # Config E1 strips NCT ID, drugs, sponsor, title/summary from all fields
        e1_blob = json.dumps(st_e1)
        self.assertNotIn("nctid", st_e1)
        self.assertNotIn("NCT02488525", e1_blob)
        self.assertNotIn("pembrolizumab", e1_blob.lower())
        self.assertNotIn("carboplatin", e1_blob.lower())
        self.assertNotIn("merck sharp", e1_blob.lower())
        self.assertIn("[DRUG_1]", st_e1["drugs"])
        self.assertIn("[DRUG_2]", st_e1["drugs"])
        self.assertIn("[TRIAL_ID]", st_e1["scale5_eligibility_criteria"])
        self.assertIn("[SPONSOR]", st_e1["scale5_eligibility_criteria"])
        self.assertIn("PDCD1", e1_blob)  # targets still preserved in E1

        # Config E2 additionally masks target identifiers while keeping MOA
        e2_blob = json.dumps(st_e2)
        self.assertNotIn("Q15116", e2_blob)
        self.assertNotIn("PDCD1", e2_blob)
        self.assertIn("[TARGET_1]", e2_blob)
        self.assertIn("Inhibitor", e2_blob)

        # Distinct SHA-256 hashes guarantee zero cache collision with Configs A-D
        self.assertEqual(len({compute_state_hash(st_full), compute_state_hash(st_e1), compute_state_hash(st_e2)}), 3)
        self.assertEqual(deidentify_text("Trial NCT12345678 uses DrugAlpha", drugs=["DrugAlpha"]), "Trial [TRIAL_ID] uses [DRUG_1]")

    def test_exp9_strict_post_cutoff_date_audit(self):
        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from exp9_post_cutoff_2026_eval import normalize_ctgov_date, passes_strict_post_cutoff

        self.assertEqual(normalize_ctgov_date("2026-04"), "2026-04-01")
        self.assertEqual(normalize_ctgov_date("2026-04-15"), "2026-04-15")

        # Strictly post-cutoff completed p-value readout -> PASS
        ok, tag = passes_strict_post_cutoff(
            {"primary_completion_date": "2026-05-01", "results_first_post_date": "2026-08-12"},
            "ctgov_primary_efficacy_pvalue_significant:0.002",
            cutoff_date="2026-03-01",
            allow_results_post_only=False,
        )
        self.assertTrue(ok)
        self.assertEqual(tag, "strict_comp_and_results_post_cutoff")

        # Results posted before Qwen3.5-4B release -> REJECT
        ok, _ = passes_strict_post_cutoff(
            {"primary_completion_date": "2025-11-01", "results_first_post_date": "2026-02-10"},
            "ctgov_primary_efficacy_pvalue_significant:0.002",
            cutoff_date="2026-03-01",
            allow_results_post_only=True,
        )
        self.assertFalse(ok)

        # Primary completion before cutoff, results posted after cutoff -> strict rejects, post-only allows
        d_mixed = {"primary_completion_date": "2025-10-01", "results_first_post_date": "2026-06-01"}
        self.assertFalse(passes_strict_post_cutoff(d_mixed, "ctgov_primary_efficacy_pvalue_nonsignificant:0.41", "2026-03-01", False)[0])
        self.assertTrue(passes_strict_post_cutoff(d_mixed, "ctgov_primary_efficacy_pvalue_nonsignificant:0.41", "2026-03-01", True)[0])

        # Strictly post-cutoff stopped trial -> PASS; pre-cutoff stop -> REJECT
        self.assertTrue(
            passes_strict_post_cutoff(
                {"primary_completion_date": "2026-04-20", "last_update_post_date": "2026-05-02"},
                "why_stopped_efficacy_or_safety_failure",
                cutoff_date="2026-03-01",
            )[0]
        )
        self.assertFalse(
            passes_strict_post_cutoff(
                {"primary_completion_date": "2026-01-15", "last_update_post_date": "2026-04-01"},
                "why_stopped_efficacy_or_safety_failure",
                cutoff_date="2026-03-01",
            )[0]
        )

        # Tier-2 LLM reason must always be rejected
        self.assertFalse(
            passes_strict_post_cutoff(
                {"primary_completion_date": "2026-06-01", "results_first_post_date": "2026-07-01"},
                "kev_adjudicated_pass:conf=0.91",
                cutoff_date="2026-03-01",
            )[0]
        )


if __name__ == "__main__":
    unittest.main()
