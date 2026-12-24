# Third-Party Licenses, Data Terms & Attribution Notices

Original code, scripts, tests, and documentation in **Murshid804** (`src/`, `scripts/`, `tests/`, `docs/`) are released under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)).

All third-party code, pretrained model weights, and biomedical datasets remain governed strictly by their respective upstream licenses and usage agreements:

## 1. Trial Outcome Prediction (TOP) Benchmark & HINT (`vendor/hint/`)
- **Source:** Fu et al., *HINT: Hierarchical interaction network for clinical-trial-outcome predictions*, *Patterns* 3(4):100445 (2022); upstream repository [`futianfan/clinical-trial-outcome-prediction`](https://github.com/futianfan/clinical-trial-outcome-prediction).
- **Terms:** **Non-Commercial Use Only** (see [`vendor/hint/data/README.md`](vendor/hint/data/README.md)). Non-Commercial Use is defined by the upstream providers as academic research or non-profit educational use that is not-for-profit, not conducted or funded by an entity acquiring commercial rights, and not intended to produce works for commercial use.
- **Important:** Files under `vendor/hint/` and any TOP-derived outputs are **excluded** from the Apache-2.0 license grant in `LICENSE`. Commercial users must obtain independent authorization from the upstream data providers. No raw commercial outcome records are redistributed by Murshid804.

## 2. Public Clinical & Biomedical Knowledge Bases
All analyses use exclusively public, trial-level metadata and open reference databases (zero individual-level participant data or protected health information):
- **ClinicalTrials.gov API v2 & NCBI PubMed:** U.S. National Library of Medicine public trial-level registry records and literature abstracts, subject to ClinicalTrials.gov and NCBI Terms and Conditions.
- **Open Targets Platform:** Dedicated to the public domain under **CC0 1.0** (`https://platform-docs.opentargets.org/licence`).
- **gnomAD:** Released under **CC0 1.0** / public domain summary constraint metrics.
- **Reactome Pathway Knowledgebase:** **CC BY 4.0**.
- **STRING Database:** **CC BY 4.0**.
- **UniProtKB:** **CC BY 4.0**.
- **ChEMBL:** **CC BY-SA 3.0**.

## 3. Open-Source Pretrained Models
- **ESM-2 (`facebook/esm2_t12_35M_UR50D`):** MIT License (Meta AI).
- **PubMedBERT (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`):** MIT License (Microsoft Research).
- **Kev-4B / Qwen3.5-4B (`jaredpalmer/kev`):** Apache License 2.0.
