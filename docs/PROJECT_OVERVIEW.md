# PROJECT_OVERVIEW.md

**Project:** Banking Credit Risk Modelling and Agentic Banking Intelligence System  
**Location:** `D:\credit-risk-agentic-banking` (CPU laptop) → transfer package for GPU laptop  
**Status:** Phases 1–2 complete; Phase 3 (initial model training) next  

---

## 1. Project objective and portfolio purpose

This is an end-to-end banking credit risk modelling project built around the UCI
"Default of Credit Card Clients" dataset. The system aims to:

- Predict the probability that a credit-card customer will default on their next
  month's payment (binary classification: default = 1, non-default = 0).
- Support credit-risk analysts with explainable, validated model outputs.
- Demonstrate a full ML lifecycle: data audit, preparation, model comparison,
  hyperparameter tuning, evaluation, SHAP explainability, portfolio analytics,
  dashboarding, policy RAG, an agentic interface, and production-grade API
  infrastructure.

The portfolio purpose is to demonstrate practical, production-aware machine
learning for credit risk, including data quality handling, leakage prevention,
class-imbalance management, explainability, and observability.

---

## 2. Target roles and intended demonstration of skills

| Role | What they see / use | Skills demonstrated |
|---|---|---|
| Credit-risk analyst | Risk scores, default probabilities, SHAP explanations, portfolio segmentation | Model explainability, risk segmentation, business metrics |
| Data scientist / ML engineer | Preprocessing pipeline, model comparison, hyperparameter tuning, validation protocol | Leakage-aware CV, class imbalance, algorithm selection |
| Banking policy officer | Policy RAG lookup, governed explanations | RAG, retrieval, policy grounding |
| Product / engineering | FastAPI service, PostgreSQL store, audit logs, observability | API design, security, auditability |
| Stakeholder / reviewer | Power BI dashboard, DAX metrics | Visual analytics, dashboarding |

---

## 3. Overall system architecture (planned, 12 phases)

```
Phase 1  Dataset audit            docs/ + reports/          [DONE]
Phase 2  Data preparation + EDA   data/processed/, scripts/ [DONE]
Phase 3  Initial model comparison (next)
Phase 4  Hyperparameter tuning
Phase 5  Final model evaluation
Phase 6  SHAP explainability
Phase 7  Portfolio analytics & segmentation
Phase 8  Power BI dashboard + DAX
Phase 9  Banking policy RAG
Phase 10 LangGraph agent + validated tools
Phase 11 FastAPI, PostgreSQL, security, audit logs, observability
Phase 12 Golden-dataset evaluation + final application integration
```

Data flows: raw ZIP → extracted `.xls` → preprocessed train/validation partitions → model training (Phase 3+) → evaluation → explainability → analytics → dashboard → agent → API.

All modelling will run on the separate RTX 4060 GPU laptop (Phase 3+). This CPU laptop hosts Phases 1–2 and the transfer package only.

---

## 4. Real data versus synthetic data

- **Real data:** UCI Default of Credit Card Clients (Taiwan, 2005), 30,000 records,
  25 columns, binary default target. Source: UCI Machine Learning Repository, ID 350,
  DOI 10.24432/C55S3H, CC BY 4.0 license.
- **Synthetic data:** NONE created, and none is planned. All modelling uses the real
  UCI dataset only. No synthetic banking data will be generated at any phase.

---

## 5. Important limitations (read before use)

1. **Dataset provenance:** UCI Taiwan credit-card clients, historical data from
   April–October 2005. This is **not** UAE bank customer data and is **not**
   representative of any modern regional portfolio.
2. **Demonstration system only:** This is an analyst-support demonstration, **not**
   an autonomous loan approval system. No lending decisions should be automated from
   these models without independent validation, regulatory review, and human oversight.
3. **Temporal limitation:** Features and outcome are from 2005. Credit behaviour,
   products, and regulations have changed since then.
4. **Class imbalance:** Default rate is ~22%; accuracy alone is misleading.
5. **No absolute dates:** The dataset uses relative months only; a true time-based
   split is not possible without assuming record ordering.
6. **Undocumented category codes:** `EDUCATION` codes 0/5/6, `MARRIAGE` code 0, and
   `PAY_*` codes −2/0 are not defined in the official UCI documentation. They are
   preserved as separate categories (not mapped) per approved decisions.
7. **Label noise:** 21 feature-profile groups have identical features but different
   default labels. Perfect separation is impossible for those rows.

---

## 6. Deliverables included in this transfer

- Prepared train/validation datasets + fitted transformers + feature lists
- Reproducible preprocessing and EDA scripts
- Complete documentation (Phase 1 audit, Phase 2 preparation, EDA, feature dictionary,
  project overview, progress/phases, Phase 3 execution guide, GPU setup, transfer README)
- Partition verification report confirming leakage-safe grouping
- Transfer manifest with file checksums
