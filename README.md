# Banking Credit Risk Modelling & Agentic Banking Intelligence Platform

An end-to-end banking analytics and AI engineering platform combining credit risk modelling, portfolio segmentation, explainable machine learning, governed business intelligence, policy-grounded retrieval, and controlled agentic workflows.

This project demonstrates how traditional banking analytics and modern AI systems can work together within a structured, auditable architecture — where machine learning estimates risk, analytical services perform exact calculations, retrieval provides supporting policy context, and AI agents coordinate validated operations.

**This is not a chatbot project.** It is an integrated banking intelligence platform designed around analytical accuracy, data governance, traceability, and controlled AI execution.

---

## 1. Project Overview

Financial institutions work with multiple types of information:

- Historical customer and repayment data.
- Credit risk indicators and behavioural patterns.
- Portfolio-level performance metrics.
- Business definitions and governed KPIs.
- Internal policies and operational documentation.
- Analytical models and decision-support systems.

These information sources often operate in separate systems. This project explores an integrated architecture that brings them together.

The platform combines:

1. **Credit Risk Modelling** — estimates customer default risk using supervised machine learning.
2. **Model Explainability** — identifies the features contributing to model predictions.
3. **Portfolio Analytics** — segments customers into behavioural and credit-related groups.
4. **Business Intelligence** — exposes governed KPIs and portfolio measures through a Power BI semantic model.
5. **Policy Intelligence** — retrieves relevant banking-policy information through a grounded RAG architecture.
6. **Agentic Orchestration** — coordinates validated analytical tools and retrieval workflows.
7. **Backend and Governance** — provides APIs, database integration, validation, auditability, and controlled execution.
8. **Evaluation Framework** — tests analytical correctness, retrieval quality, agent behaviour, and regression performance.

The objective is to demonstrate a practical architecture in which AI assists analytical workflows without replacing deterministic calculations or human decision-making.

---

## 2. Platform Capabilities

### A. Credit Risk Modelling

A supervised machine learning pipeline built using the UCI Default of Credit Card Clients dataset.

Key capabilities:

- Data integrity validation.
- Leakage-aware preprocessing.
- Feature engineering.
- Group-aware train, validation and test partitioning.
- Class imbalance analysis and handling.
- Model comparison and selection.
- Hyperparameter optimisation.
- Frozen model evaluation.
- Probability-based risk scoring.
- Classification performance analysis.

**Selected model:** HistGradientBoostingClassifier.

**Held-out test results:**

| Metric | Result |
|---|---:|
| Average Precision | 0.5856 |
| ROC-AUC | 0.7950 |
| Brier Score | 0.1309 |
| Expected Calibration Error | 0.0141 |
| Precision at frozen threshold 0.29 | 0.5539 |
| Recall at frozen threshold 0.29 | 0.5611 |
| F1-score at frozen threshold 0.29 | 0.5575 |
| Accuracy | 0.8029 |

The final model and decision threshold were frozen before the held-out test evaluation. Test results were not used for model selection or threshold optimisation.

These metrics describe performance on the historical dataset, not expected performance in a live banking environment.

### B. Explainable AI — SHAP

The platform incorporates model explainability to understand the factors influencing default-risk predictions.

Capabilities include:

- Global feature importance.
- Local prediction explanations.
- SHAP value analysis.
- Feature contribution analysis.
- Model-output consistency checks.
- Feature-ranking consistency analysis.
- Explainability visualisations.

Top global features identified during the completed SHAP analysis:

1. Average repayment delay.
2. Maximum repayment delay.
3. Recent repayment status (`PAY_0`).
4. Average credit utilisation.
5. Credit limit (`LIMIT_BAL`).

SHAP values describe model associations and contributions. They do not establish causal relationships.

### C. Portfolio Analytics & Customer Segmentation

The platform incorporates rule-based portfolio segmentation using defined customer repayment and credit-behaviour characteristics.

The segmentation framework uses five inputs:

- Maximum repayment delay.
- Average credit utilisation.
- Average monthly payment-to-bill ratio.
- Number of months with negative bill amounts.
- Credit limit.

The six-segment framework applies ordered, deterministic rules with explicit precedence and fallback handling.

Capabilities include:

- Behavioural segment assignment.
- Segment population analysis.
- Segment distribution and concentration.
- Credit-limit profiling.
- Repayment-behaviour profiling.
- Utilisation analysis.
- Descriptive default-rate analysis.
- Segment-level risk-score analysis.

Segmentation rules are kept separate from target-based descriptive analysis. Customer identifiers, group identifiers and default labels are not used as Stage A segmentation inputs.

The 0.80 utilisation threshold used in the segmentation framework is a descriptive heuristic, not a regulatory or validated credit-risk threshold.

### D. Business Intelligence & Governed Metrics

The business intelligence layer provides a structured analytical view of credit risk and portfolio performance.

The Power BI semantic model is designed to expose consistent business definitions and measures rather than relying on language models to calculate financial metrics.

Capabilities include:

- Governed KPI definitions.
- DAX-based calculations.
- Portfolio-level summaries.
- Segment-level comparisons.
- Default-rate analysis.
- Credit-limit and repayment analysis.
- Risk distribution reporting.
- Reconciliation and validation checks.
- Interactive portfolio dashboards.

The architecture separates exact analytical calculations from natural-language interpretation.

### E. Banking Policy Intelligence — RAG

The policy intelligence layer provides grounded access to banking-policy and reference documents.

Its purpose is to retrieve relevant information and provide supporting context for analytical workflows.

Core capabilities:

- Document ingestion and processing.
- Text extraction and chunking.
- Embedding generation.
- Vector-based retrieval.
- Context-grounded responses.
- Source references and citation support.
- Retrieval evaluation.
- Separation of retrieved policy context from computed financial results.

RAG is used for contextual information retrieval, not as a replacement for SQL, DAX or deterministic financial calculations.

### F. Agentic Banking Intelligence

The agentic layer coordinates analytical workflows through controlled tools rather than relying on unrestricted LLM-generated answers.

The system can conceptually route a request to the appropriate operation:

- Credit-risk analysis.
- Portfolio segmentation.
- KPI retrieval.
- SQL-based analytical queries.
- Policy-document retrieval.
- Model explanation.
- Structured reporting.

The architecture follows a tool-mediated execution pattern:

1. Receive a structured analytical request.
2. Identify the appropriate operation.
3. Select from an approved set of tools.
4. Validate tool arguments.
5. Execute deterministic calculations or retrieval.
6. Validate returned data.
7. Produce a grounded response with supporting evidence.
8. Record execution and audit information.

The language model coordinates operations. It does not independently invent financial calculations, execute unrestricted SQL, or make autonomous credit approval decisions.

### G. Backend, APIs & Governance

The backend provides the integration layer between data, models, analytical services and agent orchestration.

Designed capabilities include:

- FastAPI-based service architecture.
- PostgreSQL integration.
- Structured request and response validation.
- Pydantic-based tool schemas.
- Parameterised database queries.
- Read-only analytical access.
- Authentication and role-based access controls.
- Controlled execution boundaries.
- Audit logging.
- Error handling.
- API-level validation.
- Regression testing.

The architecture prioritises predictable execution, traceability and separation of responsibilities.

### H. Evaluation & Quality Assurance

The platform includes an evaluation approach that goes beyond checking whether an LLM generates a plausible answer.

Evaluation areas include:

| Area | Evaluation focus |
|---|---|
| Machine learning | Held-out predictive performance |
| Explainability | SHAP consistency and feature attribution |
| Segmentation | Rule correctness and population reconciliation |
| Business intelligence | KPI and DAX calculation accuracy |
| RAG | Retrieval relevance and source grounding |
| Agent execution | Tool selection and argument validation |
| SQL | Query safety and result correctness |
| Backend | API validation and error handling |
| Regression | Repeatability and prevention of previously fixed failures |

Golden questions and expected outputs can be used to evaluate analytical consistency across releases.

---

## 3. System Architecture

The platform follows a layered architecture.

```mermaid
flowchart TB
    U["Analyst / Business User"] --> API["FastAPI Application"]
    API --> AUTH["Authentication & Access Control"]
    AUTH --> AGENT["Agent Orchestration Layer"]

    AGENT --> ROUTER["Intent & Tool Routing"]

    ROUTER --> ML["Credit Risk ML Service"]
    ROUTER --> BI["Governed Analytics / DAX"]
    ROUTER --> SQL["Validated SQL Tools"]
    ROUTER --> RAG["Banking Policy RAG"]

    ML --> MODEL["Frozen HistGradientBoosting Model"]
    ML --> SHAP["SHAP Explainability"]

    BI --> SEM["Power BI Semantic Model"]
    SQL --> DB["PostgreSQL / Analytical Data"]
    RAG --> VDB["Vector Database / Document Index"]

    MODEL --> RESULT["Validated Results"]
    SHAP --> RESULT
    SEM --> RESULT
    DB --> RESULT
    VDB --> RESULT

    RESULT --> AUDIT["Validation & Audit Layer"]
    AUDIT --> RESPONSE["Grounded Analytical Response"]
    AUDIT --> LOG["Execution Logs & Evaluation"]
```

### Architectural principles

- Deterministic calculations remain in analytical services.
- The model is responsible for risk estimation, not business-policy interpretation.
- RAG provides contextual evidence, not numerical truth.
- SQL access is validated and controlled.
- Business metrics have governed definitions.
- Agent execution is bounded and auditable.
- Important decisions remain subject to human review.

---

## 4. Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python, SQL |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, HistGradientBoosting |
| Explainable AI | SHAP |
| Agent orchestration | LangChain, LangGraph |
| LLM integration | Configurable LLM provider |
| Retrieval | RAG, embeddings, vector database |
| Backend | FastAPI, Pydantic |
| Database | PostgreSQL |
| Business intelligence | Power BI, DAX |
| Validation | Pytest, automated regression checks |
| Engineering | Git, Docker |

*The technology list should be reconciled with the final dependency files and actual implementations before publication.*

---

## 5. Dataset & Methodology

### Dataset

**UCI Default of Credit Card Clients**

Source: [UCI Machine Learning Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

DOI: https://doi.org/10.24432/C55S3H

Licence: CC BY 4.0.

Dataset characteristics:

- 30,000 historical credit-card clients.
- 23 original explanatory variables.
- Historical Taiwan credit-card information.
- Target variable representing next-month default payment.

### Data partitioning

| Partition | Records |
|---|---:|
| Training | 20,989 |
| Validation | 4,500 |
| Test | 4,511 |
| Total | 30,000 |

The project uses group-aware stratified partitioning based on feature-profile hashes to reduce profile overlap across partitions.

Preprocessing is fitted using training data, with the validation and test partitions kept separate for their respective evaluation purposes.

### Methodological safeguards

- Original source data preserved.
- Feature engineering documented.
- Leakage-aware preprocessing.
- Group-aware data splitting.
- Frozen model and threshold before test evaluation.
- Held-out test evaluation performed separately.
- Explainability analysis kept distinct from causal inference.
- Portfolio segmentation kept distinct from predictive modelling.

---

## 6. Project Development Phases

The project was developed through twelve structured phases.

| Phase | Description |
|---|---|
| 1 | Dataset acquisition, inspection and integrity |
| 2 | Data preparation, feature engineering and exploratory analysis |
| 3 | Baseline modelling and model comparison |
| 4 | Hyperparameter optimisation and model selection |
| 5 | Final model evaluation and frozen test assessment |
| 6 | SHAP-based model explainability |
| 7 | Portfolio analytics and customer segmentation |
| 8 | Power BI semantic model and DAX measures |
| 9 | Banking policy retrieval and RAG |
| 10 | Agent orchestration and validated analytical tools |
| 11 | FastAPI, PostgreSQL, security, audit and observability |
| 12 | Golden-question evaluation and end-to-end integration |

Each phase has its own implementation artefacts, documentation and validation requirements.

---

## 7. Key Design Decisions

### Why use an LLM agent instead of a conventional chatbot?

A conventional chatbot primarily generates conversational responses. This platform is designed to coordinate real analytical operations.

The agent selects validated tools, obtains structured results and combines them with retrieved evidence. Numerical calculations remain within deterministic services.

### Why combine ML, BI and RAG?

Each technology solves a different problem:

- **Machine learning:** Estimates the probability of default.
- **SHAP:** Explains model contributions.
- **SQL:** Retrieves and aggregates structured data.
- **Power BI and DAX:** Define and calculate governed business metrics.
- **RAG:** Retrieves relevant policy and reference information.
- **Agent orchestration:** Coordinates these capabilities.

Combining them creates a more controlled analytical workflow than relying on a single LLM.

### Why separate model predictions from credit decisions?

A predicted risk score is not an approval or rejection decision.

Credit decisions require additional information, validated policy, institutional governance, compliance and human oversight. This project is a decision-support demonstration, not an autonomous credit approval system.

---

## 8. Repository Structure

The repository is organised around separate phases and reusable platform components.

The following is the intended logical structure; update individual paths to match the actual repository.

```text
credit-risk-agentic-banking/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── notebooks/
│
├── scripts/
│
├── models/
│
├── reports/
│   ├── phase1/
│   ├── phase2/
│   ├── phase3/
│   ├── phase4/
│   ├── phase5/
│   ├── phase6/
│   └── phase7/
│
├── phase7/
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── explainability/
│   ├── segmentation/
│   ├── analytics/
│   ├── rag/
│   ├── agents/
│   ├── tools/
│   ├── api/
│   ├── database/
│   ├── security/
│   └── evaluation/
│
├── dashboards/
│
├── tests/
│
├── docs/
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 9. Running the Project

The following is a general setup outline. Adapt commands to the actual entry points and configuration files in the repository.

### Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd credit-risk-agentic-banking
```

### Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure environment variables

Create a local `.env` file using the project's environment template.

Typical configuration categories include:

- Database connection.
- LLM provider credentials.
- Embedding provider configuration.
- Vector database configuration.
- Application secret.
- Authentication settings.

Never commit API keys, passwords, database credentials or production secrets.

### Start the application

Use the actual backend entry point and deployment instructions defined in the repository.

For example, if the application entry point is `src.api.main:app`:

```bash
uvicorn src.api.main:app --reload
```

### Run tests

```bash
pytest -q
```

Do not assume the example commands work until they have been verified against the repository.

---

## 10. Security, Governance & Limitations

This is an engineering and research portfolio project, not a production banking deployment.

Important limitations:

- The dataset contains historical Taiwan credit-card records, not UAE banking customers.
- The model has not been validated on a live financial institution's portfolio.
- Segmentation thresholds are analytical heuristics, not regulatory requirements.
- Model explanations describe model behaviour, not causal relationships.
- RAG answers depend on the quality, completeness and version of the indexed documents.
- Agentic workflows require access control, monitoring and human oversight.
- No autonomous credit approval or rejection is intended.
- Production deployment would require institutional validation, security review, regulatory assessment, model-risk governance and operational controls.

The project demonstrates architecture and engineering practices; it does not claim regulatory approval or production readiness for a real bank.

---

## 11. Future Extensions

Potential future extensions include:

- Validation against additional regional credit datasets.
- Model monitoring and drift detection.
- Champion–challenger model evaluation.
- Enhanced portfolio stress testing.
- More advanced retrieval evaluation.
- Role-specific analytical access.
- Integration with governed enterprise data platforms.
- Additional explainability and fairness assessments.
- Cloud deployment and operational monitoring.

These are extensions, not claims about existing implementation.

---

## 12. Project Objective

The central objective is to demonstrate how machine learning, data analytics, business intelligence and agentic AI can be integrated into a controlled banking intelligence architecture.

Rather than building another conversational interface, this project focuses on the systems behind analytical decision support:

- Reliable data preparation.
- Reproducible machine learning.
- Explainable risk estimation.
- Structured portfolio analysis.
- Governed business metrics.
- Grounded policy retrieval.
- Validated tool execution.
- Auditable AI workflows.

**The guiding principle is simple: let AI coordinate the work, let validated systems perform the calculations, and keep important financial decisions explainable and accountable.**

---

## References

- [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [LangGraph Documentation](https://docs.langchain.com/oss/python/langgraph/overview)
- [Microsoft Power BI Documentation](https://learn.microsoft.com/power-bi/)
- [PostgreSQL Documentation](https://www.postgresql.org/docs/)
