# InvestigationSLM v3 — Investigation Agent

**Agentic SOC v3 | Agent #4: Security Incident Investigation**

Custom 47.1M parameter Small Language Model with 6 multi-task heads for automated incident type classification, cyber kill chain phase detection, blast radius mapping, containment urgency scoring, and evidence clustering from forensic telemetry.

## Architecture

```
InvestigationAgent (Orchestrator)
├── EvidenceIngestion         → Ingest alerts, artifacts, forensic data
├── IncidentClassifier        → SLM-powered incident type classification
├── KillChainAnalyzer         → Cyber kill chain phase identification
├── ScopeAssessor             → Multi-label blast radius mapping
├── ContainmentDecider        → Urgency scoring for containment actions
├── TimelineBuilder           → Chronological event reconstruction
├── BeadMemoryInterface       → Cross-agent correlation
└── InvestigationReportGen    → Case reports, timelines, recommendations
```

## 6 Multi-Task Heads

| # | Task | Classes | Loss | Weight |
|---|------|---------|------|--------|
| 1 | Incident Type | 12 (breach, APT, ransomware...) | CE+LS 0.1 | 0.25 |
| 2 | Kill Chain Phase | 7 (Recon → Actions) | CE+LS 0.1 | 0.20 |
| 3 | Impact Severity | 5 (Critical→Info) | CE+LS 0.05 | 0.15 |
| 4 | Evidence Cluster | 128-dim contrastive | InfoNCE τ=0.07 | 0.10 |
| 5 | Containment Urgency | Binary (immediate/monitor) | BCE | 0.15 |
| 6 | Scope Vector | 10 multi-label | BCE | 0.15 |

## 12 Incident Types

Data Breach, APT Intrusion, Ransomware, Insider Threat, Credential Compromise,
Supply Chain Attack, DDoS, Web App Attack, Malware Outbreak, Phishing Campaign,
Cryptojacking, Business Email Compromise

## 10 Scope Vectors (Blast Radius)

User Accounts, Endpoints/Hosts, Network Segments, Data Repositories,
Applications, Cloud Resources, Lateral Movement, Persistence Established,
Data Exfiltrated, Privilege Escalated

## Quick Start

```python
from agent.investigation_agent import InvestigationAgent
import asyncio

agent = InvestigationAgent()
evidence = [
    {"text": "[INVESTIGATION] APT29 — Cobalt Strike. Dwell: 30d. CRITICAL.", "source": "DFIR"},
    {"text": "[INVESTIGATION] Lateral SMB PsExec. Persistence: sched task.", "source": "EDR"},
]
case = asyncio.run(agent.execute_investigation(evidence, bead_chain_id="chain-1"))
report = agent.get_report(case.case_id)
timeline = agent.get_timeline(case.case_id)
```

## Key Feature: Evidence-Weighted Attention

Novel attention mechanism with learnable evidence-signal bias — amplifies
attention on IOC tokens (hashes, IPs, threat actors, tools) enabling
accurate attribution and kill chain reconstruction from noisy forensic data.

## Integration Points

- **Input**: Detection Agent (#1), Triage Agent (#2), Threat Intel (#3)
- **Bead Memory**: Reads detection/triage context, writes investigation findings
- **Output**: Containment actions to Response Agent (#5), IOCs to Threat Intel (#3)
- **78/78 tests passing** | Run `python run_training.py` to train
