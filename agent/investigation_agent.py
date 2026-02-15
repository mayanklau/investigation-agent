"""
Investigation Agent — Production Orchestrator
Agentic SOC v3 | Agent #4: Investigation

Agent Architecture:
  InvestigationAgent (Orchestrator)
  ├── EvidenceIngestion        → Ingest alerts, artifacts, forensic data
  ├── IncidentClassifier       → SLM-powered incident type classification
  ├── KillChainAnalyzer        → Cyber kill chain phase identification
  ├── ScopeAssessor            → Multi-label blast radius mapping
  ├── ContainmentDecider       → Urgency scoring for containment actions
  ├── TimelineBuilder          → Chronological event reconstruction
  ├── BeadMemoryInterface      → Cross-agent correlation
  └── InvestigationReportGen   → Case reports, timelines, recommendations
"""

import uuid, logging, re
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("InvestigationAgent")


@dataclass
class EvidenceRecord:
    evidence_id: str = ""
    raw_data: str = ""
    source: str = ""
    evidence_type: str = ""
    timestamp: str = ""
    metadata: Dict = field(default_factory=dict)
    def __post_init__(self):
        if not self.evidence_id: self.evidence_id = f"EV-{uuid.uuid4().hex[:8].upper()}"
        if not self.timestamp: self.timestamp = datetime.now(timezone.utc).isoformat()


@dataclass
class InvestigationResult:
    result_id: str = ""
    evidence_id: str = ""
    incident_type: str = "unknown"
    incident_confidence: float = 0.0
    kill_chain_phase: str = "unknown"
    killchain_confidence: float = 0.0
    severity: str = "medium"
    severity_confidence: float = 0.0
    containment_urgent: bool = False
    containment_probability: float = 0.0
    scope_vectors: List[str] = field(default_factory=list)
    evidence_embedding: List[float] = field(default_factory=list)
    def __post_init__(self):
        if not self.result_id: self.result_id = f"IR-{uuid.uuid4().hex[:8].upper()}"


@dataclass
class InvestigationCase:
    case_id: str = ""
    results: List[InvestigationResult] = field(default_factory=list)
    total_evidence: int = 0
    incident_types: List[str] = field(default_factory=list)
    max_kill_chain: str = "unknown"
    critical_count: int = 0
    urgent_containment_count: int = 0
    scope_summary: List[str] = field(default_factory=list)
    mean_confidence: float = 0.0
    def __post_init__(self):
        if not self.case_id: self.case_id = f"CASE-{uuid.uuid4().hex[:8].upper()}"


@dataclass
class BeadMemoryEntry:
    bead_id: str = ""
    chain_id: str = ""
    agent_source: str = "investigation"
    event_type: str = "investigation_finding"
    timestamp: str = ""
    severity: str = "medium"
    confidence: float = 0.0
    related_entities: List[str] = field(default_factory=list)
    context: Dict = field(default_factory=dict)
    def __post_init__(self):
        if not self.bead_id: self.bead_id = f"BEAD-{uuid.uuid4().hex[:10].upper()}"
        if not self.timestamp: self.timestamp = datetime.now(timezone.utc).isoformat()


# ============================================================================
# SUB-COMPONENTS
# ============================================================================

class EvidenceIngestion:
    def __init__(self):
        self.evidence: Dict[str, EvidenceRecord] = {}

    def ingest(self, raw_data, source="", evidence_type="", metadata=None):
        ev = EvidenceRecord(raw_data=raw_data, source=source, evidence_type=evidence_type, metadata=metadata or {})
        self.evidence[ev.evidence_id] = ev
        logger.info(f"Evidence ingested: {ev.evidence_id} source={source}")
        return ev

    def get_all(self): return list(self.evidence.values())


class IncidentClassifier:
    INCIDENT_NAMES = ["data_breach","apt_intrusion","ransomware_attack","insider_threat",
                      "credential_compromise","supply_chain_attack","ddos_attack",
                      "web_application_attack","malware_outbreak","phishing_campaign",
                      "cryptojacking","business_email_compromise"]
    KC_NAMES = ["reconnaissance","weaponization","delivery","exploitation","installation","command_and_control","actions_on_objectives"]
    SEV_NAMES = ["critical","high","medium","low","informational"]
    SCOPE_NAMES = ["user_accounts","endpoints_hosts","network_segments","data_repositories","applications",
                   "cloud_resources","lateral_movement","persistence_established","data_exfiltrated","privilege_escalated"]

    def __init__(self, model=None, tokenizer=None):
        self.model = model; self.tokenizer = tokenizer

    def classify(self, evidence):
        if self.model and self.tokenizer: return self._slm_classify(evidence)
        return self._heuristic_classify(evidence)

    def _slm_classify(self, evidence):
        import torch
        ids = self.tokenizer.encode(evidence.raw_data, add_special_tokens=True, max_length=256)
        t = torch.tensor([ids], dtype=torch.long)
        m = torch.tensor([[1 if i != 0 else 0 for i in ids]], dtype=torch.long)
        p = self.model.predict(t, m)
        ii = p["incident_type"][0].item(); ki = p["kill_chain"][0].item(); si = p["severity"][0].item()
        sc = p["scope_vectors"][0].tolist()
        return InvestigationResult(
            evidence_id=evidence.evidence_id,
            incident_type=self.INCIDENT_NAMES[ii], incident_confidence=p["incident_conf"][0].item(),
            kill_chain_phase=self.KC_NAMES[ki], killchain_confidence=p["killchain_conf"][0].item(),
            severity=self.SEV_NAMES[si], severity_confidence=p["severity_conf"][0].item(),
            containment_urgent=p["containment_urgent"][0].item() == 1,
            containment_probability=p["containment_prob"][0].item(),
            scope_vectors=[self.SCOPE_NAMES[i] for i, v in enumerate(sc) if v == 1],
            evidence_embedding=p["evidence_embedding"][0].tolist(),
        )

    def _heuristic_classify(self, evidence):
        text = evidence.raw_data.lower()

        # Incident type
        inc = "malware_outbreak"
        for kw, t in [("data breach","data_breach"),("exfiltrat","data_breach"),("records exposed","data_breach"),
                       ("apt","apt_intrusion"),("advanced persistent","apt_intrusion"),("dwell time","apt_intrusion"),
                       ("ransomware","ransomware_attack"),("encrypted systems","ransomware_attack"),("ransom","ransomware_attack"),
                       ("insider","insider_threat"),("terminated employee","insider_threat"),
                       ("credential","credential_compromise"),("password spray","credential_compromise"),("mimikatz","credential_compromise"),
                       ("supply chain","supply_chain_attack"),("ddos","ddos_attack"),("denial","ddos_attack"),
                       ("web application","web_application_attack"),("sql injection","web_application_attack"),("xss","web_application_attack"),
                       ("malware","malware_outbreak"),("outbreak","malware_outbreak"),
                       ("phishing","phishing_campaign"),("clicked","phishing_campaign"),
                       ("cryptojack","cryptojacking"),("mining","cryptojacking"),
                       ("bec","business_email_compromise"),("wire transfer","business_email_compromise"),("business email","business_email_compromise")]:
            if kw in text: inc = t; break

        # Kill chain
        kc = "exploitation"
        for kw, k in [("recon","reconnaissance"),("weaponiz","weaponization"),("delivery","delivery"),("deliver","delivery"),
                       ("exploit","exploitation"),("install","installation"),("persist","installation"),
                       ("c2","command_and_control"),("beacon","command_and_control"),("command and control","command_and_control"),
                       ("actions on","actions_on_objectives"),("exfiltrat","actions_on_objectives"),
                       ("encrypt","actions_on_objectives"),("ransom demand","actions_on_objectives")]:
            if kw in text: kc = k; break

        # Severity
        sev = "medium"
        for kw, s in [("critical","critical"),("high","high"),("medium","medium"),("low","low"),("info","informational")]:
            if kw in text: sev = s; break

        # Containment urgency
        urgent = any(kw in text for kw in ("immediate","active","urgent","containment required","active encryption","active breach"))
        urgent_prob = 0.9 if urgent else 0.2
        if "false alarm" in text or "benign" in text or "no threat" in text:
            urgent = False; urgent_prob = 0.05

        # Scope
        scopes = []
        for kw, s in [("user","user_accounts"),("account","user_accounts"),
                       ("host","endpoints_hosts"),("endpoint","endpoints_hosts"),("system","endpoints_hosts"),
                       ("network","network_segments"),("segment","network_segments"),
                       ("data","data_repositories"),("record","data_repositories"),("database","data_repositories"),
                       ("application","applications"),("web","applications"),("api","applications"),
                       ("cloud","cloud_resources"),("s3","cloud_resources"),("aws","cloud_resources"),
                       ("lateral","lateral_movement"),("smb","lateral_movement"),("psexec","lateral_movement"),
                       ("persist","persistence_established"),("scheduled task","persistence_established"),
                       ("exfiltrat","data_exfiltrated"),("download","data_exfiltrated"),
                       ("privilege","privilege_escalated"),("admin","privilege_escalated")]:
            if kw in text and s not in scopes: scopes.append(s)
        if not scopes: scopes = ["endpoints_hosts"]

        return InvestigationResult(
            evidence_id=evidence.evidence_id, incident_type=inc, incident_confidence=0.65,
            kill_chain_phase=kc, killchain_confidence=0.60,
            severity=sev, severity_confidence=0.65,
            containment_urgent=urgent, containment_probability=urgent_prob,
            scope_vectors=scopes,
        )


class TimelineBuilder:
    def build(self, results):
        entries = []
        for r in results:
            entries.append({"result_id": r.result_id, "incident_type": r.incident_type,
                            "kill_chain": r.kill_chain_phase, "severity": r.severity,
                            "containment_urgent": r.containment_urgent, "scope": r.scope_vectors[:3]})
        return entries


class CaseCorrelator:
    KC_ORDER = ["reconnaissance","weaponization","delivery","exploitation","installation","command_and_control","actions_on_objectives"]

    def correlate(self, results):
        types = set(); scopes = set(); crit = 0; urgent = 0; max_kc = "unknown"; max_kc_idx = -1
        for r in results:
            types.add(r.incident_type)
            scopes.update(r.scope_vectors)
            if r.severity in ("critical","high"): crit += 1
            if r.containment_urgent: urgent += 1
            try:
                ki = self.KC_ORDER.index(r.kill_chain_phase)
                if ki > max_kc_idx: max_kc_idx = ki; max_kc = r.kill_chain_phase
            except ValueError: pass
        conf_scores = [r.incident_confidence for r in results if r.incident_confidence > 0]
        return InvestigationCase(
            results=results, total_evidence=len(results),
            incident_types=list(types), max_kill_chain=max_kc,
            critical_count=crit, urgent_containment_count=urgent,
            scope_summary=list(scopes),
            mean_confidence=sum(conf_scores)/max(1, len(conf_scores)),
        )


class BeadMemoryInterface:
    def __init__(self):
        self.beads = []; self.chains = {}

    def create_bead(self, case, chain_id=""):
        bead = BeadMemoryEntry(
            chain_id=chain_id,
            severity="critical" if case.critical_count > 0 else "medium",
            confidence=case.mean_confidence,
            related_entities=[r.evidence_id for r in case.results[:10]],
            context={"case_id": case.case_id, "total_evidence": case.total_evidence,
                     "incident_types": case.incident_types[:5], "max_kill_chain": case.max_kill_chain,
                     "critical": case.critical_count, "urgent": case.urgent_containment_count},
        )
        self.beads.append(bead)
        self.chains.setdefault(chain_id, []).append(bead)
        logger.info(f"Bead created: {bead.bead_id} chain={chain_id}")
        return bead

    def query_chain(self, chain_id): return self.chains.get(chain_id, [])
    def query_by_entity(self, entity): return [b for b in self.beads if entity in b.related_entities]


class InvestigationReportGenerator:
    def generate(self, case):
        return {
            "report_id": f"IRPT-{uuid.uuid4().hex[:8].upper()}",
            "case_id": case.case_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "executive_summary": self._summary(case),
            "total_evidence": case.total_evidence,
            "incident_types": case.incident_types,
            "max_kill_chain_phase": case.max_kill_chain,
            "critical_findings": case.critical_count,
            "urgent_containment": case.urgent_containment_count,
            "scope_summary": case.scope_summary,
            "mean_confidence": round(case.mean_confidence, 3),
            "top_findings": [{"id": r.result_id, "type": r.incident_type,
                              "kill_chain": r.kill_chain_phase, "severity": r.severity,
                              "containment": r.containment_urgent}
                             for r in sorted(case.results, key=lambda x: (not x.containment_urgent, x.severity != "critical"))[:20]],
        }

    def _summary(self, c):
        s = f"Investigation case {c.case_id}: {c.total_evidence} evidence items analyzed. "
        s += f"Incident types: {', '.join(c.incident_types[:3])}. "
        s += f"Max kill chain: {c.max_kill_chain}. "
        s += f"{c.critical_count} critical findings. {c.urgent_containment_count} require immediate containment. "
        s += f"Scope: {', '.join(c.scope_summary[:5])}."
        return s


# ============================================================================
# INVESTIGATION AGENT
# ============================================================================

class InvestigationAgent:
    """
    Production Investigation Agent for Agentic SOC v3.
    Agent #4: Deep-dive investigation — ingests evidence from detection/triage,
    classifies incident types, maps kill chain progression, determines blast radius,
    decides containment urgency, builds case timelines, generates investigation reports.
    """
    def __init__(self, model=None, tokenizer=None):
        self.model = model; self.tokenizer = tokenizer
        self.ingestion = EvidenceIngestion()
        self.classifier = IncidentClassifier(model, tokenizer)
        self.timeline = TimelineBuilder()
        self.correlator = CaseCorrelator()
        self.bead_memory = BeadMemoryInterface()
        self.report_gen = InvestigationReportGenerator()
        self.cases: Dict[str, InvestigationCase] = {}
        self.analysis_count = 0
        logger.info("InvestigationAgent initialized (model=%s)", "loaded" if model else "heuristic")

    async def execute_investigation(self, evidence_items, campaign_id="", bead_chain_id=""):
        if not campaign_id: campaign_id = f"INV-{uuid.uuid4().hex[:8].upper()}"
        logger.info(f"Investigation run: campaign={campaign_id}, evidence={len(evidence_items)}")

        evidence = [self.ingestion.ingest(item.get("text", ""), item.get("source", ""),
                     item.get("type", "")) for item in evidence_items]
        results = [self.classifier.classify(ev) for ev in evidence]
        case = self.correlator.correlate(results)

        if bead_chain_id:
            self.bead_memory.create_bead(case, bead_chain_id)

        self.cases[case.case_id] = case
        self.analysis_count += 1
        logger.info(f"Investigation complete: {case.case_id} evidence={case.total_evidence} "
                     f"types={case.incident_types[:3]} kill_chain={case.max_kill_chain}")
        return case

    def get_report(self, case_id):
        c = self.cases.get(case_id)
        return self.report_gen.generate(c) if c else None

    def get_timeline(self, case_id):
        c = self.cases.get(case_id)
        return self.timeline.build(c.results) if c else None

    def get_agent_status(self):
        return {
            "agent": "InvestigationAgent-v3", "agent_number": 4,
            "status": "operational", "model_loaded": self.model is not None,
            "total_analyses": self.analysis_count,
            "active_cases": len(self.cases),
            "total_evidence": len(self.ingestion.evidence),
            "bead_count": len(self.bead_memory.beads),
        }


if __name__ == "__main__":
    import asyncio
    async def demo():
        agent = InvestigationAgent()
        evidence = [
            {"text": "[INVESTIGATION] APT intrusion — attributed to APT29. Cobalt Strike. Dwell time: 30 days. CRITICAL.", "source": "DFIR"},
            {"text": "[INVESTIGATION] Lateral movement SMB — 10.0.1.5 to 10.0.2.10. PsExec. Persistence via scheduled task.", "source": "EDR"},
            {"text": "[INVESTIGATION] Data breach — 50K PII records exfiltrated via HTTPS. CRITICAL.", "source": "DLP"},
        ]
        case = await agent.execute_investigation(evidence, bead_chain_id="chain-demo")
        report = agent.get_report(case.case_id)
        print(f"\nCase: {report['case_id']}")
        print(f"Summary: {report['executive_summary']}")
    asyncio.run(demo())
