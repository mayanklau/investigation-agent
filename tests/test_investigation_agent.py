"""
Comprehensive Test Suite — InvestigationSLM & Investigation Agent
Agentic SOC v3 | Agent #4: Investigation
"""
import sys, os, asyncio
import torch, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

class TR:
    def __init__(self): self.p = 0; self.f = 0; self.e = []
    def test(self, n, fn):
        try: fn(); self.p += 1; print(f"  ✓ {n}")
        except Exception as e: self.f += 1; self.e.append((n, str(e))); print(f"  ✗ {n}: {e}")
    def summary(self):
        t = self.p + self.f
        print(f"\n{'='*60}\n  Results: {self.p}/{t} passed ({self.p/t*100:.1f}%)")
        if self.e:
            print("  Failures:")
            for n, e in self.e: print(f"    - {n}: {e}")
        print(f"{'='*60}"); return self.f == 0

r = TR()

from model.investigation_slm import InvestigationSLM, InvestigationSLMConfig, InvestigationMultiTaskLoss
from model.tokenizer import InvestigationTokenizer
from data.generate_training_data import InvestigationDataGenerator
from training.train_slm import InvestigationDataset, compute_f1, compute_binary_f1, compute_auc_approx, compute_multilabel_f1
from agent.investigation_agent import (
    InvestigationAgent, EvidenceIngestion, IncidentClassifier, CaseCorrelator,
    TimelineBuilder, BeadMemoryInterface, InvestigationReportGenerator,
    EvidenceRecord, InvestigationResult, InvestigationCase, BeadMemoryEntry,
)

SC = lambda: InvestigationSLMConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2,
    num_attention_heads=4, intermediate_size=128, max_position_embeddings=32)

# [1] MODEL
print("\n[1] Model Architecture Tests")

def t01(): c = InvestigationSLMConfig(); assert c.vocab_size == 32768 and c.num_incident_types == 12 and c.num_scope_vectors == 10
r.test("Config defaults", t01)

def t02(): m = InvestigationSLM(SC()); assert sum(p.numel() for p in m.parameters()) > 0
r.test("Model creation", t02)

def t03():
    m = InvestigationSLM(SC()); B, L = 4, 16
    o = m(torch.randint(0, 256, (B, L)), torch.ones(B, L, dtype=torch.long))
    assert o["incident_logits"].shape == (B, 12) and o["killchain_logits"].shape == (B, 7)
    assert o["severity_logits"].shape == (B, 5) and o["evidence_embeddings"].shape == (B, 128)
    assert o["containment_logits"].shape == (B,) and o["scope_logits"].shape == (B, 10)
r.test("Forward shapes", t03)

def t04(): m = InvestigationSLM(SC()); m(torch.randint(0,256,(2,8)))["incident_logits"].sum().backward(); assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.parameters())
r.test("Gradient flow", t04)

def t05():
    m = InvestigationSLM(SC()); m.eval(); ids = torch.randint(0,256,(1,8))
    with torch.no_grad():
        o1 = m(ids, torch.ones(1,8,dtype=torch.long)); o2 = m(ids, torch.tensor([[1,1,1,1,0,0,0,0]],dtype=torch.long))
    assert not torch.allclose(o1["incident_logits"], o2["incident_logits"], atol=1e-3)
r.test("Attention mask effect", t05)

def t06():
    m = InvestigationSLM(SC()); m.eval(); ids = torch.randint(0,256,(1,8)); mask = torch.ones(1,8,dtype=torch.long)
    with torch.no_grad():
        o1 = m(ids, mask); o2 = m(ids, mask, torch.tensor([[1,0,1,0,1,0,1,0]],dtype=torch.long))
    assert o1["incident_logits"].shape == o2["incident_logits"].shape
r.test("Evidence mask", t06)

def t07():
    m = InvestigationSLM(SC()); p = m.predict(torch.randint(0,256,(2,8)))
    assert p["incident_type"].shape == (2,) and p["kill_chain"].shape == (2,) and p["severity"].shape == (2,)
    assert p["containment_urgent"].shape == (2,) and p["scope_vectors"].shape == (2,10)
r.test("Predict output", t07)

def t08(): m = InvestigationSLM(SC()); assert 0 < m.get_model_size_mb() < 5
r.test("Model size", t08)

def t09():
    m = InvestigationSLM(SC()); p = m.predict(torch.randint(0,256,(3,8)))
    assert all(0 <= p["containment_prob"][i].item() <= 1 for i in range(3))
r.test("Predict ranges", t09)

# [2] TOKENIZER
print("\n[2] Tokenizer Tests")

def t10(): t = InvestigationTokenizer(1024); assert "[INVESTIGATE]" in t.token_to_id and "[IOC]" in t.token_to_id and "[THREAT_ACTOR]" in t.token_to_id
r.test("Tokenizer init", t10)

def t11(): t = InvestigationTokenizer(512); t.train(["investigation evidence"], verbose=False); ids = t.encode("test"); assert len(ids) > 0
r.test("Encode/decode", t11)

def t12(): t = InvestigationTokenizer(512); t.train(["t"], verbose=False); ids = t.encode("t"); assert ids[0] == t.token_to_id["[CLS]"] and ids[-1] == t.token_to_id["[SEP]"]
r.test("Special tokens", t12)

def t13(): t = InvestigationTokenizer(512); t.train(["t"], verbose=False); ids = t.encode("t", max_length=20); assert len(ids) == 20
r.test("Padding", t13)

def t14(): t = InvestigationTokenizer(512); t.train(["a b c d"], verbose=False); ids = t.encode("a b c d", max_length=5); assert len(ids) == 5
r.test("Truncation", t14)

def t15():
    t = InvestigationTokenizer(512); t.train(["host 10.0.1.5"], verbose=False)
    ids = t.encode("from 192.168.1.1"); assert t.token_to_id.get("[IPV4]") in ids
r.test("IPv4 detection", t15)

def t16():
    t = InvestigationTokenizer(512); t.train(["CRITICAL alert"], verbose=False)
    ids = t.encode("HIGH severity"); assert t.token_to_id.get("[SEVERITY]") in ids
r.test("Severity detection", t16)

def t17():
    t = InvestigationTokenizer(512); t.train(["T1059 technique"], verbose=False)
    ids = t.encode("MITRE T1566"); assert t.token_to_id.get("[MITRE_TID]") in ids
r.test("MITRE TID detection", t17)

def t18():
    t = InvestigationTokenizer(512); t.train(["data"], verbose=False)
    t.save("/tmp/test_inv_tok.json"); l = InvestigationTokenizer.load("/tmp/test_inv_tok.json")
    assert len(l.token_to_id) == len(t.token_to_id); os.remove("/tmp/test_inv_tok.json")
r.test("Save/load", t18)

# [3] DATA GENERATION
print("\n[3] Data Generation Tests")

def t19(): g = InvestigationDataGenerator(42); assert len(g.INCIDENT_TYPES) == 12
r.test("Generator init", t19)

def t20(): g = InvestigationDataGenerator(42); s = g.generate_data_breach_investigation(False); assert "[INVESTIGATION]" in s["text"] and s["incident_label"] == 0
r.test("Data breach active", t20)

def t21(): g = InvestigationDataGenerator(42); s = g.generate_data_breach_investigation(True); assert s["containment_label"] == 0
r.test("Data breach contained", t21)

def t22(): g = InvestigationDataGenerator(42); s = g.generate_apt_investigation(); assert s["incident_label"] == 1 and s["severity_label"] == 0
r.test("APT investigation", t22)

def t23(): g = InvestigationDataGenerator(42); s = g.generate_ransomware_investigation(False); assert s["incident_label"] == 2 and s["containment_label"] == 1
r.test("Ransomware active", t23)

def t24(): g = InvestigationDataGenerator(42); s = g.generate_ransomware_investigation(True); assert s["containment_label"] == 0
r.test("Ransomware contained", t24)

def t25(): g = InvestigationDataGenerator(42); s = g.generate_insider_investigation(); assert s["incident_label"] == 3
r.test("Insider investigation", t25)

def t26(): g = InvestigationDataGenerator(42); s = g.generate_credential_compromise(); assert s["incident_label"] == 4
r.test("Credential compromise", t26)

def t27(): g = InvestigationDataGenerator(42); s = g.generate_phishing_investigation(); assert s["incident_label"] == 9
r.test("Phishing investigation", t27)

def t28(): g = InvestigationDataGenerator(42); s = g.generate_web_attack_investigation(); assert s["incident_label"] == 7
r.test("Web attack investigation", t28)

def t29(): g = InvestigationDataGenerator(42); s = g.generate_malware_investigation(); assert s["incident_label"] == 8
r.test("Malware investigation", t29)

def t30(): g = InvestigationDataGenerator(42); s = g.generate_bec_investigation(); assert s["incident_label"] == 11
r.test("BEC investigation", t30)

def t31(): g = InvestigationDataGenerator(42); s = g.generate_false_alarm_investigation(); assert s["containment_label"] == 0 and s["severity_label"] == 4
r.test("False alarm", t31)

def t32():
    g = InvestigationDataGenerator(42); d = g.generate_dataset()
    assert len(d) > 10000
    urgent = sum(1 for s in d if s["containment_label"] == 1)
    assert 0 < urgent < len(d)
r.test("Full dataset", t32)

def t33():
    g = InvestigationDataGenerator(42); d = g.generate_dataset()
    for s in d[:500]:
        assert 0 <= s["incident_label"] <= 11 and 0 <= s["killchain_label"] <= 6
        assert 0 <= s["severity_label"] <= 4 and s["containment_label"] in (0,1)
        assert len(s["scope_labels"]) == 10
r.test("Label ranges", t33)

# [4] TRAINING PIPELINE
print("\n[4] Training Pipeline Tests")

def t34():
    g = InvestigationDataGenerator(42); data = g.generate_dataset()[:100]
    t = InvestigationTokenizer(512); t.train([s["text"] for s in data], verbose=False)
    ds = InvestigationDataset(data, t, 32); item = ds[0]
    assert item["input_ids"].shape == (32,) and item["scope_labels"].shape == (10,)
r.test("Dataset item", t34)

def t35():
    g = InvestigationDataGenerator(42); data = g.generate_dataset()[:50]
    t = InvestigationTokenizer(512); t.train([s["text"] for s in data], verbose=False)
    ds = InvestigationDataset(data, t, 16); assert ds[0]["input_ids"].dtype == torch.long
r.test("Dataset dtypes", t35)

def t36(): p = np.array([0,1,2,0,1,2]); l = np.array([0,1,2,0,0,2]); f1, acc = compute_f1(p, l, 3); assert 0 <= f1 <= 1
r.test("compute_f1", t36)

def t37(): p = np.array([1,1,0,0]); l = np.array([1,0,0,1]); f1, acc = compute_binary_f1(p, l); assert 0 <= f1 <= 1
r.test("compute_binary_f1", t37)

def t38(): p = np.array([[1,0],[0,1]]); l = np.array([[1,0],[0,1]]); f1 = compute_multilabel_f1(p, l); assert f1 == 1.0
r.test("compute_multilabel_f1", t38)

def t39(): s = np.array([0.9,0.8,0.3,0.1]); l = np.array([1,1,0,0]); auc = compute_auc_approx(s, l); assert auc > 0.8
r.test("compute_auc_approx", t39)

# [5] LOSS
print("\n[5] Multi-Task Loss Tests")

def t40(): c = InvestigationSLMConfig(); loss = InvestigationMultiTaskLoss(c); assert loss.w["incident"] == 0.25 and loss.w["containment"] == 0.15
r.test("Loss creation", t40)

def t41():
    c = SC(); m = InvestigationSLM(c); lf = InvestigationMultiTaskLoss(c); B = 8
    o = m(torch.randint(0,256,(B,16)))
    tgt = {"incident_labels":torch.randint(0,12,(B,)),"killchain_labels":torch.randint(0,7,(B,)),
           "severity_labels":torch.randint(0,5,(B,)),"evidence_labels":torch.randint(0,8,(B,)),
           "containment_labels":torch.randint(0,2,(B,)),"scope_labels":torch.randint(0,2,(B,10))}
    L = lf(o, tgt); assert "total" in L and L["total"].requires_grad
r.test("Loss forward", t41)

def t42():
    c = SC(); m = InvestigationSLM(c); lf = InvestigationMultiTaskLoss(c); B = 4
    o = m(torch.randint(0,256,(B,8)))
    tgt = {"incident_labels":torch.randint(0,12,(B,)),"killchain_labels":torch.randint(0,7,(B,)),
           "severity_labels":torch.randint(0,5,(B,)),"evidence_labels":torch.randint(0,8,(B,)),
           "containment_labels":torch.randint(0,2,(B,)),"scope_labels":torch.randint(0,2,(B,10))}
    lf(o, tgt)["total"].backward(); assert any(p.grad is not None for p in m.parameters())
r.test("Loss backward", t42)

def t43():
    c = SC(); m = InvestigationSLM(c); lf = InvestigationMultiTaskLoss(c); B = 4
    o = m(torch.randint(0,256,(B,8)))
    tgt = {"incident_labels":torch.randint(0,12,(B,)),"killchain_labels":torch.randint(0,7,(B,)),
           "severity_labels":torch.randint(0,5,(B,)),"evidence_labels":torch.randint(0,8,(B,)),
           "containment_labels":torch.randint(0,2,(B,)),"scope_labels":torch.randint(0,2,(B,10))}
    L = lf(o, tgt)
    assert all(k in L for k in ["incident","killchain","severity","evidence","containment","scope","total"])
r.test("All loss components", t43)

# [6] AGENT
print("\n[6] Agent Tests")

def t44(): a = InvestigationAgent(); s = a.get_agent_status(); assert s["agent_number"] == 4 and s["status"] == "operational"
r.test("Agent init", t44)

def t45():
    a = InvestigationAgent()
    case = asyncio.get_event_loop().run_until_complete(
        a.execute_investigation([{"text":"[INVESTIGATION] APT intrusion CRITICAL","source":"DFIR"}], "I-001"))
    assert case.total_evidence == 1 and case.case_id.startswith("CASE-")
r.test("Agent investigation", t45)

def t46():
    a = InvestigationAgent()
    case = asyncio.get_event_loop().run_until_complete(
        a.execute_investigation([{"text":"[INVESTIGATION] Ransomware CRITICAL","source":"EDR"}], bead_chain_id="c-1"))
    assert len(a.bead_memory.query_chain("c-1")) == 1
r.test("Agent bead memory", t46)

def t47():
    a = InvestigationAgent()
    case = asyncio.get_event_loop().run_until_complete(
        a.execute_investigation([{"text":"[INVESTIGATION] Data breach CRITICAL","source":"DLP"}]))
    rpt = a.get_report(case.case_id)
    assert rpt is not None and "executive_summary" in rpt and "case_id" in rpt
r.test("Agent report", t47)

def t48():
    a = InvestigationAgent()
    case = asyncio.get_event_loop().run_until_complete(
        a.execute_investigation([{"text":"[INVESTIGATION] APT lateral movement","source":"EDR"}]))
    tl = a.get_timeline(case.case_id)
    assert tl is not None and len(tl) == 1
r.test("Agent timeline", t48)

def t49():
    a = InvestigationAgent()
    for i in range(3):
        asyncio.get_event_loop().run_until_complete(
            a.execute_investigation([{"text":f"[INVESTIGATION] event {i}"}], f"I-{i}"))
    assert a.analysis_count == 3 and len(a.cases) == 3
r.test("Multi-campaign", t49)

# [7] INGESTION
print("\n[7] Ingestion Tests")

def t50(): ing = EvidenceIngestion(); ev = ing.ingest("[INVESTIGATION] malware", "EDR"); assert ev.evidence_id.startswith("EV-")
r.test("Ingestion", t50)

def t51(): ing = EvidenceIngestion(); ing.ingest("e1"); ing.ingest("e2"); assert len(ing.get_all()) == 2
r.test("Ingestion store", t51)

# [8] CLASSIFIER
print("\n[8] Classifier Tests")

def t52(): cl = IncidentClassifier(); ev = EvidenceRecord(raw_data="Data breach 50K PII records exposed exfiltrated"); d = cl.classify(ev); assert d.incident_type == "data_breach"
r.test("Heuristic data breach", t52)

def t53(): cl = IncidentClassifier(); ev = EvidenceRecord(raw_data="APT intrusion advanced persistent threat Cobalt Strike"); d = cl.classify(ev); assert d.incident_type == "apt_intrusion"
r.test("Heuristic APT", t53)

def t54(): cl = IncidentClassifier(); ev = EvidenceRecord(raw_data="Ransomware LockBit encrypted systems ransom demand"); d = cl.classify(ev); assert d.incident_type == "ransomware_attack"
r.test("Heuristic ransomware", t54)

def t55(): cl = IncidentClassifier(); ev = EvidenceRecord(raw_data="Insider threat terminated employee mass file download"); d = cl.classify(ev); assert d.incident_type == "insider_threat"
r.test("Heuristic insider", t55)

def t56(): cl = IncidentClassifier(); ev = EvidenceRecord(raw_data="Credential compromise password spray Mimikatz"); d = cl.classify(ev); assert d.incident_type == "credential_compromise"
r.test("Heuristic credential", t56)

def t57(): cl = IncidentClassifier(); ev = EvidenceRecord(raw_data="Phishing campaign 500 recipients clicked payload"); d = cl.classify(ev); assert d.incident_type == "phishing_campaign"
r.test("Heuristic phishing", t57)

def t58(): cl = IncidentClassifier(); ev = EvidenceRecord(raw_data="Business email compromise wire transfer BEC"); d = cl.classify(ev); assert d.incident_type == "business_email_compromise"
r.test("Heuristic BEC", t58)

def t59(): cl = IncidentClassifier(); ev = EvidenceRecord(raw_data="Active breach — immediate containment required urgent"); d = cl.classify(ev); assert d.containment_urgent == True
r.test("Heuristic containment urgent", t59)

def t60(): cl = IncidentClassifier(); ev = EvidenceRecord(raw_data="False alarm benign no threat EDR admin activity"); d = cl.classify(ev); assert d.containment_urgent == False
r.test("Heuristic false alarm", t60)

def t61(): cl = IncidentClassifier(); ev = EvidenceRecord(raw_data="Lateral movement SMB PsExec network host endpoint"); d = cl.classify(ev); assert "lateral_movement" in d.scope_vectors
r.test("Heuristic scope lateral", t61)

def t62(): cl = IncidentClassifier(); ev = EvidenceRecord(raw_data="Exfiltration actions on objectives encrypted"); d = cl.classify(ev); assert d.kill_chain_phase == "actions_on_objectives"
r.test("Heuristic killchain actions", t62)

def t63(): cl = IncidentClassifier(); ev = EvidenceRecord(raw_data="C2 beacon command and control HTTPS"); d = cl.classify(ev); assert d.kill_chain_phase == "command_and_control"
r.test("Heuristic killchain C2", t63)

# [9] CORRELATOR
print("\n[9] Correlator Tests")

def t64():
    co = CaseCorrelator()
    results = [InvestigationResult(incident_type="apt_intrusion", kill_chain_phase="command_and_control", severity="critical", containment_urgent=True, scope_vectors=["endpoints_hosts","lateral_movement"]),
               InvestigationResult(incident_type="data_breach", kill_chain_phase="actions_on_objectives", severity="critical", containment_urgent=True, scope_vectors=["data_repositories"])]
    case = co.correlate(results)
    assert case.total_evidence == 2 and case.critical_count == 2 and case.urgent_containment_count == 2
    assert case.max_kill_chain == "actions_on_objectives"
r.test("Correlator", t64)

def t65():
    co = CaseCorrelator()
    results = [InvestigationResult(kill_chain_phase="reconnaissance"), InvestigationResult(kill_chain_phase="exploitation")]
    case = co.correlate(results)
    assert case.max_kill_chain == "exploitation"
r.test("Max kill chain", t65)

def t66(): co = CaseCorrelator(); case = co.correlate([]); assert case.total_evidence == 0
r.test("Correlator empty", t66)

# [10] TIMELINE
print("\n[10] Timeline Tests")

def t67():
    tb = TimelineBuilder()
    results = [InvestigationResult(incident_type="apt_intrusion", kill_chain_phase="delivery", severity="high")]
    tl = tb.build(results)
    assert len(tl) == 1 and tl[0]["incident_type"] == "apt_intrusion"
r.test("Timeline build", t67)

# [11] BEAD MEMORY
print("\n[11] Bead Memory Tests")

def t68():
    bm = BeadMemoryInterface(); c = InvestigationCase(results=[InvestigationResult()], total_evidence=1, critical_count=1)
    b = bm.create_bead(c, "c1"); assert b.bead_id.startswith("BEAD-") and b.agent_source == "investigation"
r.test("Bead creation", t68)

def t69():
    bm = BeadMemoryInterface()
    bm.create_bead(InvestigationCase(), "A"); bm.create_bead(InvestigationCase(), "A"); bm.create_bead(InvestigationCase(), "B")
    assert len(bm.query_chain("A")) == 2 and len(bm.query_chain("B")) == 1
r.test("Bead chain query", t69)

def t70():
    bm = BeadMemoryInterface()
    c = InvestigationCase(results=[InvestigationResult(evidence_id="EV-TEST")]); bm.create_bead(c, "c1")
    assert len(bm.query_by_entity("EV-TEST")) == 1
r.test("Bead entity query", t70)

# [12] REPORT
print("\n[12] Report Tests")

def t71():
    rg = InvestigationReportGenerator()
    c = InvestigationCase(results=[InvestigationResult(incident_type="ransomware_attack",severity="critical",containment_urgent=True)],
                          total_evidence=1, incident_types=["ransomware_attack"], max_kill_chain="actions_on_objectives",
                          critical_count=1, urgent_containment_count=1, scope_summary=["endpoints_hosts"], mean_confidence=0.85)
    rpt = rg.generate(c)
    assert rpt["report_id"].startswith("IRPT-") and rpt["urgent_containment"] == 1
r.test("Report generation", t71)

# [13] INTEGRATION
print("\n[13] Integration Tests")

def t72():
    c = SC(); m = InvestigationSLM(c); t = InvestigationTokenizer(256); t.train(["investigation evidence"], verbose=False)
    a = InvestigationAgent(model=m, tokenizer=t)
    assert a.get_agent_status()["model_loaded"] == True
r.test("Model-agent integration", t72)

def t73():
    a = InvestigationAgent()
    evidence = [
        {"text":"[INVESTIGATION] APT intrusion — APT29. Cobalt Strike. Dwell time: 30 days. CRITICAL. Immediate containment required.","source":"DFIR"},
        {"text":"[INVESTIGATION] Lateral movement SMB PsExec — 10.0.1.5 to 10.0.2.10. Persistence scheduled task.","source":"EDR"},
        {"text":"[INVESTIGATION] Data breach — 50K PII records exfiltrated. CRITICAL. Active.","source":"DLP"},
        {"text":"[INVESTIGATION] Ransomware LockBit — encrypted 200 systems. CRITICAL.","source":"IR"},
        {"text":"[INVESTIGATION] False alarm — EDR benign admin activity. INFO. No threat.","source":"SOC"},
    ]
    case = asyncio.get_event_loop().run_until_complete(a.execute_investigation(evidence, "E2E", "chain-e2e"))
    assert case.total_evidence == 5 and case.critical_count > 0 and case.urgent_containment_count > 0
    rpt = a.get_report(case.case_id); assert rpt is not None
    tl = a.get_timeline(case.case_id); assert len(tl) == 5
    assert len(a.bead_memory.query_chain("chain-e2e")) == 1
r.test("Full E2E pipeline", t73)

# [14] DATA MODELS
print("\n[14] Data Model Tests")

def t74(): ev = EvidenceRecord(); assert ev.evidence_id.startswith("EV-")
r.test("EvidenceRecord", t74)

def t75(): ir = InvestigationResult(); assert ir.result_id.startswith("IR-")
r.test("InvestigationResult", t75)

def t76(): ic = InvestigationCase(); assert ic.case_id.startswith("CASE-")
r.test("InvestigationCase", t76)

def t77(): b = BeadMemoryEntry(); assert b.bead_id.startswith("BEAD-") and b.agent_source == "investigation"
r.test("BeadMemoryEntry", t77)

def t78():
    c = InvestigationSLMConfig()
    assert len(c.INCIDENT_TYPES) == 12 and c.INCIDENT_TYPES[0] == "data_breach"
    assert len(c.KILL_CHAIN_PHASES) == 7 and c.KILL_CHAIN_PHASES[6] == "actions_on_objectives"
    assert len(c.SCOPE_VECTORS) == 10 and c.SCOPE_VECTORS[6] == "lateral_movement"
r.test("Config maps", t78)

success = r.summary()
sys.exit(0 if success else 1)
