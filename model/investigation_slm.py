"""
InvestigationSLM — Custom Small Language Model for Security Investigation
Agentic SOC v3 | Agent #4: Investigation Agent

Architecture:
  - Custom Transformer Encoder
  - 47.1M parameters (production)
  - 6 encoder layers, 512 hidden, 8 heads
  - RoPE positional encoding
  - Evidence-weighted attention (IOC-boosted)
  - 6 multi-task heads

Multi-Task Heads:
  1. Incident Type           — 12 classes (data breach, APT, insider, ransomware, etc.)
  2. Kill Chain Phase        — 7 phases (recon → actions-on-objectives)
  3. Impact Severity         — 5 levels (Critical/High/Medium/Low/Info)
  4. Evidence Cluster Embed  — 128-dim contrastive (evidence grouping)
  5. Containment Urgency     — Binary (immediate containment vs monitor)
  6. Scope Vector            — 10 multi-label (users/hosts/network/data/apps/cloud/lateral/persistence/exfil/escalation)
"""

import math, torch, torch.nn as nn, torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class InvestigationSLMConfig:
    vocab_size: int = 32768
    hidden_size: int = 512
    num_hidden_layers: int = 6
    num_attention_heads: int = 8
    intermediate_size: int = 2048
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = 1024
    layer_norm_eps: float = 1e-6
    rope_theta: float = 10000.0

    num_incident_types: int = 12
    num_kill_chain_phases: int = 7
    num_severity_levels: int = 5
    evidence_embed_dim: int = 128
    num_scope_vectors: int = 10

    INCIDENT_TYPES: Dict[int, str] = field(default_factory=lambda: {
        0: "data_breach", 1: "apt_intrusion", 2: "ransomware_attack",
        3: "insider_threat", 4: "credential_compromise", 5: "supply_chain_attack",
        6: "ddos_attack", 7: "web_application_attack", 8: "malware_outbreak",
        9: "phishing_campaign", 10: "cryptojacking", 11: "business_email_compromise",
    })
    KILL_CHAIN_PHASES: Dict[int, str] = field(default_factory=lambda: {
        0: "reconnaissance", 1: "weaponization", 2: "delivery",
        3: "exploitation", 4: "installation", 5: "command_and_control",
        6: "actions_on_objectives",
    })
    SEVERITY_LEVELS: Dict[int, str] = field(default_factory=lambda: {
        0: "critical", 1: "high", 2: "medium", 3: "low", 4: "informational",
    })
    SCOPE_VECTORS: Dict[int, str] = field(default_factory=lambda: {
        0: "user_accounts", 1: "endpoints_hosts", 2: "network_segments",
        3: "data_repositories", 4: "applications", 5: "cloud_resources",
        6: "lateral_movement", 7: "persistence_established", 8: "data_exfiltrated",
        9: "privilege_escalated",
    })


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_seq=1024, theta=10000.0):
        super().__init__()
        inv = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv)
    def forward(self, x):
        seq = x.shape[1]
        t = torch.arange(seq, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(q, k, cos, sin):
    cos = cos.unsqueeze(0).unsqueeze(0); sin = sin.unsqueeze(0).unsqueeze(0)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class EvidenceWeightedAttention(nn.Module):
    """Multi-head attention with evidence-signal boost for IOC tokens."""
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(config.hidden_size, config.hidden_size)
        self.k = nn.Linear(config.hidden_size, config.hidden_size)
        self.v = nn.Linear(config.hidden_size, config.hidden_size)
        self.out = nn.Linear(config.hidden_size, config.hidden_size)
        self.rotary = RotaryEmbedding(self.head_dim, config.max_position_embeddings, config.rope_theta)
        self.drop = nn.Dropout(config.attention_probs_dropout_prob)
        self.evidence_boost = nn.Parameter(torch.zeros(1, config.num_attention_heads, 1, 1))

    def forward(self, x, attn_mask=None, evidence_mask=None):
        B, L, _ = x.shape
        q = self.q(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rotary(x)
        q, k = apply_rotary(q, k, cos[:L], sin[:L])
        w = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if evidence_mask is not None:
            w = w + evidence_mask.unsqueeze(1).unsqueeze(2).float() * self.evidence_boost
        if attn_mask is not None:
            w = w + (1.0 - attn_mask.unsqueeze(1).unsqueeze(2).float()) * -1e9
        w = self.drop(F.softmax(w, dim=-1))
        return self.out(torch.matmul(w, v).transpose(1, 2).contiguous().view(B, L, -1))


class GatedFFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.intermediate_size)
        self.up = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size)
        self.drop = nn.Dropout(config.hidden_dropout_prob)
    def forward(self, x):
        return self.drop(self.down(F.gelu(self.gate(x)) * self.up(x)))


class InvestigationEncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = EvidenceWeightedAttention(config)
        self.n2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.ffn = GatedFFN(config)
        self.drop = nn.Dropout(config.hidden_dropout_prob)
    def forward(self, x, attn_mask=None, evidence_mask=None):
        x = self.drop(self.attn(self.n1(x), attn_mask, evidence_mask)) + x
        return self.ffn(self.n2(x)) + x


class IncidentTypeHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.d = nn.Linear(c.hidden_size, c.hidden_size)
        self.n = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.o = nn.Linear(c.hidden_size, c.num_incident_types)
    def forward(self, p): return self.o(self.n(F.gelu(self.d(p))))


class KillChainHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.d = nn.Linear(c.hidden_size, c.hidden_size // 2)
        self.o = nn.Linear(c.hidden_size // 2, c.num_kill_chain_phases)
    def forward(self, p): return self.o(F.gelu(self.d(p)))


class SeverityHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.d = nn.Linear(c.hidden_size, c.hidden_size // 2)
        self.o = nn.Linear(c.hidden_size // 2, c.num_severity_levels)
    def forward(self, p): return self.o(F.gelu(self.d(p)))


class EvidenceClusterHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.proj = nn.Linear(c.hidden_size, c.evidence_embed_dim)
        self.n = nn.LayerNorm(c.evidence_embed_dim, eps=c.layer_norm_eps)
    def forward(self, p): return self.n(self.proj(p))


class ContainmentHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.d = nn.Linear(c.hidden_size, c.hidden_size // 4)
        self.o = nn.Linear(c.hidden_size // 4, 1)
    def forward(self, p): return self.o(F.gelu(self.d(p))).squeeze(-1)


class ScopeVectorHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.d = nn.Linear(c.hidden_size, c.hidden_size)
        self.o = nn.Linear(c.hidden_size, c.num_scope_vectors)
    def forward(self, p): return self.o(F.gelu(self.d(p)))


class InvestigationSLM(nn.Module):
    """Multi-task transformer for incident investigation. 47.1M params (production)."""
    def __init__(self, config=None):
        super().__init__()
        self.config = config or InvestigationSLMConfig()
        c = self.config
        self.tok_emb = nn.Embedding(c.vocab_size, c.hidden_size, padding_idx=0)
        self.emb_norm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.emb_drop = nn.Dropout(c.hidden_dropout_prob)
        self.layers = nn.ModuleList([InvestigationEncoderLayer(c) for _ in range(c.num_hidden_layers)])
        self.final_norm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.pooler = nn.Sequential(nn.Linear(c.hidden_size, c.hidden_size), nn.Tanh())
        self.incident_head = IncidentTypeHead(c)
        self.killchain_head = KillChainHead(c)
        self.severity_head = SeverityHead(c)
        self.evidence_head = EvidenceClusterHead(c)
        self.containment_head = ContainmentHead(c)
        self.scope_head = ScopeVectorHead(c)
        self.apply(self._init_weights)
        tp = sum(p.numel() for p in self.parameters())
        print(f"[InvestigationSLM] Total parameters: {tp:,} ({tp/1e6:.1f}M)")
        print(f"[InvestigationSLM] Trainable: {sum(p.numel() for p in self.parameters() if p.requires_grad):,}")

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None: torch.nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            torch.nn.init.normal_(m.weight, std=0.02)
            if m.padding_idx is not None: m.weight.data[m.padding_idx].zero_()
        elif isinstance(m, nn.LayerNorm):
            torch.nn.init.ones_(m.weight); torch.nn.init.zeros_(m.bias)

    def get_model_size_mb(self):
        return sum(p.numel() * p.element_size() for p in self.parameters()) / (1024 * 1024)

    def forward(self, input_ids, attention_mask=None, evidence_mask=None):
        h = self.emb_drop(self.emb_norm(self.tok_emb(input_ids)))
        for layer in self.layers:
            h = layer(h, attention_mask, evidence_mask)
        h = self.final_norm(h)
        p = self.pooler(h[:, 0])
        return {
            "incident_logits": self.incident_head(p), "killchain_logits": self.killchain_head(p),
            "severity_logits": self.severity_head(p), "evidence_embeddings": self.evidence_head(p),
            "containment_logits": self.containment_head(p), "scope_logits": self.scope_head(p),
            "pooled_output": p, "last_hidden_state": h,
        }

    def predict(self, input_ids, attention_mask=None, evidence_mask=None):
        self.eval()
        with torch.no_grad():
            o = self.forward(input_ids, attention_mask, evidence_mask)
        ip = F.softmax(o["incident_logits"], -1)
        kp = F.softmax(o["killchain_logits"], -1)
        sp = F.softmax(o["severity_logits"], -1)
        return {
            "incident_type": ip.argmax(-1), "incident_conf": ip.max(-1).values,
            "kill_chain": kp.argmax(-1), "killchain_conf": kp.max(-1).values,
            "severity": sp.argmax(-1), "severity_conf": sp.max(-1).values,
            "evidence_embedding": o["evidence_embeddings"],
            "containment_urgent": (torch.sigmoid(o["containment_logits"]) > 0.5).int(),
            "containment_prob": torch.sigmoid(o["containment_logits"]),
            "scope_vectors": (torch.sigmoid(o["scope_logits"]) > 0.5).int(),
            "scope_probs": torch.sigmoid(o["scope_logits"]),
        }


class InvestigationMultiTaskLoss(nn.Module):
    def __init__(self, config, weights=None):
        super().__init__()
        self.w = weights or {"incident": 0.25, "killchain": 0.20, "severity": 0.15,
                             "evidence": 0.10, "containment": 0.15, "scope": 0.15}
        self.incident_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.kc_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.sev_loss = nn.CrossEntropyLoss(label_smoothing=0.05)
        self.contain_loss = nn.BCEWithLogitsLoss()
        self.scope_loss = nn.BCEWithLogitsLoss()
        self.temp = 0.07

    def contrastive(self, emb, labels):
        emb = F.normalize(emb, p=2, dim=-1)
        sim = torch.matmul(emb, emb.T) / self.temp
        B = labels.size(0)
        pos = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~torch.eye(B, dtype=torch.bool, device=labels.device)
        diag = ~torch.eye(B, dtype=torch.bool, device=labels.device)
        exp = torch.exp(sim) * diag.float()
        return -(torch.log((exp * pos.float()).sum(-1) / (exp.sum(-1) + 1e-8) + 1e-8)).mean()

    def forward(self, outputs, targets):
        L = {}
        if "incident_labels" in targets:
            L["incident"] = self.incident_loss(outputs["incident_logits"], targets["incident_labels"])
        if "killchain_labels" in targets:
            L["killchain"] = self.kc_loss(outputs["killchain_logits"], targets["killchain_labels"])
        if "severity_labels" in targets:
            L["severity"] = self.sev_loss(outputs["severity_logits"], targets["severity_labels"])
        if "evidence_labels" in targets:
            L["evidence"] = self.contrastive(outputs["evidence_embeddings"], targets["evidence_labels"])
        if "containment_labels" in targets:
            L["containment"] = self.contain_loss(outputs["containment_logits"], targets["containment_labels"].float())
        if "scope_labels" in targets:
            L["scope"] = self.scope_loss(outputs["scope_logits"], targets["scope_labels"].float())
        L["total"] = sum(self.w.get(n, 0.1) * l for n, l in L.items())
        return L
