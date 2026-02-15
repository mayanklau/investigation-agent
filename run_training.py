"""CPU training run for InvestigationSLM validation."""
import sys, json, time, gc
import torch, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from data.generate_training_data import InvestigationDataGenerator
from model.tokenizer import InvestigationTokenizer
from model.investigation_slm import InvestigationSLM, InvestigationSLMConfig, InvestigationMultiTaskLoss
from training.train_slm import InvestigationDataset, compute_f1, compute_binary_f1, compute_auc_approx, compute_multilabel_f1
from torch.utils.data import DataLoader, random_split

print("=" * 70)
print("  InvestigationSLM Training — Agentic SOC v3 | Agent #4")
print("=" * 70)

print("\n[1] Generating investigation training data...")
gen = InvestigationDataGenerator(seed=42)
all_data = gen.generate_dataset()
np.random.seed(42)
idx = np.random.choice(len(all_data), size=2500, replace=False)
dataset = [all_data[i] for i in idx]
del all_data; gc.collect()
print(f"  Using {len(dataset):,} samples (CPU subsample)")

print("\n[2] Training tokenizer...")
tokenizer = InvestigationTokenizer(vocab_size=4096, min_frequency=2)
tokenizer.train([s["text"] for s in dataset], verbose=True)
vocab_sz = len(tokenizer.token_to_id)

print("\n[3] Initializing model...")
config = InvestigationSLMConfig(
    vocab_size=vocab_sz, hidden_size=192, num_hidden_layers=3,
    num_attention_heads=6, intermediate_size=768,
    max_position_embeddings=128, hidden_dropout_prob=0.1,
)
model = InvestigationSLM(config)
loss_fn = InvestigationMultiTaskLoss(config)
tp = sum(p.numel() for p in model.parameters())

max_len = 96
ds = InvestigationDataset(dataset, tokenizer, max_length=max_len)
n = len(ds); nt = int(0.8*n); nv = int(0.1*n); ne = n-nt-nv
tr, va, te = random_split(ds, [nt, nv, ne], generator=torch.Generator().manual_seed(42))

bs = 64
tr_dl = DataLoader(tr, batch_size=bs, shuffle=True)
va_dl = DataLoader(va, batch_size=128)
te_dl = DataLoader(te, batch_size=128)

opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.01)
epochs = 15; warmup = 25
total_s = len(tr_dl) * epochs
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s/max(1,warmup))*max(0.0, 0.5*(1+np.cos(np.pi*max(0,s-warmup)/max(1,total_s-warmup)))))

TK = ["incident_labels","killchain_labels","severity_labels","evidence_labels","containment_labels","scope_labels"]

print(f"\n[4] Training ({epochs} epochs, batch={bs}, seq={max_len}, params={tp:,})...\n")
best_f1, best_ep, pat = 0.0, 0, 0
Path("results").mkdir(exist_ok=True)

for ep in range(epochs):
    et = time.time(); model.train(); tl = 0; nb = 0
    for b in tr_dl:
        opt.zero_grad()
        o = model(b["input_ids"], b["attention_mask"])
        ls = loss_fn(o, {k: b[k] for k in TK}); ls["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); tl += ls["total"].item(); nb += 1

    model.eval(); vl = 0; vb = 0
    P = {k: [] for k in "ip il kp kl sp sl ep el cp cl scp scl".split()}
    with torch.no_grad():
        for b in va_dl:
            o = model(b["input_ids"], b["attention_mask"])
            ls = loss_fn(o, {k: b[k] for k in TK}); vl += ls["total"].item(); vb += 1
            P["ip"].append(o["incident_logits"].argmax(-1).numpy()); P["il"].append(b["incident_labels"].numpy())
            P["kp"].append(o["killchain_logits"].argmax(-1).numpy()); P["kl"].append(b["killchain_labels"].numpy())
            P["sp"].append(o["severity_logits"].argmax(-1).numpy()); P["sl"].append(b["severity_labels"].numpy())
            P["ep"].append(torch.norm(o["evidence_embeddings"],dim=-1).numpy()); P["el"].append(b["evidence_labels"].numpy())
            P["cp"].append((torch.sigmoid(o["containment_logits"])>0.5).int().numpy()); P["cl"].append(b["containment_labels"].numpy())
            P["scp"].append((torch.sigmoid(o["scope_logits"])>0.5).int().numpy()); P["scl"].append(b["scope_labels"].numpy())
    C = {k: np.concatenate(v) for k, v in P.items()}
    if1, ia = compute_f1(C["ip"], C["il"], 12)
    kf1, ka = compute_f1(C["kp"], C["kl"], 7)
    sf1, sa = compute_f1(C["sp"], C["sl"], 5)
    eauc = compute_auc_approx(C["ep"], (C["el"]<4).astype(int))
    cf1, ca = compute_binary_f1(C["cp"], C["cl"])
    scf1 = compute_multilabel_f1(C["scp"], C["scl"])
    elapsed = time.time()-et; star = ""
    if if1 > best_f1: best_f1 = if1; best_ep = ep; pat = 0; star = " ★"; torch.save({"epoch":ep,"model_state_dict":model.state_dict(),"config":config.__dict__}, "results/best_model.pt")
    else: pat += 1
    print(f"Ep {ep+1:2d}/{epochs} | Loss {tl/nb:.4f}/{vl/vb:.4f} | IncF1 {if1:.4f} | KcAcc {ka:.4f} | SevAcc {sa:.4f} | EvAUC {eauc:.4f} | ContF1 {cf1:.4f} | ScopeF1 {scf1:.4f} | {elapsed:.1f}s{star}")
    if pat >= 6: print(f"\n[Early stopping at epoch {ep+1}]"); break

print(f"\n{'='*70}\n  TEST RESULTS (Best epoch {best_ep+1})\n{'='*70}")
ckpt = torch.load("results/best_model.pt", weights_only=False); model.load_state_dict(ckpt["model_state_dict"]); model.eval()
P = {k: [] for k in "ip il kp kl sp sl ep el cp cl scp scl".split()}
with torch.no_grad():
    for b in te_dl:
        o = model(b["input_ids"], b["attention_mask"])
        P["ip"].append(o["incident_logits"].argmax(-1).numpy()); P["il"].append(b["incident_labels"].numpy())
        P["kp"].append(o["killchain_logits"].argmax(-1).numpy()); P["kl"].append(b["killchain_labels"].numpy())
        P["sp"].append(o["severity_logits"].argmax(-1).numpy()); P["sl"].append(b["severity_labels"].numpy())
        P["ep"].append(torch.norm(o["evidence_embeddings"],dim=-1).numpy()); P["el"].append(b["evidence_labels"].numpy())
        P["cp"].append((torch.sigmoid(o["containment_logits"])>0.5).int().numpy()); P["cl"].append(b["containment_labels"].numpy())
        P["scp"].append((torch.sigmoid(o["scope_logits"])>0.5).int().numpy()); P["scl"].append(b["scope_labels"].numpy())
C = {k: np.concatenate(v) for k, v in P.items()}
res = {}
res["inc_f1"],res["inc_acc"] = compute_f1(C["ip"],C["il"],12)
res["kc_f1"],res["kc_acc"] = compute_f1(C["kp"],C["kl"],7)
res["sv_f1"],res["sv_acc"] = compute_f1(C["sp"],C["sl"],5)
res["ev_auc"] = compute_auc_approx(C["ep"],(C["el"]<4).astype(int))
res["ct_f1"],res["ct_acc"] = compute_binary_f1(C["cp"],C["cl"])
res["sc_f1"] = compute_multilabel_f1(C["scp"],C["scl"])
for k,v in [("Incident Type F1","inc_f1"),("Incident Type Acc","inc_acc"),("Kill Chain F1","kc_f1"),("Kill Chain Acc","kc_acc"),("Severity F1","sv_f1"),("Severity Acc","sv_acc"),("Evidence AUC","ev_auc"),("Containment F1","ct_f1"),("Containment Acc","ct_acc"),("Scope F1","sc_f1")]:
    print(f"  {k:30s} {res[v]:.4f}")
results = {"model":{"name":"InvestigationSLM-v3","params":tp},"test_results":res}
with open("results/training_results.json","w") as f: json.dump(results, f, indent=2)
print(f"\n[Saved results/training_results.json]")
