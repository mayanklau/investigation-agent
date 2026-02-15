"""
Investigation Training Data Generator
Agentic SOC v3 | Agent #4: Investigation
Generates: incident timelines, evidence artifacts, forensic findings,
scope assessments, containment decisions across 12 incident types.
"""
import random
from datetime import datetime, timedelta


class InvestigationDataGenerator:
    INCIDENT_TYPES = ["data_breach","apt_intrusion","ransomware_attack","insider_threat",
                      "credential_compromise","supply_chain_attack","ddos_attack",
                      "web_application_attack","malware_outbreak","phishing_campaign",
                      "cryptojacking","business_email_compromise"]
    THREAT_ACTORS = ["APT28","APT29","APT41","Lazarus","Turla","Sandworm","FIN7","Kimsuky","REvil","Conti","LockBit","BlackCat"]
    TOOLS = ["Cobalt Strike","Metasploit","Mimikatz","Empire","Sliver","Brute Ratel","BloodHound","SharpHound","Rubeus","Impacket"]
    PROCESSES = ["powershell.exe","cmd.exe","rundll32.exe","svchost.exe","wscript.exe","cscript.exe","mshta.exe","certutil.exe","bitsadmin.exe","regsvr32.exe"]

    def __init__(self, seed=42):
        random.seed(seed)
        self.base = datetime(2025, 11, 15, 8, 0, 0)

    def _ip(self): return f"{random.randint(1,223)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"
    def _priv_ip(self): return f"10.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"
    def _ts(self): return (self.base + timedelta(hours=random.uniform(-720, 0))).strftime("%Y-%m-%dT%H:%M:%SZ")
    def _host(self): return f"{random.choice(['WS','SRV','DC','WEB','DB','APP','FW','MX'])}-{random.randint(1,50)}.corp.local"
    def _user(self): return random.choice(["jsmith","admin","svc_backup","domain_admin","helpdesk","kbrown","mwilson","testuser","cjones","dlee"])
    def _hash(self): return ''.join(random.choices('abcdef0123456789', k=32))

    def _scope_vec(self, inc_idx):
        v = [0]*10
        scope_map = {0:[0,3,8],1:[0,1,2,6,7,9],2:[0,1,3,7],3:[0,3,8],4:[0,9],
                     5:[1,4,6],6:[2],7:[4,5],8:[1,7],9:[0,3],10:[1,5],11:[0,3,8]}
        for s in scope_map.get(inc_idx, [0]): v[s] = 1
        if random.random() < 0.3: v[random.randint(0,9)] = 1
        return v

    def generate_data_breach_investigation(self, contained=False):
        cat = 0; kc = random.choice([5,6]); sev = random.choice([0,1])
        records = random.choice(["10K","50K","250K","1M","5M"])
        method = random.choice(["SQL injection","stolen credentials","insider access","misconfigured S3","API exploit"])
        data_type = random.choice(["PII","financial records","healthcare PHI","credentials","trade secrets"])
        text = (
            f"[INVESTIGATION] Data breach — {records} {data_type} records exposed via {method}. "
            f"Source: {self._priv_ip()} → {self._ip()}. Affected host: {self._host()}. "
            f"Timeline: initial access {self._ts()}, exfiltration detected {self._ts()}. "
            f"Severity: {['CRITICAL','HIGH'][sev]}. Kill chain: {'actions on objectives' if kc==6 else 'C2'}. "
            f"{'Containment complete. Eradication in progress.' if contained else 'Active breach — immediate containment required.'} "
            f"{'Data exfiltrated to external IP.' if not contained else 'Exfiltration channel blocked.'} "
            f"Evidence: {random.choice(['DLP alert','network flow','audit log','SIEM correlation'])}."
        )
        return {"text": text, "incident_label": cat, "killchain_label": kc, "severity_label": sev,
                "evidence_label": random.randint(0,7), "containment_label": 0 if contained else 1,
                "scope_labels": self._scope_vec(cat), "category": "data_breach"}

    def generate_apt_investigation(self):
        cat = 1; kc = random.randint(0,6); sev = 0
        actor = random.choice(self.THREAT_ACTORS[:6])
        tool = random.choice(self.TOOLS[:4])
        dwell = random.choice([7,14,30,60,120,180])
        text = (
            f"[INVESTIGATION] APT intrusion — attributed to {actor}. "
            f"Tooling: {tool}. Dwell time: {dwell} days. "
            f"Initial vector: {random.choice(['spearphishing','supply chain','zero-day exploit','VPN compromise'])}. "
            f"Lateral movement: {self._priv_ip()} → {self._priv_ip()} via {random.choice(['SMB','RDP','WMI','PsExec'])}. "
            f"Persistence: {random.choice(['scheduled task','registry run key','DLL sideload','WMI subscription'])}. "
            f"C2: {self._ip()}:{random.choice([443,8443,80,8080])} ({random.choice(['HTTPS beacon','DNS tunnel','custom protocol'])}). "
            f"Kill chain phase: {['recon','weaponization','delivery','exploitation','installation','C2','actions'][kc]}. "
            f"Severity: CRITICAL. Affected: {random.randint(3,50)} hosts, {random.randint(1,20)} users. "
            f"Evidence: memory dump, PCAP, event logs, {tool} artifacts."
        )
        return {"text": text, "incident_label": cat, "killchain_label": kc, "severity_label": sev,
                "evidence_label": random.randint(0,7), "containment_label": 1,
                "scope_labels": self._scope_vec(cat), "category": "apt"}

    def generate_ransomware_investigation(self, contained=False):
        cat = 2; kc = 6; sev = 0
        family = random.choice(["LockBit 3.0","BlackCat/ALPHV","Cl0p","Royal","Play","Akira","Black Basta"])
        encrypted = random.randint(5,500)
        ransom = random.choice(["$500K","$1M","$2.5M","$5M","$10M"])
        text = (
            f"[INVESTIGATION] Ransomware — {family}. "
            f"Encrypted systems: {encrypted}. Ransom demand: {ransom}. "
            f"Entry: {random.choice(['phishing','RDP brute force','VPN exploit','supply chain'])}. "
            f"Lateral: {random.choice(['PsExec','GPO deployment','SMB worm','WMI'])}. "
            f"Timeline: breach {self._ts()}, encryption started {self._ts()}. "
            f"{'Contained — isolated affected segments.' if contained else 'ACTIVE ENCRYPTION — immediate isolation required.'} "
            f"Severity: CRITICAL. Kill chain: actions on objectives. "
            f"Backups: {random.choice(['intact','compromised','partial'])}. "
            f"Evidence: ransom note, encrypted samples, event logs, {random.choice(self.TOOLS[:3])} beacon."
        )
        return {"text": text, "incident_label": cat, "killchain_label": kc, "severity_label": sev,
                "evidence_label": random.randint(0,7), "containment_label": 0 if contained else 1,
                "scope_labels": self._scope_vec(cat), "category": "ransomware"}

    def generate_insider_investigation(self):
        cat = 3; kc = 6; sev = random.choice([0,1])
        action = random.choice(["mass file download","unauthorized DB export","email forwarding rule","USB exfiltration","cloud upload","code repository clone"])
        user = self._user()
        text = (
            f"[INVESTIGATION] Insider threat — user {user}. "
            f"Action: {action}. Source: {self._priv_ip()} ({self._host()}). "
            f"Data volume: {random.choice(['500MB','2GB','10GB','50GB'])}. "
            f"{'Terminated employee — account still active.' if random.random()<0.4 else 'Active employee — anomalous behavior pattern.'} "
            f"Timeline: first suspicious activity {self._ts()}, escalated {self._ts()}. "
            f"Severity: {['CRITICAL','HIGH'][sev]}. Evidence: DLP alert, UEBA anomaly, {random.choice(['access logs','file audit','email logs'])}."
        )
        return {"text": text, "incident_label": cat, "killchain_label": kc, "severity_label": sev,
                "evidence_label": random.randint(0,7), "containment_label": 1,
                "scope_labels": self._scope_vec(cat), "category": "insider"}

    def generate_credential_compromise(self):
        cat = 4; kc = random.choice([3,4,5]); sev = random.choice([0,1,2])
        method = random.choice(["password spray","credential stuffing","Mimikatz","DCSync","Kerberoasting","phished credentials","leaked DB"])
        accounts = random.randint(1,100)
        text = (
            f"[INVESTIGATION] Credential compromise — {accounts} accounts via {method}. "
            f"{'Privileged accounts affected.' if random.random()<0.4 else 'Standard user accounts.'} "
            f"Source: {self._ip() if 'phish' in method or 'leaked' in method else self._priv_ip()}. "
            f"Event ID: {random.choice([4624,4625,4648,4672,4768,4769])}. "
            f"{'MFA bypass detected.' if random.random()<0.3 else ''} "
            f"Severity: {['CRITICAL','HIGH','MEDIUM'][sev]}. "
            f"Evidence: authentication logs, {method} artifacts, timeline correlation."
        )
        return {"text": text, "incident_label": cat, "killchain_label": kc, "severity_label": sev,
                "evidence_label": random.randint(0,7), "containment_label": 1 if sev < 2 else 0,
                "scope_labels": self._scope_vec(cat), "category": "credential"}

    def generate_phishing_investigation(self):
        cat = 9; kc = random.choice([2,3]); sev = random.choice([1,2])
        clicked = random.randint(1,30); total = random.randint(clicked, 500)
        text = (
            f"[INVESTIGATION] Phishing campaign — {total} recipients, {clicked} clicked. "
            f"Payload: {random.choice(['credential harvester','macro document','ISO dropper','HTML smuggling'])}. "
            f"Sender: {random.choice(['spoofed exec','compromised partner','lookalike domain'])}. "
            f"Subject: '{random.choice(['Urgent: Invoice','Shared Document','Password Reset','Meeting Update'])}'. "
            f"{'Malware delivered to {0} endpoints.'.format(random.randint(1,clicked)) if random.random()<0.5 else 'No malware — credential harvesting only.'} "
            f"Severity: {['CRITICAL','HIGH','MEDIUM'][sev]}. "
            f"Evidence: email headers, URL analysis, sandbox report, user reports."
        )
        return {"text": text, "incident_label": cat, "killchain_label": kc, "severity_label": sev,
                "evidence_label": random.randint(0,7), "containment_label": 1 if clicked > 5 else 0,
                "scope_labels": self._scope_vec(cat), "category": "phishing"}

    def generate_web_attack_investigation(self):
        cat = 7; kc = random.choice([3,4]); sev = random.choice([1,2])
        attack = random.choice(["SQL injection","XSS","RCE","SSRF","path traversal","deserialization","command injection"])
        text = (
            f"[INVESTIGATION] Web application attack — {attack} on {self._host()}. "
            f"Attacker: {self._ip()}. Target: {random.choice(['/api/v1/users','/admin','/upload','/search'])}. "
            f"{'Successful exploitation — shell access obtained.' if random.random()<0.4 else 'Attack blocked by WAF — investigating bypass attempts.'} "
            f"Severity: {['CRITICAL','HIGH','MEDIUM'][sev]}. "
            f"Evidence: WAF logs, application logs, PCAP, {random.choice(['webshell','backdoor','defacement'])} artifacts."
        )
        return {"text": text, "incident_label": cat, "killchain_label": kc, "severity_label": sev,
                "evidence_label": random.randint(0,7), "containment_label": 1 if sev < 2 else 0,
                "scope_labels": self._scope_vec(cat), "category": "web_attack"}

    def generate_malware_investigation(self):
        cat = 8; kc = random.choice([3,4,5]); sev = random.choice([0,1])
        family = random.choice(["Emotet","TrickBot","QakBot","IcedID","BumbleBee","Raspberry Robin","AsyncRAT","RemcosRAT"])
        affected = random.randint(1,50)
        text = (
            f"[INVESTIGATION] Malware outbreak — {family}, {affected} hosts. "
            f"Vector: {random.choice(['email attachment','drive-by download','USB','lateral spread'])}. "
            f"Process: {random.choice(self.PROCESSES)} → suspicious child. Hash: {self._hash()}. "
            f"Persistence: {random.choice(['scheduled task','registry','service','startup folder'])}. "
            f"{'C2 active: ' + self._ip() + ':' + str(random.choice([443,8443,80])) if random.random()<0.6 else 'C2 not yet established.'} "
            f"Severity: {['CRITICAL','HIGH'][sev]}. "
            f"Evidence: EDR alerts, memory analysis, {family} IOCs, process tree."
        )
        return {"text": text, "incident_label": cat, "killchain_label": kc, "severity_label": sev,
                "evidence_label": random.randint(0,7), "containment_label": 1,
                "scope_labels": self._scope_vec(cat), "category": "malware"}

    def generate_bec_investigation(self):
        cat = 11; kc = 6; sev = random.choice([0,1])
        amount = random.choice(["$25K","$100K","$500K","$1.2M","$3M"])
        text = (
            f"[INVESTIGATION] Business email compromise — {amount} wire transfer. "
            f"Compromised: {self._user()}@corp.local. Method: {random.choice(['inbox rule','OAuth token','session hijack','MFA fatigue'])}. "
            f"Target: {random.choice(['vendor payment','payroll redirect','executive impersonation','invoice fraud'])}. "
            f"{'Funds recovered.' if random.random()<0.2 else 'Funds transferred to adversary account.'} "
            f"Severity: {['CRITICAL','HIGH'][sev]}. "
            f"Evidence: email audit logs, sign-in logs, mailbox rules, financial transaction records."
        )
        return {"text": text, "incident_label": cat, "killchain_label": kc, "severity_label": sev,
                "evidence_label": random.randint(0,7), "containment_label": 1,
                "scope_labels": self._scope_vec(cat), "category": "bec"}

    def generate_false_alarm_investigation(self):
        templates = [
            (f"[INVESTIGATION] False alarm — EDR alert on {self._host()}. Benign admin activity: {self._user()} running maintenance scripts. Severity: INFO. No containment needed.", 4),
            (f"[INVESTIGATION] False alarm — SIEM correlation triggered by legitimate bulk email campaign. No threat. Severity: INFO.", 4),
            (f"[INVESTIGATION] Benign — vulnerability scanner {self._priv_ip()} triggered IDS alerts. Authorized scan per change ticket. Severity: INFO.", 4),
        ]
        text, sev = random.choice(templates)
        sv = [0]*10
        return {"text": text, "incident_label": random.randint(0,11), "killchain_label": 0,
                "severity_label": sev, "evidence_label": random.randint(0,7),
                "containment_label": 0, "scope_labels": sv, "category": "false_alarm"}

    def generate_dataset(self):
        ds = []
        gens = [
            ("Data breach active", lambda: self.generate_data_breach_investigation(False), 1200),
            ("Data breach contained", lambda: self.generate_data_breach_investigation(True), 600),
            ("APT intrusion", self.generate_apt_investigation, 1500),
            ("Ransomware active", lambda: self.generate_ransomware_investigation(False), 1000),
            ("Ransomware contained", lambda: self.generate_ransomware_investigation(True), 500),
            ("Insider threat", self.generate_insider_investigation, 1000),
            ("Credential compromise", self.generate_credential_compromise, 1200),
            ("Phishing campaign", self.generate_phishing_investigation, 1000),
            ("Web attack", self.generate_web_attack_investigation, 800),
            ("Malware outbreak", self.generate_malware_investigation, 1200),
            ("BEC", self.generate_bec_investigation, 800),
            ("False alarms", self.generate_false_alarm_investigation, 2200),
        ]
        for name, fn, count in gens:
            print(f"[InvestigationDataGen] Generating {name}...")
            for _ in range(count): ds.append(fn())
        random.shuffle(ds)
        urgent = sum(1 for d in ds if d["containment_label"] == 1)
        print(f"[InvestigationDataGen] Total: {len(ds):,} | Urgent: {urgent:,} | Monitor: {len(ds)-urgent:,}")
        return ds
