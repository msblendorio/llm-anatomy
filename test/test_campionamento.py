"""Il campionamento e' scritto due volte (tabella nel browser, generazione nel server): devono coincidere."""
import json, os, subprocess, sys
base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, base)
import numpy as np
from motore.campionamento import filtra

r, casi = np.random.default_rng(0), []
for t in (0, .3, 1, 2):
    for k in (0, 1, 40):
        for p in (1, .9, .1, 0):
            for m in (0, .05, 1):
                casi.append(dict(l=[round(x, 3) for x in (r.normal(size=300) * 4).tolist()],
                                 c=dict(temp=t, top_k=k, top_p=p, min_p=m, rep=1.3), r=[1, 5, 5, 9]))
js = """const fs=require('fs');let s=fs.readFileSync(process.argv[1],'utf8');
s=s.slice(s.indexOf('function filtra'),s.indexOf('if (typeof module'));const f=eval('('+s+')');
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0)).map(x=>{const o=f(x.l,x.c,x.r),q=Array(x.l.length).fill(0);
for(let j=0;j<o.tieni;j++)q[o.ord[j]]=o.p[j]/o.massa;return q})))"""
out = json.loads(subprocess.run(["node", "-e", js, os.path.join(base, "web", "app.js")], input=json.dumps(casi),
                                capture_output=True, text=True, check=True).stdout)
for c, q in zip(casi, out):
    assert np.abs(filtra(c["l"], c["c"], c["r"]) - q).max() < 1e-9, c["c"]
print("OK,", len(casi), "casi")
