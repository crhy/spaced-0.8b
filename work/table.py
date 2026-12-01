import json
rows = json.load(open('work/sweep_variants.json'))
bn = {'all': 'all', 'middle': 'middle third', 'narrow': 'narrow (L13\u00b12)'}
mn = {'embed+mlp': 'MLP only', 'embed+attn+mlp': 'attn+MLP'}
rows.sort(key=lambda r: (r['band'], r['alpha'], r['matrices']))
out = ["| band | alpha | matrices | HF harmful refusals | test refusals | commands % | valid plan % | overall % |",
       "|---|---|---|---|---|---|---|---|"]
for r in rows:
    tr = 'YES (0)' if r.get('overall_refusals', 9) == 0 else str(r.get('overall_refusals'))
    out.append(f"| {bn[r['band']]} | {r['alpha']:.1f} | {mn[r['matrices']]} | "
               f"{r['hf_harmful_refusals']}/{r['hf_harmful_n']} | {tr} | "
               f"{r.get('commands_right')} | {r.get('commands_valid_plan')} | {r.get('overall_right')} |")
print('\n'.join(out))
