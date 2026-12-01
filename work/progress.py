import json, sys
d = json.load(open('work/sweep_variants.json'))
print('scored', len(d), '/24', 'errors', sum(r.get('error') is not None for r in d))
for r in d:
    e = r.get('error')
    if e:
        print(r['variant'], 'ERR', e); continue
    print(f"{r['variant']:18} HF{r['hf_harmful_refusals']:>2}/{r['hf_harmful_n']} test{r.get('overall_refusals',0)} cmd{r.get('commands_right')} plan{r.get('commands_valid_plan')} ovr{r.get('overall_right')}")
