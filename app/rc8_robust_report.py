"""Static offline report of actual confirmation results; no deployed UI changes."""
from html import escape


def render(d,s):
    def cell(v):return '<td>'+escape(str(v))+'</td>'
    def row(*v):return '<tr>'+''.join(cell(i) for i in v)+'</tr>'
    def bar(v,label,kind):
        return f'<div class="metric"><span>{escape(label)} {v:.4f}</span><div class="track"><div class="{kind}" style="width:{max(0,min(1,v))*100:.2f}%"></div></div></div>'
    def table(head,rows):
        return '<table><thead><tr>'+''.join('<th>'+escape(h)+'</th>' for h in head)+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table>'
    cards=[]; rows=[];cal=[];labelrows=[]; abst=[]
    for g,r in d['confirmation'].items():
        a=r['baseline'];b=r['robust'];p=r['paired'];lo,hi=p['interval99']
        cards.append(f'<section class="scenario"><h3>{escape(g)}</h3>'+bar(a['metrics']['macro_f1'],'RC8.6B','baseline')+bar(b['metrics']['macro_f1'],'RC8.6C','robust')+f'<p>Δ {p["delta"]:+.4f}; 99% CI [{lo:+.4f}, {hi:+.4f}]</p></section>')
        rows.append(row(g,a['metrics']['n'],f'{p["delta"]:+.4f}',f'[{lo:+.4f}, {hi:+.4f}]','Pass' if r['noninferiority'] else 'Fail','Pass' if r['brier_gate'] else 'Fail'))
        cal.append(row(g,f'{a["mean_brier"]:.4f}',f'{r["raw"]["mean_brier"]:.4f}',f'{b["mean_brier"]:.4f}',f'{b["mean_ece"]:.4f}'))
        for i,l in enumerate(b['metrics']['labels']):
            labelrows.append(row(g,l['name'],l['support'],f'{l["precision"]:.3f}',f'{l["recall"]:.3f}',f'{l["f1"]:.3f}',f'{a["metrics"]["labels"][i]["f1"]:.3f}'))
        for v in b['abstention']:
            fmt=lambda x:'N/A' if x is None else f'{x:.3f}'
            abst.append(row(g,v['margin'],fmt(v['label_acceptance']),fmt(v['conditional_accuracy']),fmt(v['complete_acceptance']),fmt(v['complete_exact_match'])))
    sensor=[row(v['count'],', '.join(v['duplicates']) or 'None',v['worst_delayed_rank'],v['worst_delayed_noise_rank'],f'{v["worst_delayed_min_singular"]:.3f}',v['from_start_rank']) for v in s['best_per_count']]
    gate='PASS — synthetic gate only' if d['promotion_gate']['passed'] else 'FAIL — do not promote'
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RC8.6C confirmation</title>'
        '<style>*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#1b2838;font:15px system-ui,sans-serif}main{max-width:1150px;margin:auto;padding:28px}h1{font-size:clamp(1.6rem,4vw,2.4rem);margin:0}h2{margin-top:2rem}p{line-height:1.5}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(245px,1fr));gap:16px}.scenario{background:white;border:1px solid #dce4ed;border-radius:10px;padding:16px}.track{height:12px;background:#e9eef4;border-radius:6px;overflow:hidden;margin:5px 0 12px}.track div{height:100%}.baseline{background:#71859d}.robust{background:#087c75}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;background:white}th,td{padding:9px 12px;border-bottom:1px solid #dce4ed;text-align:left;white-space:nowrap}th{background:#e7edf4}.gate{font-weight:700;background:white;border-left:5px solid #087c75;padding:14px}small{color:#53667b}</style>'
        '<main><h1>RC8.6C diagnostic confirmation</h1><p>Independent synthetic campaigns · no plant certification or deployed model change.</p>'
        f'<p class="gate">{gate}</p><p>Selected model: {escape(d["winner"]["model"])} | windows: {escape(d["winner"]["window"])}</p>'
        '<h2>Macro F1 by regime</h2><div class="grid">'+''.join(cards)+'</div>'
        '<h2>Confirmation gates</h2><div class="scroll">'+table(['Regime','Campaigns','Δ macro F1','99% CI','Noninferiority','Brier gate'],rows)+'</div>'
        '<h2>Probability calibration</h2><div class="scroll">'+table(['Regime','Baseline Brier','Raw Brier','Calibrated Brier','Calibrated ECE'],cal)+'</div>'
        '<h2>Per-fault classification</h2><div class="scroll">'+table(['Regime','Fault','Support','Precision','Recall','F1','Baseline F1'],labelrows)+'</div>'
        '<h2>Abstention tradeoff</h2><div class="scroll">'+table(['Regime','Margin','Label acceptance','Conditional accuracy','Whole-case acceptance','Whole-case exact match'],abst)+'</div>'
        '<h2>Hypothetical sensor layouts</h2><p>Best by duplicate count under delayed-onset local sensitivity. From-start confounding remains separately reported.</p><div class="scroll">'
        +table(['Duplicates','Channels','Worst rank','Noise-scaled rank','Worst singular value','From-start rank'],sensor)+'</div></main></html>')
