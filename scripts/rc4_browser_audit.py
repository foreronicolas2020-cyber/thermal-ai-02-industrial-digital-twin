"""Cross-language numerical parity, stale-export, responsive and cross-browser tests."""
import json, math
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
ROOT=Path(__file__).resolve().parents[1]
fixtures=json.loads((ROOT/'public-demo/parity.json').read_text())
def compare(actual, expected, keys=None):
    if isinstance(expected, bool) or expected is None or isinstance(expected,str):
        assert actual==expected,(actual,expected)
    elif isinstance(expected,(int,float)):
        assert math.isclose(actual,expected,rel_tol=1e-8,abs_tol=1e-8),(actual,expected)
    elif isinstance(expected,list):
        assert len(actual)==len(expected)
        for a,b in zip(actual,expected): compare(a,b)
    elif isinstance(expected,dict):
        for k in (keys or expected.keys()): compare(actual[k],expected[k])
with sync_playwright() as p:
    for browser_type in [p.chromium,p.firefox,p.webkit]:
        with browser_type.launch() as browser:
            for width in [390,768,1440]:
                page=browser.new_page(viewport={'width':width,'height':900},accept_downloads=True)
                errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto('http://127.0.0.1:8080/')
                expect(page.locator('#sensorOut')).to_contain_text('U estimado')
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1'),browser_type.name
                if width==1440:
                    for item in fixtures['sensor']:
                        compare(page.evaluate('(x)=>ThermalParity.estimate(x)',item['input']),item['expected'])
                    for item in fixtures['economics']:
                        compare(page.evaluate('(x)=>ThermalParity.optimize(x)',item['input']),item['expected'],['best','baseline_75'])
                    for item in fixtures['forecast']:
                        actual=page.evaluate('(x)=>ThermalInference.predict(x.input,x.scheduled,THERMAL_MODEL)',item)
                        for a,b in zip(actual,item['expected']):
                            compare(a,b,['horizon_h','physics_U','predicted_U','clipped','mode','usable_for_decision','interval_95','scenario_envelope','shift_empirical_interval','screening_envelope'])
                            compare(a['ood'],b['ood'],['flag','score','threshold','features','kinetic_estimate_h_inv'])
                    for item in fixtures['history']:
                        actual=page.evaluate("(r)=>ThermalHistory.calculate(r,THERMAL_MODEL,false)",item['rows'])
                        compare(actual,item['expected'],['age_h','sensor','U_ewm','U_nominal_95_interval'])
                        compare(actual['features'],item['features'])
                        if item['expected']['forecast'] is None:
                            assert actual['forecast'] is None
                        else:
                            for a,b in zip(actual['forecast'],item['expected']['forecast']):
                                compare(a,b,['horizon_h','physics_U','predicted_U','usable_for_decision','interval_95','screening_envelope'])
                    page.locator('#historyExample').click()
                    expect(page.locator('#historyOut')).to_contain_text('201')
                    expect(page.locator('#historyPlot polyline')).to_have_count(1)
                    # RC7.2 independent analytical PSI and UI dependency invalidation
                    drift=page.evaluate("""()=>{const ref={n:100,features:[{name:'x',edges:[0],counts:[50,50],n:100,min:-1,max:1}]};return [ThermalDrift.monitor(ref,Array.from({length:100},(_,i)=>({x:i<50?-1:1}))),ThermalDrift.monitor(ref,Array.from({length:100},()=>({x:2})))]}""")
                    compare(drift[0]['results'][0]['psi'],0)
                    p=.5; q=.5/101
                    compare(drift[1]['results'][0]['psi'],(q-p)*math.log(q/p)+(1-q-p)*math.log((1-q)/p))
                    compare(drift[1]['results'][0]['reference_outside_fraction'],1)
                    assert drift[1]['results'][0]['status']=='review'
                    page.locator('#driftForm button').click()
                    expect(page.locator('#driftOut tbody tr')).to_have_count(10)
                    page.locator('#historyFile').set_input_files({'name':'bad.csv','mimeType':'text/csv','buffer':b'timestamp,wrong\\n2025-01-01,1'})
                    page.locator('#historyForm button[type=submit], #historyForm button:not([type])').click()
                    expect(page.locator('#historyError')).not_to_be_empty()
                    expect(page.locator('#driftOut')).to_contain_text('Recalcula')
                    # RC6 inverse-design roundtrip and thermodynamic rejection.
                    inv=page.evaluate("()=>ThermalDecision.inverse({mh:8,mc:10,cpH:4180,cpC:4180,hi:90,ci:25,u:500,target:55})")
                    compare(inv['Q_kW'],10*4180*30/1000)
                    compare(inv['hot_out_C'],90-10*30/8)
                    e=10*30/(8*65); cr=.8
                    compare(inv['area_m2'], -math.log((1-e)/(1-e*cr))/(1-cr)*8*4180/500)
                    assert page.evaluate("()=>{try{ThermalDecision.inverse({mh:8,mc:10,cpH:4180,cpC:4180,hi:90,ci:25,u:500,target:90});return false}catch(e){return true}}")
                    opt=page.evaluate("()=>ThermalDecision.optimize({price:.06,cleanCost:3000,downtimeCost:100,stopHours:8,k:.0008,limit:450,minDays:7,maxDays:120,recovery:.9})")
                    feasible=[r for r in opt['rows'] if r['feasible']]
                    assert feasible and opt['best']['annual_cost_usd']==min(r['annual_cost_usd'] for r in feasible)
                    def dominates(a,b):
                        x=(a['annual_cost_usd'],a['lost_MWh'],-a['availability_pct']); y=(b['annual_cost_usd'],b['lost_MWh'],-b['availability_pct'])
                        return all(i<=j for i,j in zip(x,y)) and any(i<j for i,j in zip(x,y))
                    assert [r for r in feasible if not any(dominates(a,r) for a in feasible)]==opt['pareto']
                    for row in opt['rows']:
                        compare(row['annual_cost_usd'],row['lost_MWh']*1000*.06+row['annual_cleanings']*(3000+8*100))
                        compare(row['availability_pct'],100*row['days']*24/(row['days']*24+8))
                    sim=page.evaluate("()=>ThermalDecision.simulate({hours:336,k:.0008,cleanEvery:168,recovery:.9,flowChange:.8,changeHour:96,drift:0,initialRf:0})")
                    assert len(sim['rows'])==337
                    for row in sim['rows']:
                        compare(row['true_U'],row['sensor_U'])
                        compare(row['Q_kW'],row['mh']*4180*(90-row['hot_out_C'])/1000)
                    compare(sim['rows'][168]['Rf'],.1*.0012*(1-math.exp(-.0008*168)))
                    assert sum(r['cleaning'] for r in sim['rows'])==2
                    for id_,label in [('inverse','Área requerida'),('pareto','Costo mínimo'),('simulator','U verdadero final')]:
                        page.locator('#'+id_+' button').click()
                        expect(page.locator('#'+id_+'Out')).to_contain_text(label)
                    page.locator('#inverse input[name=target]').fill('56')
                    expect(page.locator('#inverseOut')).to_contain_text('Recalcula')
                    # RC7 deterministic diagnostic benchmark, causal prefix invariance.
                    benchmark=page.evaluate("()=>ThermalDiagnostics.benchmark()")
                    assert len(benchmark)==4
                    assert not any(benchmark[0]['alerts'].values()),benchmark
                    assert all(r['detected'] for r in benchmark[1:]),benchmark
                    assert all(r['pre_event_alerts']==0 for r in benchmark),benchmark
                    diag=page.evaluate("""()=>{const rows=ThermalDecision.simulate({hours:336,k:.0008,cleanEvery:0,recovery:.9,flowChange:.8,changeHour:96,drift:.01,initialRf:0}).rows;return [ThermalDiagnostics.assess(rows).results.slice(0,150),ThermalDiagnostics.assess(rows.slice(0,150)).results]}""")
                    compare(diag[0],diag[1])
                    page.locator('#diagnostics button:not([type])').click()
                    expect(page.locator('#diagnosticsOut')).to_contain_text('Alertas de balance')
                    page.locator('#diagnosticBenchmark').click()
                    expect(page.locator('#diagnosticsOut tbody tr')).to_have_count(4)
                    page.locator('#simulator input[name=drift]').fill('.006')
                    expect(page.locator('#diagnosticsOut')).to_contain_text('Recalcula')
                    page.locator('#simulator button').click()
                    # Independent analytical equal-capacity and laminar-pipe case.
                    design=page.evaluate("""()=>ThermalDesign.calculate({area:10,u:100,cpH:4000,cpC:4000,mh:.01,mc:.01,hi:80,ci:20,rhoH:1000,rhoC:1000,muH:.001,muC:.001,dH:.1,dC:.1,lH:10,lC:10,rough:0,minorH:0,minorC:0,eta:.5,price:.1,hours:1000})""")
                    compare(design['Q_kW'],40*(25/26)*60/1000)
                    compare(design['hot']['dp_Pa'],128*.001*10*(.01/1000)/(math.pi*.1**4))
                    compare(design['annual_pump_cost_usd'],2*design['hot']['dp_Pa']*.01/1000/.5/1000*1000*.1)
                    expect(page.locator('#designOut')).to_contain_text('Potencia térmica')
                    page.locator('#design input[name=area]').fill('90')
                    expect(page.locator('#designOut')).to_contain_text('Recalcula')
                    page.locator('#sensor input[name=mh]').fill('9')
                    expect(page.locator('#sensorOut')).to_contain_text('Recalcula')
                    with page.expect_download() as d: page.locator('#export').click()
                    report=json.loads(Path(d.value.path()).read_text())
                    assert 'sensor' not in report and 'design' not in report and 'history' not in report and 'inverse' not in report
                    assert 'pareto' in report and 'simulator' in report and 'drift' not in report
                    assert len(report['provenance']['model_sha256'])==64
                    page.locator('#reset').click()
                    page.locator('details summary').click()
                    page.locator('#liveForecast button').click()
                    expect(page.locator('#liveOut tbody tr')).to_have_count(3)
                assert not errors,errors
                page.close()
            print(browser_type.name, 'passed parity and 3 viewports')
