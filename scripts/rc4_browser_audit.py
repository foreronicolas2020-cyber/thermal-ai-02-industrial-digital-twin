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
                    page.locator('#historyFile').set_input_files({'name':'bad.csv','mimeType':'text/csv','buffer':b'timestamp,wrong\\n2025-01-01,1'})
                    page.locator('#historyForm button[type=submit], #historyForm button:not([type])').click()
                    expect(page.locator('#historyError')).not_to_be_empty()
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
                    assert 'sensor' not in report and 'design' not in report and 'history' not in report
                    assert len(report['provenance']['model_sha256'])==64
                    page.locator('#reset').click()
                    page.locator('details summary').click()
                    page.locator('#liveForecast button').click()
                    expect(page.locator('#liveOut tbody tr')).to_have_count(3)
                assert not errors,errors
                page.close()
            print(browser_type.name, 'passed parity and 3 viewports')
