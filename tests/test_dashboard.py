from fastapi.testclient import TestClient
from app.main import app
client=TestClient(app)
def test_dashboard():
    r=client.get('/'); assert r.status_code==200 and 'Centro de operación térmica' in r.text

def test_demo():
    d=client.get('/static/demo.json').json(); assert len(d['history'])==720; assert len(d['forecast']['features'])==46
    assert client.post('/v1/forecast',json=d['forecast']).status_code==200
    assert client.post('/v1/soft-sensor',json=d['measurements']).status_code==200

def test_assets():
    for p in ['style.css','dashboard.js','template.csv']: assert client.get('/static/'+p).status_code==200
