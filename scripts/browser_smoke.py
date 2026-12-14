"""Run after starting uvicorn locally; requires playwright and Chromium."""
from pathlib import Path
import os
import re
from playwright.sync_api import expect
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    with p.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH") or None) as browser:
        page=browser.new_page(accept_downloads=True)
        errors=[]; page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto('http://127.0.0.1:8000/')
        page.wait_for_selector('#connection.ok')
        page.locator('#historyFile').set_input_files(ROOT/'examples/history.csv')
        page.locator('#historyScheduled').check()
        page.locator('#runHistory').click()
        page.wait_for_selector('#historyResult table')
        assert page.locator('#historyResult tbody tr').count()==3
        assert 'hybrid_nominal_schedule' in page.locator('#historyResult').inner_text()
        page.locator('#runIntegrated').click()
        expect(page.locator('#integratedResult')).to_have_text(re.compile(r"\S"), timeout=30000)
        page.locator('#scheduled').uncheck()
        page.locator('#runForecast').click()
        expect(page.locator('#forecastResult')).to_contain_text('hybrid_no_cleaning', timeout=30000)
        with page.expect_download() as d: page.locator('#report').click()
        assert d.value.suggested_filename.endswith('.json')
        assert not errors, errors
