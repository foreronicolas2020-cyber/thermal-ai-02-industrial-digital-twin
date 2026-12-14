"""Browser acceptance test for the static public demonstration."""
import re
from playwright.sync_api import sync_playwright, expect
with sync_playwright() as p:
    with p.chromium.launch() as browser:
        page=browser.new_page(accept_downloads=True)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto('http://127.0.0.1:8080/')
        expect(page.locator('#sensorOut')).to_contain_text('U estimado')
        expect(page.locator('#scenario option')).to_have_count(4)
        expect(page.locator('#forecastOut tbody tr')).to_have_count(3)
        expect(page.locator('#economicOut')).to_contain_text('27')
        page.locator('#scenario').select_option('3')
        expect(page.locator('#decision')).to_contain_text('5 días')
        page.locator('#sensor input[name=ho]').fill('95')
        page.locator('#sensor button').click()
        expect(page.locator('#sensorError')).not_to_be_empty()
        page.locator('#reset').click()
        expect(page.locator('#sensorOut')).to_contain_text('U estimado')
        with page.expect_download() as d: page.locator('#export').click()
        assert d.value.suggested_filename.endswith('.json')
        assert not errors,errors
