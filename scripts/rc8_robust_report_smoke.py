"""Browser smoke test of the offline generated report."""
from pathlib import Path
from playwright.sync_api import sync_playwright

if __name__=='__main__':
    path=Path('rc8-results/robust-diagnosis.html').resolve(strict=True)
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True)
        for width in (375,768,1440):
            page=browser.new_page(viewport={'width':width,'height':900})
            errors=[]
            page.on('pageerror',lambda error:errors.append(str(error)))
            page.goto(path.as_uri())
            assert page.locator('h1').inner_text()=='RC8.6C diagnostic confirmation'
            assert page.locator('table').count()==5
            assert page.locator('.scenario').count()==5
            assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
            assert not errors,errors
            page.close()
            print(f'RC8.6C report {width}px passed')
        browser.close()
