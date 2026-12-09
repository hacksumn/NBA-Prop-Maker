from pathlib import Path
from playwright.sync_api import sync_playwright
root = Path(__file__).resolve().parents[2]
with sync_playwright() as p:
    browser = p.chromium.launch(channel='msedge', headless=True, timeout=15000)
    page = browser.new_page(viewport={'width':1440,'height':1000})
    errors=[]
    page.on('pageerror',lambda error:errors.append(str(error)))
    page.goto((root/'output/dashboard_pro.html').as_uri(),wait_until='domcontentloaded')
    assert page.locator('#view-overview .kpi .lab').first.text_content()=='Picks record'
    assert page.locator('#view-overview .kpi .val').first.text_content()=='152–95'
    assert page.locator('#view-overview .kpi .lab').all_text_contents().count('Picks record')==1
    assert 'top-10 confidence cards recovered from saved pregame snapshots since Nov 25' in page.locator('#view-overview').inner_text()
    assert page.evaluate('window.__DASH__.scopes.season.series.days.slice(-1)[0].cum_w')==152
    assert page.evaluate('window.__DASH__.scopes.season.series.days.slice(-1)[0].cum_l')==95
    for width in (1440,390):
        page.set_viewport_size({'width':width,'height':1000})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.screenshot(path=str(root/f'output/dashboard_checks/top10_record_20261203_{width}.png'))
    page.evaluate("location.hash='perf'")
    page.wait_for_selector('#view-perf.on')
    assert page.locator('#view-perf .kpi .val').first.text_content()=='152–95'
    assert page.locator('#view-perf .kpi .lab').all_text_contents().count('Picks record')==1
    page.evaluate("location.hash='today'")
    page.wait_for_selector('#view-today.on')
    assert page.locator('#td-cards .pcard').count()==10
    confidence=page.evaluate('window.__DASH__.today.picks.map(p=>p.conf)')
    assert confidence==sorted(confidence,reverse=True)
    assert page.evaluate('window.__DASH__.scopes.season.summary.pending')==10
    assert not errors,errors
    browser.close()
print('PASS: one 152–95 record on Overview/Results; chart matches, saved snapshot recovery labeled, desktop/mobile fit, no JS errors.')
