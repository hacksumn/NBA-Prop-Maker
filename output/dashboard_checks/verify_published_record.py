import argparse,json
from pathlib import Path
from playwright.sync_api import sync_playwright
parser=argparse.ArgumentParser();parser.add_argument('--url');args=parser.parse_args()
root=Path(__file__).resolve().parents[2]
with sync_playwright() as p:
    browser=p.chromium.launch(channel='msedge',headless=True,timeout=15000)
    page=browser.new_page(viewport={'width':1440,'height':1000})
    errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
    url=args.url or (root/'output/dashboard_pro.html').as_uri()
    response=page.goto(url,wait_until='domcontentloaded',timeout=30000)
    page.wait_for_selector('#view-overview .kpi')
    assert page.locator('#view-overview .kpi .lab').first.text_content()=='Published picks record'
    assert page.locator('#view-overview .kpi .val').first.text_content()=='105–76'
    text=page.locator('#view-overview').inner_text()
    assert 'Published cards end Nov 24' in text
    assert 'Reconstructed top-10 candidate results and replacement experiments are excluded' in text
    data=page.evaluate('window.__DASH__')
    assert (data['scopes']['season']['summary']['w'],data['scopes']['season']['summary']['l'],data['scopes']['season']['summary']['pending'])==(105,76,0)
    assert (data['scopes']['season']['series']['days'][-1]['cum_w'],data['scopes']['season']['series']['days'][-1]['cum_l'])==(105,76)
    assert sum(row['d']>='2026-10-26' for row in data['picks'])==190
    for width in (1440,390):
        page.set_viewport_size({'width':width,'height':1000})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=str(root/f"output/dashboard_checks/{'hosted' if args.url else 'local'}_published_record_20261203_{width}.png"))
    page.evaluate("location.hash='perf'");page.wait_for_selector('#view-perf.on')
    assert page.locator('#view-perf .kpi .val').first.text_content()=='105–76'
    page.evaluate("location.hash='today'");page.wait_for_selector('#view-today.on')
    assert 'excluded from the published record' in page.locator('#view-today').inner_text()
    assert not errors,errors
    if args.url:
        (root/'output/dashboard_checks/hosted_published_record_verification_20261203.json').write_text(json.dumps(dict(status=response.status,generated_at=data['meta']['generated_at'],record=[105,76],dnp=9,published_season_picks=190,preview_excluded=True,js_errors=errors),indent=2))
    browser.close()
print('PASS: published record 105-76, 190 season selections, chart agrees, preview excluded, desktop/mobile, no JS errors.')
