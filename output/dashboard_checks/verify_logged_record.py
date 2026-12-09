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
    assert page.locator('#view-overview .kpi .lab').first.text_content()=='Logged picks record'
    assert page.locator('#view-overview .kpi .val').first.text_content()=='152–95'
    text=page.locator('#view-overview').inner_text()
    assert 'One logged-picks record' in text
    assert 'Rankings, lines and game times come from pre-tip logs' in text
    data=page.evaluate('window.__DASH__')
    assert (data['scopes']['season']['summary']['w'],data['scopes']['season']['summary']['l'],data['scopes']['season']['summary']['pending'])==(152,95,10)
    assert (data['scopes']['season']['series']['days'][-1]['cum_w'],data['scopes']['season']['series']['days'][-1]['cum_l'])==(152,95)
    assert sum(row['d']>='2026-10-26' for row in data['picks'])==270
    for width in (1440,390):
        page.set_viewport_size({'width':width,'height':1000})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=str(root/f"output/dashboard_checks/{'hosted' if args.url else 'local'}_logged_record_20261203_{width}.png"))
    page.evaluate("location.hash='perf'");page.wait_for_selector('#view-perf.on')
    assert page.locator('#view-perf .kpi .val').first.text_content()=='152–95'
    page.evaluate("location.hash='today'");page.wait_for_selector('#view-today.on')
    assert 'These are the picks graded in the headline record' in page.locator('#view-today').inner_text()
    assert page.locator('#td-cards .pcard').count()==10
    assert not errors,errors
    if args.url:
        (root/'output/dashboard_checks/hosted_logged_record_verification_20261203.json').write_text(json.dumps(dict(status=response.status,generated_at=data['meta']['generated_at'],record=[152,95],dnp=13,pending=10,season_picks=270,original_confidence_rule=True,js_errors=errors),indent=2))
    browser.close()
print('PASS: logged record 152-95, 270 season selections, chart agrees, today matches, desktop/mobile, no JS errors.')
