import json
from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[2]
config=json.loads((root/'scripts/dashboard_publish.local.json').read_text())
with sync_playwright() as p:
    browser=p.chromium.launch(channel='msedge',headless=True,timeout=15000)
    page=browser.new_page(viewport={'width':1440,'height':1000})
    errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
    response=page.goto('https://'+config['project']+'.pages.dev/?check=daily-record-guards',wait_until='domcontentloaded',timeout=30000)
    page.wait_for_selector('#record-health .banner')
    assert response.status==200
    assert page.locator('#record-health .bad').count()==0
    assert 'Results updated' in page.locator('#record-health').text_content()
    data=page.evaluate('window.__DASH__')
    assert data['record_status']['state']=='ok'
    assert data['record_status']['last_graded_slate']=='2026-12-02'
    remote=page.evaluate("""async () => {
      const r=await fetch(new URL('version.json',location.href),{cache:'no-store'});
      return {status:r.status,cache:r.headers.get('cache-control'),data:await r.json()};
    }""")
    version=page.locator('meta[name="dashboard-version"]').get_attribute('content')
    assert remote['status']==200
    assert remote['data']['version']==version
    assert 'no-store' in remote['cache']
    for width in (1440,390):
        page.set_viewport_size({'width':width,'height':1000})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=str(root/f'output/dashboard_checks/hosted_daily_record_guard_20261203_{width}.png'))
    assert not errors,errors
    receipt={'status':response.status,'version_status':remote['status'],'version_matches':True,
        'version_cache_control':remote['cache'],'record_status':data['record_status'],
        'page_errors':errors,'desktop_mobile_fit':True}
    (root/'output/dashboard_checks/hosted_daily_record_guard_20261203.json').write_text(json.dumps(receipt,indent=2))
    browser.close()
print('PASS: live daily results dates/status, matching no-store version feed, desktop/mobile fit, no JS errors.')
