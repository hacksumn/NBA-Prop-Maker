"""Browser integration: daily status, a missed-job warning and new-version reload."""
import re
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[2]
html=(root/'output/dashboard_pro.html').read_text(encoding='utf-8')
initial=re.search(r'<meta name="dashboard-version" content="([a-f0-9]{64})">',html).group(1)
version=initial;served=0
with sync_playwright() as p:
    browser=p.chromium.launch(channel='msedge',headless=True,timeout=15000)
    page=browser.new_page(viewport={'width':1440,'height':1000})
    errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
    page.add_init_script("""(() => {
      const RealDate = Date;
      window.__testNow = RealDate.parse('2026-12-03T18:00:00Z');
      window.Date = class extends RealDate {
        constructor(...a) { super(...(a.length ? a : [window.__testNow])); }
        static now() { return window.__testNow; }
      };
      window.__intervals=[];
      window.setInterval=(fn,delay,...args)=>{window.__intervals.push({fn:()=>fn(...args),delay});return window.__intervals.length;};
    })();""")
    def route(request):
        global served
        path=urlsplit(request.request.url).path
        if path=='/version.json':request.fulfill(json={'version':version})
        elif path=='/':
            served+=1
            request.fulfill(body=html.replace(initial,version,1),content_type='text/html')
        else:request.fulfill(status=404,body='')
    page.route('http://dashboard.test/**',route)
    page.goto('http://dashboard.test/',wait_until='domcontentloaded')
    page.wait_for_selector('#record-health .banner')
    assert 'last graded slate' in page.locator('#record-health').inner_text().lower()
    assert page.locator('#record-health .bad').count()==0
    for width in (1440,390):
        page.set_viewport_size({'width':width,'height':1000})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=str(root/f'output/dashboard_checks/daily_record_health_20261203_{width}.png'))
    # A tab left open into the next day must warn even when no new HTML was published.
    page.evaluate("() => { window.__testNow=Date.parse('2026-12-04T17:00:00Z'); window.__intervals.find(t=>t.delay===60000).fn(); }")
    assert 'daily results update overdue' in page.locator('#record-health').inner_text().lower()
    assert page.locator('#record-health .bad').count()==1
    page.evaluate("() => { window.__testNow=Date.parse('2026-12-03T18:00:00Z'); window.__intervals.find(t=>t.delay===60000).fn(); }")
    version='b'*64 if initial!='b'*64 else 'c'*64
    with page.expect_navigation(wait_until='domcontentloaded'):
        page.evaluate("() => { window.__intervals.find(t=>t.delay===300000).fn(); }")
    page.wait_for_selector('#record-health .banner')
    assert page.locator('meta[name="dashboard-version"]').get_attribute('content')==version
    assert served==2
    assert not errors,errors
    browser.close()
print('PASS: daily status labels, overnight stale-results warning, automatic new-version reload, desktop/mobile, no JS errors.')
