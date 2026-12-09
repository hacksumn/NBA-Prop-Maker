import json, re
from pathlib import Path
from playwright.sync_api import sync_playwright
root = Path(__file__).resolve().parents[2]
html = (root/'output/dashboard_pro.html').read_text(encoding='utf-8')
with sync_playwright() as p:
    browser = p.chromium.launch(channel='msedge', headless=True, timeout=15000)
    page = browser.new_page(viewport={'width':1440,'height':1000})
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto((root/'output/dashboard_pro.html').as_uri(), wait_until='domcontentloaded')
    assert page.locator('#view-overview .kpi .lab').first.text_content() == 'Current paper record'
    assert page.locator('#view-overview .kpi .val').first.text_content() == '197–207'
    assert "Last graded slate: Dec 2" in page.locator('#view-overview').inner_text()
    for width in (1440,390):
        page.set_viewport_size({'width':width,'height':1000})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.screenshot(path=str(root/f'output/dashboard_checks/record_fix_20261203_{width}.png'))
    page.evaluate("location.hash = 'perf'")
    page.wait_for_selector('#view-perf.on')
    assert page.locator('#view-perf .kpi .val').first.text_content() == '197–207'
    # A missing paper record must be called out rather than silently replaced with history.
    data = json.loads(re.search(r'window.__DASH__ = (.*?);</script>', html, re.S).group(1))
    data['today']['two_sided']['record']['daily'] = []
    altered = re.sub(r'window.__DASH__ = .*?;</script>', lambda m: 'window.__DASH__ = '+json.dumps(data).replace('</','<\\/')+';</script>',html,count=1,flags=re.S)
    page.evaluate("location.hash = 'overview'")
    page.set_content(altered,wait_until='domcontentloaded')
    assert 'Current paper record unavailable' in page.locator('#view-overview').inner_text()
    assert not errors, errors
    browser.close()
print('PASS: Overview/Results current record, graded date, missing-data warning, desktop/mobile widths, no JS errors.')
