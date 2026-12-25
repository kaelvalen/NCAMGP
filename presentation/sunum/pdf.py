# Prints FC-NCA_sunum.html to sunum.pdf, with the cover fire already burning.
# Usage: python3 pdf.py   (needs playwright with chromium)
import pathlib
from playwright.sync_api import sync_playwright
R = pathlib.Path(__file__).resolve().parent
with sync_playwright() as p:
    b = p.chromium.launch()
    g = b.new_page(viewport={'width': 1920, 'height': 1080}, reduced_motion='reduce')  # paused, so the frame is always the same
    g.goto((R / 'FC-NCA_sunum.html').as_uri())
    g.wait_for_function('window.nca')
    # the canvas is redrawn at full size: PDF viewers would blur 128x72 pixels
    g.evaluate("""() => {
      for (let i = 0; i < 70; i++) nca.step(); nca.draw();
      const c = document.getElementById('c'), o = document.createElement('canvas'), x = o.getContext('2d');
      o.width = 1920; o.height = 1080; x.imageSmoothingEnabled = false; x.drawImage(c, 0, 0, 1920, 1080);
      const m = new Image(); m.src = o.toDataURL(); m.id = 'c'; c.replaceWith(m);
      document.getElementById('live').remove();
      return m.decode();
    }""")
    g.pdf(path=str(R / 'sunum.pdf'), width='1920px', height='1080px', print_background=True, prefer_css_page_size=True)
    b.close()
