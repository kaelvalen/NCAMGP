# Builds FC-NCA_sunum.html: every slide, font and picture plus the live model in one offline file.
# Usage: python3 birlestir.py
import re,json,base64,pathlib
R=str(pathlib.Path(__file__).resolve().parent)+'/'; P=R; C=R+'../canli_kapak/'
b64=lambda p:base64.b64encode(open(p,'rb').read()).decode()
order=json.load(open(P+'deck.json'))['order']; css=open(P+'deck.css').read(); secs=''
for i,k in enumerate(order,1):
    h=re.sub(r'<aside>.*?</aside>\n?','',open(P+f'slides/{k}.html').read(),flags=re.S)
    if k=='cover':
        h,n=re.subn(r'<img class="px"[^>]*>','<canvas id="c" width="128" height="72" role="img" aria-label="Hücrelerden oluşan ormanda FC-NCA modelinin hesapladığı yangın; temizlenmiş hücrelerle yazılmış FC-NCA harfleri yanmıyor"></canvas>',h); assert n==1
        h=h.replace('</section>','<p id="live" style="position:absolute;left:96px;top:962px;width:1040px;margin:0;font-size:27px;font-weight:600">Model yükleniyor</p>\n</section>')
    h=re.sub(r'\.\./img/([\w]+\.png)',lambda m:'data:image/png;base64,'+b64(R+'img/'+m[1]),h)
    assert '../img/' not in h,k
    h=h.replace('<p class="pageno"></p>',f'<p class="pageno">{i}</p>')
    secs+=f'<div class="s" id="s-{i}">{h.strip()}</div>\n'
css=css.replace('.pageno::after { content: counter(page); }\n','').replace(' counter-increment: page;','')
ff=''.join(f"@font-face{{font-family:'Host Grotesk';src:url(data:font/woff2;base64,{b64(R+'fonts/host-grotesk-'+s+'-wght-normal.woff2')}) format('woff2');font-weight:300 800;unicode-range:{u}}}\n" for s,u in [('latin','U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD'),('latin-ext','U+0100-0130,U+0132-0151,U+0154-02BA,U+1E00-1E9F,U+1EF2-1EFF')])
motor=open(C+'motor.js').read()
def r(a,b):
    global motor; assert a in motor,a; motor=motor.replace(a,b)
r("await Promise.all(['model.json', 'sahne.json'].map(f => fetch(f).then(r => r.json())))","['model', 'sahne'].map(i => JSON.parse($('data-' + i).textContent))")
r("if (paused || t - last < 1000 / STEPS_PER_SEC) return;","if (paused || !window.coverVisible || t - last < 1000 / STEPS_PER_SEC) return;")
nav='''{
/* one slide at a time, scaled to the screen; stacked and scrollable on an upright phone */
const all = [...document.querySelectorAll('.s')], root = document.documentElement;
let at = 0;
/* the screen's own width: innerWidth grows with overflowing content on phones */
const W = () => root.clientWidth, H = () => root.clientHeight, upright = () => W() < H();
function layout() {
  const up = upright(), k = up ? W() / 1920 : Math.min(W() / 1920, H() / 1080);
  root.classList.toggle('up', up); root.style.setProperty('--k', k);
  all.forEach((s, i) => { s.hidden = !up && i !== at; });
  seen();
}
function seen() { const b = all[0].getBoundingClientRect(); window.coverVisible = upright() ? b.bottom > 0 : at === 0; }
function go(i, keep) {
  at = Math.max(0, Math.min(all.length - 1, i));
  if (upright()) all[at].scrollIntoView({ block: 'start' }); else layout();
  if (!keep) try { history.replaceState(null, '', '#s-' + (at + 1)); } catch {}
}
const full = () => document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen?.().catch(() => {});
addEventListener('keydown', e => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key;
  if (['ArrowRight', 'ArrowDown', 'PageDown', ' ', 'Enter'].includes(k)) { if (upright()) return; go(at + 1); }
  else if (['ArrowLeft', 'ArrowUp', 'PageUp', 'Backspace'].includes(k)) { if (upright()) return; go(at - 1); }
  else if (k === 'Home') go(0); else if (k === 'End') go(all.length - 1);
  else if (k === 'f' || k === 'F') full(); else return;
  e.preventDefault();
});
$i('prev').onclick = () => go(at - 1); $i('next').onclick = () => go(at + 1); $i('full').onclick = full;
/* a click moves on, except on the cover, where it lights a fire */
document.querySelector('main').addEventListener('click', e => { if (!upright() && at > 0 && !swiped) go(at + 1); });
let x0 = 0, y0 = 0, swiped = false;
addEventListener('touchstart', e => { x0 = e.touches[0].clientX; y0 = e.touches[0].clientY; swiped = false; }, { passive: true });
addEventListener('touchend', e => {
  const dx = e.changedTouches[0].clientX - x0, dy = e.changedTouches[0].clientY - y0;
  if (!upright() && Math.abs(dx) > 60 && Math.abs(dx) > 2 * Math.abs(dy)) { swiped = true; go(at + (dx < 0 ? 1 : -1)); }
}, { passive: true });
let idle;
addEventListener('pointermove', () => { root.classList.add('moving'); clearTimeout(idle); idle = setTimeout(() => root.classList.remove('moving'), 1800); });
addEventListener('resize', layout); addEventListener('scroll', seen, { passive: true });
function $i(i) { return document.getElementById(i); }
const m = /^#s-(\\d+)$/.exec(location.hash); if (m) at = Math.min(all.length, +m[1]) - 1;
layout(); if (m && upright()) go(at, true);
}'''
html=f'''<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>FC-NCA sunumu</title>
<meta name="claude:search" content="FC-NCA projesinin 16 slaytlık sunumu, tek sayfa halinde. Kapakta eğitilmiş model tarayıcıda canlı çalışır: piksel ormanda yangın yayılır, tıklayınca yeni yangın başlar. Ok tuşlarıyla ilerlenir, F tam ekran açar, telefonda slaytlar alt alta kayar.">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
{ff}{css}
:root{{color-scheme:light}}
html,body{{margin:0;background:#111}}
html{{height:100%;overflow-x:hidden}}
html:not(.up) main{{position:absolute;inset:0}}
html:not(.up) body{{height:100vh;overflow:hidden}}
.s{{position:relative;width:calc(1920px*var(--k,.1));height:calc(1080px*var(--k,.1));overflow:hidden;background:#fff}}
.s[hidden]{{display:none}}
html:not(.up) .s{{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%)}}
.up .s+.s{{margin-top:10px}}
section{{position:absolute;left:0;top:0;width:1920px;height:1080px;transform:scale(var(--k,.1));transform-origin:0 0;overflow:hidden}}
#c{{position:absolute;left:0;top:0;width:1920px;height:1080px;image-rendering:pixelated;cursor:crosshair;touch-action:manipulation}}
#cover h1,#cover p{{pointer-events:none}}
#bar{{position:fixed;right:14px;bottom:14px;display:flex;gap:6px;opacity:0;transition:opacity .2s}}
.moving #bar,#bar:focus-within{{opacity:1}}.up #bar{{display:none}}
#bar button{{height:44px;min-width:44px;padding:0 14px;border:0;background:#111;color:#fff;font:600 15px 'Host Grotesk',Arial,sans-serif;cursor:pointer}}
#bar button:focus-visible{{outline:3px solid #FF6A13}}
@media print{{main{{position:static!important}}@page{{size:1920px 1080px;margin:0}}html,body{{height:auto!important;overflow:visible!important}}.s,.s[hidden]{{display:block!important;position:relative!important;left:0!important;top:0!important;transform:none!important;width:1920px;height:1080px;break-after:page}}section{{transform:none}}#bar{{display:none}}*{{-webkit-print-color-adjust:exact;print-color-adjust:exact}}}}
</style>
</head>
<body>
<main>
{secs}</main>
<div id="bar"><button id="prev">Geri</button><button id="next">İleri</button><button id="full">Tam ekran</button></div>
<script type="application/json" id="data-model">{open(C+'model.json').read()}</script>
<script type="application/json" id="data-sahne">{open(C+'sahne.json').read()}</script>
<script>
{nav}
</script>
<script>
{motor}
</script>
</body>
</html>
'''
open(R+'FC-NCA_sunum.html','w').write(html); print(len(html)//1024,'KB')
