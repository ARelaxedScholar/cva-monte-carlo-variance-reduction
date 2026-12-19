import fs from 'node:fs';
fs.mkdirSync('overshoot/assets',{recursive:true});
for(const f of ['gsap.min.js','model.js','control-overshoot.js'])fs.copyFileSync('assets/'+f,'overshoot/assets/'+f);
fs.copyFileSync('hyperframes.json','overshoot/hyperframes.json');
fs.writeFileSync('overshoot/index.html',`<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>When the correction goes too far</title>
<meta name="viewport" content="width=1920,height=1080"><script src="assets/gsap.min.js"></script>
<style>
*{box-sizing:border-box}html,body,main{margin:0;width:1920px;height:1080px;overflow:hidden;background:#F8F7F1}
canvas{position:absolute;left:0;top:0}header{position:absolute;left:168px;right:168px;top:65px;font-family:Arial,sans-serif;color:#122B36}
h1{margin:0;font-size:70px;font-weight:700;letter-spacing:-2px;line-height:1.04}
p{margin:12px 0 0;font-size:34px;color:#455E66}
</style></head><body>
<main data-composition-id="control-overshoot" data-start="0" data-duration="14.5" data-width="1920" data-height="1080">
<canvas id="chart" class="clip" data-start="0" data-duration="14.5" data-track-index="0" width="1920" height="1080"></canvas>
<header><h1>When the correction goes too far</h1><p>A larger coefficient can make Monte Carlo noisier.</p></header>
</main><script src="assets/model.js"></script><script src="assets/control-overshoot.js"></script></body></html>`);
