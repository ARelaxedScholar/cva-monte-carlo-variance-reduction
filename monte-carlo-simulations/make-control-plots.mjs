import fs from 'node:fs';
for(const [dir,id,duration,title,desc] of [
 ['point','control-point',11.5,'Control variates: one point','Use the $100 stock benchmark to adjust one scenario’s exposure contribution.'],
 ['scatter','control-scatter',13.5,'Control variates: all points','Now apply that rule to all 64 scenarios at once.']
]){
 fs.mkdirSync(dir+'/assets',{recursive:true});
 for(const f of ['gsap.min.js','model.js','control-plots.js'])fs.copyFileSync('assets/'+f,dir+'/assets/'+f);
 fs.copyFileSync('hyperframes.json',dir+'/hyperframes.json');
 fs.writeFileSync(dir+'/index.html',`<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=1920,height=1080">
<title>${title}</title>
<script src="assets/gsap.min.js"></script>
<style>
  * {box-sizing:border-box;}
  html,body,main {margin:0;width:1920px;height:1080px;background:#F8F7F1;overflow:hidden;}
  canvas{position:absolute;top:0;left:0;}
  header{position:absolute;left:168px;right:168px;top:65px;color:#122B36;font-family:Arial,sans-serif;}
  h1{margin:0;font-size:71px;line-height:1.04;font-weight:700;letter-spacing:-2px;}
  p{margin:12px 0 0;font-size:34px;color:#455E66;}
</style>
</head>
<body>
<main id="root" data-composition-id="${id}" data-start="0" data-duration="${duration}" data-width="1920" data-height="1080">
<canvas id="chart" class="clip" data-start="0" data-duration="${duration}" data-track-index="0" width="1920" height="1080"></canvas>
<header><h1>${title}</h1><p>${desc}</p></header>
</main>
<script src="assets/model.js"></script>
<script src="assets/control-plots.js"></script>
</body>
</html>
`);
}
