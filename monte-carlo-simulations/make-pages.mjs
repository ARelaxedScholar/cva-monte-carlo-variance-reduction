import fs from 'node:fs';
const dir=new URL('./',import.meta.url);
const definitions=[
 ['index.html','antithetic','Antithetic sampling','Each shock gets a partner on the other side of zero.'],
 ['control/index.html','control','Control variates','Use the stock’s known mean to adjust the exposure estimate.']
];
fs.mkdirSync(new URL("control/assets/",dir),{recursive:true});
for(const name of ["model.js","animation.js","gsap.min.js"]) fs.copyFileSync(new URL("assets/"+name,dir),new URL("control/assets/"+name,dir));
fs.copyFileSync(new URL("hyperframes.json",dir),new URL("control/hyperframes.json",dir));
for(const [file,id,title,subtitle] of definitions) {
 fs.writeFileSync(new URL(file,dir),`<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=1920,height=1080">
<title>${title}</title>
<script src="assets/gsap.min.js"></script>
<style>
  * { box-sizing: border-box; }
  html, body, #root { margin: 0; width: 1920px; height: 1080px; overflow: hidden; background: #F8F7F1; }
  canvas { position: absolute; top: 0; left: 0; z-index: 0; }
  header { position: absolute; top: 65px; left: 168px; right: 168px; z-index: 1; color: #122B36; font-family: Arial, sans-serif; }
  h1 { margin: 0; line-height: 1.03; font-size: 74px; font-weight: 700; letter-spacing: -2.7px; }
  p { margin: 11px 0 0; font-size: 34px; color: #455E66; }
</style>
</head>
<body>
<main id="root" data-composition-id="${id}" data-start="0" data-duration="13.5" data-width="1920" data-height="1080">
  <canvas id="simulation" class="clip" data-start="0" data-duration="13.5" data-track-index="0" width="1920" height="1080"></canvas>
  <header id="headline"><h1>${title}</h1><p>${subtitle}</p></header>
</main>
<script src="assets/model.js"></script>
<script src="assets/animation.js"></script>
</body>
</html>`);
}
