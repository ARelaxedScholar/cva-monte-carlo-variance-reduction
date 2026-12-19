import './assets/model.js';
import assert from 'node:assert/strict';
const m=globalThis.MonteCarlo;
const e=m.experiment();
const pair=[m.sample(1),m.sample(-1)];
assert.ok(Math.abs(m.exact-9.4134)<1e-4);
assert.ok(Math.abs(m.beta-0.63686)<1e-4);
assert.deepEqual(pair.map(p=>p.y.toFixed(2)),['22.68','0.00']);
assert.ok(e.se[2]<e.se[1]&&e.se[1]<e.se[0]);
for(const [i,data] of [e.plain,e.anti,e.control].entries())
  assert.ok(Math.abs(m.mean(data)-m.exact)<3*e.se[i]/Math.sqrt(e.runs));
console.log({truth:m.exact,beta:m.beta,means:[e.plain,e.anti,e.control].map(m.mean),standardErrors:e.se});

const exampleDraw=m.normal(353092);
const example=Array.from({length:64},()=>m.sample(exampleDraw()));
assert.deepEqual(['x','y','adjusted'].map(key=>m.mean(example.map(p=>p[key])).toFixed(2)),['104.00','12.00','9.45']);

const pairedPlotDraw=m.normal(0x9c24d381);
const pairedPlot=Array.from({length:64},()=>m.sample(pairedPlotDraw()));
const local=pairedPlot[13];
assert.deepEqual([local.x-m.S0,local.y,local.adjusted].map(v=>v.toFixed(2)),['9.32','12.28','6.34']);
assert.equal((m.beta*(local.x-m.S0)).toFixed(2),'5.94');

const coefficientDraw=m.normal(0x19f034bc);
const coefficientBatches=Array.from({length:2000},()=>{
  let y=0,x=0;
  for(let i=0;i<64;i++) { const data=m.sample(coefficientDraw()); y+=data.y; x+=data.x-m.S0; }
  return [y/64,x/64];
});
const sweepVar=c=>m.sd(coefficientBatches.map(([y,x])=>y-c*x))**2;
assert.ok(sweepVar(m.beta)<sweepVar(0));
assert.ok(Math.abs(sweepVar(2*m.beta)/sweepVar(0)-1)<0.02);
assert.ok(sweepVar(1.60)>2*sweepVar(0));
