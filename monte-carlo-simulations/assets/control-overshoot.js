(() => {
 const M=window.MonteCarlo, canvas=document.querySelector('canvas'), g=canvas.getContext('2d');
 const C={bg:'#F8F7F1',ink:'#122B36',text:'#455E66',grid:'#D6E0DE',gray:'#657781',blue:'#2A4C8F',teal:'#00766E',orange:'#A83C24'};
 const N=64,R=2000,optimal=M.beta,breakEven=2*optimal,bad=1.60;
 const cLo=-.18,cHi=1.70,maxRatio=2.6;
 const cdf=x=>{const t=1/(1+.2316419*Math.abs(x));const q=Math.exp(-x*x/2)/Math.sqrt(2*Math.PI)*t*(.319381530+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));return x<0?q:1-q;};
 const sigmaT=M.sigma*Math.sqrt(M.T), disStrike=Math.exp(-M.r*M.T)*M.K;
 const d2=(Math.log(M.S0/M.K)+(M.r-M.sigma*M.sigma/2)*M.T)/sigmaT;
 const ex2=M.S0*M.S0*Math.exp(sigmaT*sigmaT), vx=ex2-M.S0*M.S0;
 const vy=ex2*cdf(d2+2*sigmaT)-2*disStrike*M.S0*cdf(d2+sigmaT)+disStrike*disStrike*cdf(d2)-M.exact*M.exact;
 const variance=c=>vy+vx*(c*c-2*c*optimal);
 const ratio=c=>variance(c)/vy;
 const rng=M.normal(0x19f034bc);
 const draws=Array.from({length:R},()=>{
  let y=0,x=0;for(let i=0;i<N;i++){const p=M.sample(rng());y+=p.y;x+=p.x-M.S0;}
  return [y/N,x/N];
 });
 const lo=-2,bw=.5,K=50;
 const histogram=c=>{
  const a=Array(K).fill(0);
  for(const [y,x] of draws){const i=Math.floor((y-c*x-lo)/bw);if(i>=0&&i<K)a[i]++;}
  return a;
 };
 // Curves and histograms share a continuously varying coefficient. Precompute
 // bins on a fine coefficient grid and interpolate counts for smooth playback.
 const grid=Array.from({length:161},(_,i)=>histogram(i/100));
 const raw=grid[0], maxCount=Math.max(...grid.flat())*1.08;
 const A={x0:208,x1:886,y0:303,y1:696}, B={x0:1028,x1:1727,y0:303,y1:696};
 const mix=(a,b,p)=>a+(b-a)*p, clamp=p=>Math.min(1,Math.max(0,p));
 const r=(t,a,b)=>clamp((t-a)/(b-a));
 const sm=(t,a,b)=>{const x=r(t,a,b);return x*x*(3-2*x);};
 const X=x=>mix(A.x0,A.x1,(x-cLo)/(cHi-cLo)), Y=y=>mix(A.y1,A.y0,y/maxRatio);
 const HX=v=>mix(B.x0,B.x1,(v-lo)/(K*bw)), HY=k=>mix(B.y1,B.y0,k/maxCount);
 const money=x=>'$'+x.toFixed(2);
 function text(x,y,s,o={}){
  g.save();g.fillStyle=o.color??C.ink;g.globalAlpha=o.alpha??1;
  g.font=`${o.bold?700:500} ${o.size??30}px Arial, sans-serif`;g.textAlign=o.align??'left';
  g.fillText(s,x,y);g.restore();
 }
 function line(x1,y1,x2,y2,col,w=2,d=[],a=1){
  g.save();g.globalAlpha=a;g.strokeStyle=col;g.lineWidth=w;g.lineCap='round';
  g.setLineDash(d);g.beginPath();g.moveTo(x1,y1);g.lineTo(x2,y2);g.stroke();g.restore();
 }
 function dot(x,y,rad,col){
  g.save();g.fillStyle=col;g.strokeStyle=C.bg;g.lineWidth=3;g.beginPath();g.arc(x,y,rad,0,7);g.fill();g.stroke();g.restore();
 }
 function rect(x,y,w,h,col,a=1){g.save();g.globalAlpha=a;g.fillStyle=col;g.fillRect(x,y,w,h);g.restore();}
 function plotCurve(){
  g.save();g.beginPath();g.rect(A.x0,A.y0,A.x1-A.x0,A.y1-A.y0);g.clip();
  const ranges=[[cLo,0,C.orange],[0,breakEven,C.teal],[breakEven,cHi,C.orange]];
  for (const [lo,hi,col] of ranges){
   g.strokeStyle=col;g.lineWidth=5;g.beginPath();
   for(let i=0;i<=90;i++){const c=mix(lo,hi,i/90);if(i===0)g.moveTo(X(c),Y(ratio(c)));else g.lineTo(X(c),Y(ratio(c)));}
   g.stroke();
  }
  g.restore();
 }
 function histOutline(a){
  g.save();g.strokeStyle=C.gray;g.lineWidth=3;g.setLineDash([7,7]);
  g.beginPath();g.moveTo(HX(lo),B.y1);
  for(let i=0;i<K;i++){const y=HY(a[i]);g.lineTo(HX(lo+bw*i),y);g.lineTo(HX(lo+bw*(i+1)),y);}
  g.lineTo(B.x1,B.y1);g.stroke();g.restore();
 }
 function frame(t){
  g.fillStyle=C.bg;g.fillRect(0,0,1920,1080);
  const c=optimal*sm(t,1.5,4.25)+optimal*sm(t,5.55,8.25)+(bad-breakEven)*sm(t,9.5,11.75);
  const v=ratio(c), col=c<.001?C.blue:c<=breakEven+.001?C.teal:C.orange;
  const stage=t<1.5?'PLAIN MONTE CARLO':t<4.25?'VARIANCE FALLS':t<5.55?'LOWEST VARIANCE':t<8.25?'PAST THE OPTIMUM':t<9.5?'BACK TO BASELINE':'TOO MUCH CORRECTION';
  const sub=t<1.5?'c = 0 leaves the exposure estimates unchanged.':t<5.55?'The control cancels noise the stock and exposure share.':t<8.25?'The coefficient starts adding back the noise it removed.':t<9.5?'At twice the optimum, the variance matches plain Monte Carlo.':'Past twice the optimum, the estimates are noisier than doing nothing.';
  line(171,212,1745,212,C.grid,2);
  text(A.x0,263,'VARIANCE VS. COEFFICIENT',{size:25,bold:true});
  text(B.x0,263,'SPREAD ACROSS 2,000 REPEATED RUNS',{size:25,bold:true});
  for(const k of [0,1,2]){
   line(A.x0,Y(k),A.x1,Y(k),C.grid,2);
   text(A.x0-18,Y(k)+8,k+'×',{size:25,color:C.text,align:'right'});
  }
  line(A.x0,Y(1),A.x1,Y(1),C.gray,2,[8,7]);
  text(X(optimal),Y(1)-12,'Plain MC variance',{size:24,bold:true,color:C.gray,align:'center'});
  for(const [cc,label,guide] of [[0,'0',true],[optimal,'0.637',true],[breakEven,'1.274',true],[bad,'1.60',false]]){
   if(guide)line(X(cc),A.y1,X(cc),Y(ratio(cc)),C.grid,2,[5,6]);
   line(X(cc),A.y1,X(cc),A.y1+9,C.gray,2);
   text(X(cc),A.y1+44,label,{size:27,color:C.text,align:'center'});
  }
  plotCurve();
  line(X(c),A.y1,X(c),Y(v),col,2,[7,8],.82);dot(X(c),Y(v),13,col);
  text((A.x0+A.x1)/2,786,'Control coefficient c',{size:30,color:C.text,align:'center'});
  const ci=Math.min(159,Math.floor(c*100)), frac=c*100-ci;
  const live=grid[ci].map((y,i)=>mix(y,grid[ci+1][i],frac));
  line(B.x0,B.y1,B.x1,B.y1,C.gray,2);
  for(let i=0;i<K;i++){
   const x=HX(lo+i*bw), w=HX(lo+(i+1)*bw)-x;
   rect(x+1,HY(live[i]),w-2,B.y1-HY(live[i]),col,.67);
  }
  histOutline(raw);
  line(HX(M.exact),B.y0,HX(M.exact),B.y1,C.blue,3,[7,8]);
  text(HX(M.exact)+12,B.y0+12,'Same target '+money(M.exact),{size:25,bold:true,color:C.blue});
  text((B.x0+B.x1)/2,813,'Dashed outline = plain Monte Carlo',{size:21,color:C.gray,align:'center'});
  for(const k of [0,5,10,15,20]){
   line(HX(k),B.y1,HX(k),B.y1+9,C.gray,2);
   text(HX(k),B.y1+44,'$'+k,{size:27,color:C.text,align:'center'});
  }
  text((B.x0+B.x1)/2,786,'Discounted exposure estimate',{size:30,color:C.text,align:'center'});
  line(171,825,1745,825,C.grid,2);
  text(171,873,stage,{size:24,bold:true,color:col});
  text(171,940,sub,{size:31,bold:true});
  text(1745,886,'c = '+c.toFixed(3),{size:36,bold:true,color:col,align:'right'});
  text(1745,945,v.toFixed(2)+'× the raw variance',{size:36,bold:true,color:col,align:'right'});
  text(171,1010,'Stock-forward example  ·  Same 64 payoff evaluations in every run  ·  Left curve is analytical; right histogram is simulated.',{size:22,color:C.text});
 }
 const state={t:0};const tl=gsap.timeline({paused:true});
 tl.to(state,{t:14.5,duration:14.5,ease:'none',onUpdate:()=>frame(state.t)},0);
 window.__timelines??={};window.__timelines['control-overshoot']=tl;frame(0);
})();
