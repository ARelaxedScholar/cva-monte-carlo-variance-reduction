(() => {
  const M=window.MonteCarlo;
  const canvas=document.querySelector('canvas'), g=canvas.getContext('2d');
  const kind=document.getElementById('root').dataset.compositionId;
  const isAnti=kind==='antithetic';
  const C={paper:'#F8F7F1',ink:'#122B36',gray:'#4D6670',rule:'#C4D0D0',grid:'#DBE3E2',teal:'#00766E',blue:'#2A4C8F',orange:'#A83C24',faint:'#747F85',tint:'#E5F2EE'};
  const exp=M.experiment();
  const money=x=>'$'+x.toFixed(2);
  const range=(n)=>Array.from({length:n},(_,i)=>i);
  const cap=(v,a=0,b=1)=>Math.max(a,Math.min(b,v));
  const ramp=(t,a,b)=>cap((t-a)/(b-a));
  const ease=(x)=>x*x*(3-2*x);
  const mix=(a,b,p)=>a+(b-a)*p;
  const X0=202,X1=1188,Y0=253,Y1=754,XR=1290;
  function txt(x,y,value,o={}){
    g.save();g.globalAlpha*=o.alpha??1; g.font=`${o.weight??500} ${o.size??32}px Arial, sans-serif`;
    g.textAlign=o.align??'left';g.textBaseline='alphabetic';g.fillStyle=o.color??C.ink;
    g.fillText(value,x,y);g.restore();
  }
  function line(x1,y1,x2,y2,color=C.grid,width=2,dash=[],alpha=1){
    g.save(); g.globalAlpha*=alpha;g.strokeStyle=color;g.lineWidth=width;g.lineCap='round';g.setLineDash(dash);
    g.beginPath();g.moveTo(x1,y1);g.lineTo(x2,y2);g.stroke();g.restore();
  }
  function dot(x,y,r,color,alpha=1,stroke=null){
    g.save();g.globalAlpha*=alpha;g.fillStyle=color;g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fill();
    if(stroke){g.lineWidth=2;g.strokeStyle=stroke;g.stroke();} g.restore();
  }
  function lines(x,y,ss,opt={},step=47){ss.forEach((s,i)=>txt(x,y+i*step,s,opt));}
  function tag(x,y,s,opt={}){txt(x,y,s,{size:23,weight:700,color:C.teal,...opt});}
  function base(){
    g.clearRect(0,0,1920,1080);g.fillStyle=C.paper;g.fillRect(0,0,1920,1080);
    line(169,211,1745,211,C.rule,2);
    line(169,894,1745,894,C.rule,2);
    txt(169,950,'Stock forward at maturity  ·  S₀ = K = $100  ·  σ = 20%  ·  r = 3%  ·  T = 1 year',{size:26,color:C.gray});
    txt(1745,950,isAnti?'01 / 02':'CONTROL VARIATES',{size:25,weight:700,align:'right',color:C.gray});
  }

  // First illustrated pair is deliberately Z=1 to match the slide. All subsequent
  // draws and repeated-estimate distributions come from seeded simulation.
  const antiRand=M.normal(2026);
  const shocks=[1,...range(5).map(()=>antiRand())];
  const shockX=z=>mix(X0+72,X1-65,(z+3)/6);
  function antiPair(t,alpha){
    if(alpha<=0) return;
    g.save();g.globalAlpha=alpha;g.beginPath();g.rect(160,226,1080,640);g.clip();
    const yA=385,yB=570;
    [yA,yB].forEach(y=>{
      line(X0+72,y,X1-65,y,C.rule,2);
      for(let j=-3;j<=3;j++)line(shockX(j),y-9,shockX(j),y+9,C.rule,2);
    });
    line(shockX(0),310,shockX(0),646,C.gray,2,[8,10]);
    tag(X0,290,'DRAW Z');tag(X0,493,'EVALUATE −Z TOO');
    for(let j=-3;j<=3;j++)txt(shockX(j),682,String(j).replace('-','−'),{size:26,color:C.gray,align:'center'});
    txt((X0+X1)/2,738,'Standard-normal shock',{size:31,color:C.gray,align:'center'});
    shocks.forEach((z,i)=>{
      const start=i===0?.15:3.3+(i-1)*.42;
      const show=ramp(t,start,start+.33), cross=ease(ramp(t,start+(i===0?1.15:.09),start+(i===0?2.05:.45)));
      if(show<=0)return;
      const focus=i===0, op=focus?1:.47;
      dot(shockX(z),yA,focus?15:9,C.orange,show*op);
      if(cross>0){
        const x=mix(shockX(z),shockX(-z),cross), y=mix(yA,yB,cross);
        line(shockX(z),yA,x,y,C.blue,focus?4:2,focus?[]:[6,9],focus?.74:.38);
        dot(x,y,focus?15:9,C.blue,op);
      }
    });
    const reveal=ramp(t,1.25,1.8);
    if(reveal>0){
      txt(shockX(1)+25,yA-24,'+1.0',{size:30,weight:700,color:C.orange});
      txt(shockX(-1)-25,yB-23,'−1.0',{size:30,weight:700,color:C.blue,align:'right',alpha:ramp(t,1.9,2.3)});
    }
    g.restore();
    const first=M.sample(1).y, mirror=M.sample(-1).y;
    tag(XR,302,'ONE PAIR',{alpha});
    txt(XR,377,money(first)+'  +  '+money(mirror),{size:48,weight:700,alpha:alpha*ramp(t,1.9,2.45)});
    txt(XR,440,'Two payoff evaluations',{size:30,color:C.gray,alpha:alpha*ramp(t,1.9,2.45)});
    txt(XR,561,money((first+mirror)/2),{size:88,weight:700,color:C.teal,alpha:alpha*ramp(t,2.65,3.15)});
    txt(XR,611,'Pair average',{size:33,color:C.gray,alpha:alpha*ramp(t,2.65,3.15)});
    lines(XR,728,['Each shock has the right','distribution. Pairing changes','how the shocks move together.'],{size:30,color:C.gray,alpha:alpha*ramp(t,3.45,4.1)},40);
  }
  function hist(data,lower=3,width=.5,n=28){
    const bins=Array(n).fill(0);for(const x of data){const i=Math.floor((x-lower)/width);if(i>=0&&i<n)bins[i]++;}
    return bins;
  }
  const histPlain=hist(exp.plain),histAnti=hist(exp.anti);
  function antiResults(t,alpha){
    if(alpha<=0)return;
    const x=v=>mix(X0+60,X1,(v-3)/14);
    const yBase=[491,731], max=Math.max(...histPlain,...histAnti);
    const rise=ease(ramp(t,7.05,9.88));
    for(let k=0;k<2;k++){
      const y=yBase[k], bins=k?histAnti:histPlain,col=k?C.teal:C.faint;
      tag(X0,y-164,k?'MIRRORED PAIRS':'INDEPENDENT DRAWS',{color:col,alpha});
      line(x(3),y,x(17),y,C.rule,2,[],alpha);
      bins.forEach((count,i)=>{
        const h=count/max*140*rise;
        g.save();g.globalAlpha=alpha*(k?.9:.7);g.fillStyle=col;
        g.fillRect(x(3+i*.5)+1,y-h,x(3.5+i*.5)-x(3+i*.5)-2,h);g.restore();
      });
    }
    line(x(M.exact),308,x(M.exact),754,C.ink,2,[8,8],alpha*.86);
    txt(x(M.exact)+16,310,'$9.41 exact value',{size:25,weight:700,alpha});
    [4,6,8,10,12,14,16].forEach(v=>txt(x(v),784,'$'+v,{size:24,align:'center',color:C.gray,alpha}));
    txt((X0+X1)/2,837,'Estimated discounted exposure',{size:30,align:'center',color:C.gray,alpha});
    tag(XR,302,'STANDARD ERROR',{alpha});
    txt(XR,395,money(exp.se[0])+' to',{size:56,weight:700,color:C.gray,alpha:alpha*ramp(t,9,9.6)});
    txt(XR,508,money(exp.se[1]),{size:101,weight:700,color:C.teal,alpha:alpha*ramp(t,9.5,10.2)});
    lines(XR,600,['2,000 runs per method','64 payoffs per run','32 pairs in the paired runs'],{size:29,color:C.gray,alpha},42);
  }

  // This seed selects an easy-to-read illustrative batch. It is not used
  // in the independent repeated-run comparison at the end of the clip.
  const cvRand=M.normal(353092);
  const cvSamples=range(64).map(()=>M.sample(cvRand()));
  const stockAvg=M.mean(cvSamples.map(p=>p.x));
  const rawAvg=M.mean(cvSamples.map(p=>p.y));
  const error=stockAvg-M.S0;
  const correction=M.beta*error;
  const adjAvg=rawAvg-correction;

  function arrow(xa,xb,y,col,alpha=1){
    const d=Math.sign(xb-xa);
    if(Math.abs(xb-xa)<10) return;
    line(xa,y,xb,y,col,4,[],alpha);
    line(xb-d*13,y-9,xb,y,col,4,[],alpha);
    line(xb-d*13,y+9,xb,y,col,4,[],alpha);
  }
  function control(t){
    const a1=ease(ramp(t,.25,1.0)), a2=ease(ramp(t,1.5,2.6)), a3=ramp(t,2.55,3.3);
    const showRaw=ease(ramp(t,4,4.75)), calc=ease(ramp(t,5.7,6.55));
    const move=ease(ramp(t,7.3,9.45)), settled=ramp(t,9.15,9.8), end=ramp(t,10.05,10.7);
    const low=254, high=1666;
    const stockX=x=>mix(low,high,(x-98)/8);
    const expX=x=>mix(low,high,(x-8)/5);
    const known=stockX(M.S0), sample=stockX(stockAvg), raw=expX(rawAvg), adjusted=expX(adjAvg);
    const sa=mix(known,sample,a2), ea=mix(raw,adjusted,move);
    const middle=960;
    txt(170,272,'01  /  DISCOUNTED STOCK PRICE',{size:29,weight:700,color:C.blue,alpha:a1});
    txt(1744,272,'AVERAGE OF THE SAME 64 SCENARIOS',{size:24,align:'right',weight:700,color:C.gray,alpha:a1});
    line(low,391,high,391,C.rule,3,[],a1);
    dot(known,391,12,C.blue,a1);
    if(a2>0){
      if(sa-known>46)arrow(known+24,sa-22,391,C.orange,a2);
      dot(sa,391,13,C.orange,a2);
    }
    txt(known,355,'Known mean',{size:29,weight:600,align:'center',alpha:a1});
    txt(known,446,money(M.S0),{size:48,weight:700,color:C.blue,align:'center',alpha:a1});
    txt(sample,355,'Simulated mean',{size:29,weight:600,align:'center',alpha:a3});
    txt(sample,446,money(stockAvg),{size:48,weight:700,color:C.orange,align:'center',alpha:a3});
    txt((known+sample)/2,351,'+'+money(error),{size:43,weight:700,color:C.orange,align:'center',alpha:a3});
    txt(middle,508,'Higher stock prices tend to produce higher exposure.',{size:31,weight:600,color:C.gray,align:'center',alpha:showRaw*(1-calc)});
    txt(middle,508,'Correction:  '+M.beta.toFixed(3)+' × '+money(error)+' ≈ '+money(correction),{size:38,weight:700,color:C.teal,align:'center',alpha:calc});
    line(170,540,1744,540,C.grid,2,[],showRaw);

    txt(170,591,'02  /  DISCOUNTED EXPOSURE ESTIMATE',{size:29,weight:700,color:C.teal,alpha:showRaw});
    line(low,713,high,713,C.rule,3,[],showRaw);
    dot(raw,713,12,C.orange,showRaw*(1-.63*move));
    txt(raw,666,'Raw estimate',{size:29,weight:600,align:'center',alpha:showRaw});
    txt(raw,772,money(rawAvg),{size:48,weight:700,color:C.orange,align:'center',alpha:showRaw});
    if(move>0){
      if(raw-ea>45)arrow(raw-22,ea+23,713,C.teal,move);
      dot(ea,713,15,C.teal,Math.min(1,move+.2));
    }
    txt((adjusted+raw)/2,671,'−'+money(correction),{size:43,weight:700,color:C.teal,align:'center',alpha:settled});
    txt(adjusted,666,'Adjusted estimate',{size:29,weight:600,align:'center',alpha:settled});
    txt(adjusted,772,money(adjAvg),{size:48,weight:700,color:C.teal,align:'center',alpha:settled});
    txt(middle,849,'The correction averages to zero over repeated batches. The exposure target stays the same.',{size:30,weight:600,color:C.gray,align:'center',alpha:end});
  }
  function draw(t) {
    base();
    if(isAnti){
      const w=ease(ramp(t,5.65,6.55));
      antiPair(t,1-w);antiResults(t,w);
    }else control(t);
  }
  const state={t:0};
  const tl=gsap.timeline({paused:true});
  tl.to(state,{t:13.5,duration:13.5,ease:'none',onUpdate:()=>draw(state.t)},0);
  draw(0);window.__timelines??={};window.__timelines[kind]=tl;
})();
