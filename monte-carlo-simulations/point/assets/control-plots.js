(() => {
  const M=window.MonteCarlo, canvas=document.querySelector('canvas'), g=canvas.getContext('2d');
  const kind=document.querySelector('main').dataset.compositionId, single=kind==='control-point';
  const D=single?11.5:13.5, C={paper:'#F8F7F1',ink:'#122B36',text:'#455E66',grid:'#D4DEDC',ghost:'#AEC0BF',blue:'#2A4C8F',orange:'#A83C24',teal:'#00766E'};
  const rand=M.normal(0x9c24d381);
  const data=Array.from({length:64},()=>M.sample(rand()));
  const focus=13, example=data[focus];
  const dollars=x=>'$'+x.toFixed(2);
  const dev=example.x-M.S0, correction=M.beta*dev;
  const clamp=x=>Math.min(1,Math.max(0,x)), mix=(a,b,t)=>a+(b-a)*t;
  const ramp=(t,a,b)=>clamp((t-a)/(b-a));
  const smooth=(t,a,b)=>{const x=ramp(t,a,b);return x*x*(3-2*x)};
  const chart={x0:236,x1:1185,y0:250,y1:756,xMin:-45,xMax:50,yMin:-13,yMax:52};
  const X=x=>mix(chart.x0,chart.x1,(x-chart.xMin)/(chart.xMax-chart.xMin));
  const Y=y=>mix(chart.y1,chart.y0,(y-chart.yMin)/(chart.yMax-chart.yMin));
  function txt(x,y,text,o={}){
    g.save();g.globalAlpha=o.a??1;g.fillStyle=o.c??C.ink;g.textAlign=o.align??'left';
    g.font=`${o.bold?700:500} ${o.size??31}px Arial, sans-serif`;
    g.fillText(text,x,y);g.restore();
  }
  function line(x1,y1,x2,y2,c,w=2,d=[],a=1){
    g.save();g.globalAlpha=a;g.strokeStyle=c;g.lineWidth=w;g.lineCap='round';g.setLineDash(d);
    g.beginPath();g.moveTo(x1,y1);g.lineTo(x2,y2);g.stroke();g.restore();
  }
  function dot(x,y,r,c,a=1,out=null){
    g.save();g.globalAlpha=a;g.fillStyle=c;g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fill();
    if(out){g.strokeStyle=out;g.lineWidth=3;g.stroke();}g.restore();
  }
  function tag(x,y,t,o={}){txt(x,y,t,{size:24,bold:true,c:C.teal,...o});}
  function arrow(x, dest, y, color, alpha=1){
    const sign=Math.sign(dest-x);
    if(Math.abs(dest-x)<15) return;
    line(x,y,dest,y,color,4,[],alpha);
    line(dest-sign*14,y-9,dest,y,color,4,[],alpha);
    line(dest-sign*14,y+9,dest,y,color,4,[],alpha);
  }
  function base(){
    g.fillStyle=C.paper;g.fillRect(0,0,1920,1080);
    line(169,213,1746,213,C.grid,2);
    line(169,910,1746,910,C.grid,2);
    tag(169,963,'STOCK-FORWARD EXAMPLE',{c:C.text,size:22});
    txt(1746,963,single?'01 / ONE SCENARIO':'02 / ALL SCENARIOS',{size:22,bold:true,c:C.text,align:'right'});
  }
  function axes(){
    const {x0,x1,y0,y1}=chart;
    for(const y of [-10,0,10,20,30,40,50]){
      line(x0,Y(y),x1,Y(y),C.grid,2);
      txt(x0-16,Y(y)+8,String(y).replace('-','−'),{size:26,c:C.text,align:'right'});
    }
    for(const x of [-40,-20,0,20,40]){
      line(X(x),y1,X(x),y1+12,C.grid,2);
      txt(X(x),y1+48,String(x).replace('-','−'),{size:27,c:C.text,align:'center'});
    }
    line(X(0),y0,X(0),y1,C.ghost,2,[8,8]);
    txt(X(0)+14,y0+34,'Known stock mean',{size:26,c:C.text,bold:true});
    txt((x0+x1)/2,858,'Discounted stock price minus its $100 mean',{size:30,c:C.text,align:'center'});
    tag(202,243,'CONTRIBUTION TO EXPOSURE ESTIMATE ($)',{c:C.ink});
  }
  function one(t){
    const stock=smooth(t,.65,1.85), gap=ramp(t,1.5,2.15);
    const raw=ramp(t,2.6,3.3), calc=ramp(t,4.05,4.75);
    const move=smooth(t,5.1,7.4), settled=ramp(t,7.12,7.7), end=ramp(t,8,8.55);
    const x0=252,x1=1668, sx=x=>mix(x0,x1,(x-94)/21), ex=x=>mix(x0,x1,(x-3)/12);
    const known=sx(M.S0), actual=sx(example.x), live=sx(mix(M.S0,example.x,stock));
    const before=ex(example.y), after=ex(example.adjusted), adj=ex(mix(example.y,example.adjusted,move));
    tag(169,276,'01 / DISCOUNTED STOCK PRICE',{c:C.blue,size:29});
    tag(1746,276,'ONE SIMULATED SCENARIO',{c:C.text,size:24,align:'right'});
    line(x0,388,x1,388,C.grid,3);
    dot(known,388,12,C.blue);
    txt(known,351,'Known mean',{size:28,bold:true,align:'center'});
    txt(known,450,dollars(M.S0),{size:47,bold:true,c:C.blue,align:'center'});
    if(live-known>42) arrow(known+22,live-22,388,C.orange,stock);
    if(stock>0)dot(live,388,13,C.orange,stock);
    txt(actual,351,'This scenario',{size:28,bold:true,align:'center',a:gap});
    txt(actual,450,dollars(example.x),{size:47,bold:true,c:C.orange,align:'center',a:gap});
    txt((known+actual)/2,349,'+'+dollars(dev),{size:42,bold:true,c:C.orange,align:'center',a:gap});
    txt(960,515,'Use the distance from the known stock mean.',{size:32,bold:true,c:C.text,align:'center',a:gap*(1-calc)});
    txt(960,515,'Subtract '+M.beta.toFixed(3)+' × '+dollars(dev)+' ≈ '+dollars(correction),{size:39,bold:true,c:C.teal,align:'center',a:calc});
    line(169,548,1746,548,C.grid,2,[],raw);
    tag(169,605,'02 / CONTRIBUTION TO THE EXPOSURE ESTIMATE',{c:C.teal,size:29,a:raw});
    line(x0,728,x1,728,C.grid,3,[],raw);
    dot(before,728,12,C.orange,raw*(1-.67*move));
    txt(before,687,'Raw exposure',{size:28,bold:true,align:'center',a:raw});
    txt(before,788,dollars(example.y),{size:47,bold:true,c:C.orange,align:'center',a:raw});
    if(before-adj>44)arrow(before-22,adj+22,728,C.teal,move);
    if(move>0)dot(adj,728,14,C.teal,Math.min(1,move+.2));
    txt(after,687,'Adjusted contribution',{size:28,bold:true,align:'center',a:settled});
    txt(after,788,dollars(example.adjusted),{size:47,bold:true,c:C.teal,align:'center',a:settled});
    txt((before+after)/2,688,'−'+dollars(correction),{size:42,bold:true,c:C.teal,align:'center',a:settled});
    txt(960,866,'The stock stays at '+dollars(example.x)+'. Only this scenario’s contribution to the estimate changes.',{size:31,bold:true,c:C.text,align:'center',a:end});
  }
  function all(t){
    const p=smooth(t,3.5,7.45), showMean=ramp(t,7.45,8.2);
    const m=M.exact;
    g.save();g.beginPath();g.rect(chart.x0,chart.y0,chart.x1-chart.x0,chart.y1-chart.y0);g.clip();
    line(chart.x0,Y(m),chart.x1,Y(m),C.blue,3,[10,8],.37+.63*showMean);
    if(showMean<1){
      const slope=(1-p)*M.beta;
      line(X(chart.xMin),Y(m+slope*chart.xMin),X(chart.xMax),Y(m+slope*chart.xMax),p>.58?C.teal:C.orange,3,[8,8],.6*(1-showMean));
    }
    for(const [i,d] of data.entries()){
      const x=X(d.x-M.S0), old=Y(d.y), yy=Y(mix(d.y,d.adjusted,p));
      if(p>0)dot(x,old,i===focus?9:5,C.orange,.15*p);
      if(p>0&&p<1)line(x,old,x,yy,C.teal,i===focus?3:2,[],i===focus?.72:.24);
      const color=p>.36?C.teal:C.orange;
      dot(x,yy,i===focus?12:7,color,i===focus?1:.80,i===focus?C.ink:null);
    }
    g.restore();
    const a=1290;
    txt(chart.x1+12,Y(m)+8,dollars(m),{size:25,bold:true,c:C.blue,a:showMean});
    tag(a,299,'SAME 64 SCENARIOS');
    txt(a,356,'Every point moves vertically.',{size:32,bold:true});
    txt(a,397,'Its stock price stays fixed.',{size:29,c:C.text});
    tag(a,500,'EXPECTED AVERAGE ACROSS RUNS',{c:C.blue,a:showMean});
    txt(a,557,'Raw estimate',{size:30,c:C.text,a:showMean});
    txt(1744,557,dollars(m),{size:44,c:C.blue,bold:true,align:'right',a:showMean});
    txt(a,617,'Adjusted estimate',{size:30,c:C.text,a:showMean});
    txt(1744,617,dollars(m),{size:44,c:C.blue,bold:true,align:'right',a:showMean});
    line(a,647,1744,647,C.grid,2,[],showMean);
    txt(a,704,'Same expected average.',{size:32,bold:true,a:showMean});
    txt(a,747,'Less variation from run to run.',{size:30,c:C.teal,bold:true,a:showMean});
    txt(a,806,'One batch’s averages can differ.',{size:26,c:C.text,a:showMean});
  }
  function frame(t){base();if(single)one(t);else{axes();all(t);}}
  const state={t:0};
  const tl=gsap.timeline({paused:true});
  tl.to(state,{t:D,duration:D,ease:'none',onUpdate:()=>frame(state.t)},0);
  frame(0);window.__timelines??={};window.__timelines[kind]=tl;
})();
