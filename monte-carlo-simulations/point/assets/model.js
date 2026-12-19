/* Deterministic risk-neutral Black–Scholes maturity exposure. Works in Node and browsers. */
(function (out) {
  const S0=100, K=100, r=0.03, sigma=0.20, T=1, discount=Math.exp(-r*T);
  const d1=(Math.log(S0/K)+(r+sigma*sigma/2)*T)/(sigma*Math.sqrt(T)), d2=d1-sigma*Math.sqrt(T);
  function normalCDF(x) {
    const t=1/(1+0.2316419*Math.abs(x));
    const upper=Math.exp(-x*x/2)/Math.sqrt(2*Math.PI)*t*(0.319381530+t*(-0.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));
    return x<0?upper:1-upper;
  }
  const exact=S0*normalCDF(d1)-discount*K*normalCDF(d2);
  const EX2=S0*S0*Math.exp(sigma*sigma*T);
  const EXY=EX2*normalCDF(d1+sigma*Math.sqrt(T))-discount*K*S0*normalCDF(d1);
  const beta=(EXY-S0*exact)/(EX2-S0*S0); // population coefficient for this model
  function normal(seed) {
    return function () {
      const u=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0; return (seed+0.5)/4294967296;};
      return Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u());
    };
  }
  function sample(z) {
    const stock=S0*Math.exp((r-sigma*sigma/2)*T+sigma*Math.sqrt(T)*z);
    const x=discount*stock, y=discount*Math.max(stock-K,0);
    return {z,stock,x,y,adjusted:y-beta*(x-S0)};
  }
  function mean(a){return a.reduce((s,y)=>s+y,0)/a.length;}
  function sd(a){const m=mean(a);return Math.sqrt(a.reduce((s,y)=>s+(y-m)**2,0)/(a.length-1));}
  function experiment({runs=2000, n=64, seed=0x19f034bc}={}) {
    if(runs<2||n<2||n%2) throw Error('Need at least 2 runs and an even payoff budget.');
    const rand=normal(seed), plain=[], anti=[], control=[];
    for(let k=0;k<runs;k++){
      let p=0,a=0,c=0;
      for(let j=0;j<n;j+=2){
        const z=rand(), u=rand(), first=sample(z), second=sample(u), reflected=sample(-z);
        p+=first.y+second.y; a+=first.y+reflected.y; c+=first.adjusted+second.adjusted;
      }
      plain.push(p/n); anti.push(a/n); control.push(c/n);
    }
    return {runs,n,plain,anti,control,se:[plain,anti,control].map(sd)};
  }
  Object.assign(out,{S0,K,r,sigma,T,exact,beta,normal,sample,mean,sd,experiment});
})(globalThis.MonteCarlo={});
