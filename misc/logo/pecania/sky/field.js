// The browser preview and the exported SVGs use this same renderer.
const colours = ['#a8caff','#bcd8ff','#d5e8ff','#e8f2ff','#fffaf1','#ffe9cc',
                 '#ffdaaa','#ffcc89','#ffb87a','#ffa478','#ff9367','#eff4ff'];
function colour(bv){
  return colours[bv==null?11:Math.min(10, Math.max(0,Math.round((bv+.3)*5)))];
}
function star(x,y,r,style){
  const arm=r*2.7;
  const shape=style==='four'?'M0 -1 .22 -.23 .85 0 .22 .23 0 1 -.22 .23 -.85 0 -.22 -.23Z':
      'M0 -1 .13 -.29 .51 -.51 .29 -.13 1 0 .29 .13 .51 .51 .13 .29 0 1 -.13 .29 -.51 .51 -.29 .13 -1 0 -.29 -.13 -.51 -.51 -.13 -.29Z';
  return '<path transform="translate('+x+' '+y+') scale('+arm.toFixed(3)+')" d="'+shape+'"/>';
}
function render(data,opts){
  const {stars,base,disc}=data;
  const {limit,style,accent,size,light}=opts;
  const points=[],rays=[],batches=new Map();
  let count=0;
  if(!opts.hide) for(const [x,y,m,bv,id] of stars){
    if(m>limit) break;
    count++;
    const c=colour(bv);
    const r=(.58 + 11.7 * Math.pow(.735,m-2))*size/100;
    // Keep complete points away from the type, including the descending p.
    const pointExtent=style!=='round' && m<=accent ? r*2.7 : r;
    function near(x0,y0,x1,y1){
      return Math.hypot(Math.max(x0-x,0,x-x1),Math.max(y0-y,0,y-y1))<pointExtent+18;
    }
    if(opts.clear!==false && (near(541,741,1786,855)||near(541,840,642,921))) continue;
    const a=Math.min(1,1.65/(1+Math.exp((m-6.65)*.54)))*light/100;
    if(style!=='round' && m<=accent){
      rays.push('<g id="at-'+id+'" fill="'+c+'" opacity="'+a.toFixed(3)+'">'+star(x,y,r,style)+'</g>');
    }else if(m<=7){
      points.push('<circle id="at-'+id+'" cx="'+x+'" cy="'+y+'" r="'+r.toFixed(3)+'" fill="'+c+'" opacity="'+a.toFixed(3)+'"/>');
    }else{
      // Group dim stars by colour and quarter magnitude. A round-capped
      // zero-length stroke is a circle in SVG. Use a tiny segment for portability.
      const bin=Math.round(m*4)/4, key=c+bin;
      if(!batches.has(key)) batches.set(key,{c,bin,d:[]});
      batches.get(key).d.push('M'+x+' '+y+'h.001');
    }
  }
  const faint=[];
  for(const {c,bin,d} of batches.values()){
    const diameter=(.58 + 11.7*Math.pow(.735,bin-2))*size/50;
    const a=Math.max(.012,1.65/(1+Math.exp((bin-6.65)*.54)))*light/100;
    faint.push('<path stroke="'+c+'" stroke-width="'+diameter.toFixed(3)+'" opacity="'+a.toFixed(3)+'" d="'+d.join('')+'"/>');
  }
  const [cx,cy,rad]=disc;
  const layer='<defs><clipPath id="disc-clip"><circle cx="'+cx+'" cy="'+cy+'" r="'+rad+'"/></clipPath></defs>\n'+
    '<g id="starfield" clip-path="url(#disc-clip)" data-count="'+count+'" data-limit="'+(limit===18?'all':limit)+'" data-style="'+style+'">\n'+
    '<g stroke-linecap="round" fill="none">'+faint.join('')+'</g>'+points.join('')+rays.join('')+ '</g>\n';
  const marker=opts.throughMesh?'<path id="ring"':'<path id="backing"';
  const svg=opts.hide?base:base.replace(marker,layer+marker).replace('</metadata>',
    ' AT-HYG v3.2 background, same oblique Lambert cylindrical equal-area projection. Visual magnitudes and B−V colours mapped for display.</metadata>');
  return {svg,count,highlights:rays.length};
}
if(typeof module!=='undefined' && module.exports){
  const fs=require('fs');
  const data=JSON.parse(fs.readFileSync(0,'utf8'));
  process.stdout.write(render(data,JSON.parse(process.argv[2])).svg);
}
