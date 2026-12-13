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
  const {stars,base,disc,names}=data;
  if(opts.hide) return {svg:base,count:0,highlights:0};
  // Keep catalogue IDs stable and label only the heavy-line star groups.
  const labelled=base.replace(/<g id="at-(\d+)"[^>]*>/g,(tag,id)=>{
    const star=names[id];
    if(!star) return tag;
    const core=star.role==='core';
    const label=core?'Ojiig core (Big Dipper)':'Estimated match for the '+star.role.replace('-',' ');
    return tag.slice(0,-1)+' data-name="'+star.name+'" data-hip="'+star.hip+'"'+
      ' data-ojiig-match="'+(core?'documented':'estimated')+'" data-role="'+star.role+'">'+
      '<title>'+star.name+' · HIP '+star.hip+' · '+label+'</title>';
  });
  const {limit,style,accent,size,light}=opts;
  const points=[],rays=[],batches=new Map();
  let count=0;
  for(const [x,y,m,bv,id] of stars){
    if(m>limit) break;
    count++;
    const c=colour(bv);
    const r=(.58 + 11.7 * Math.pow(.735,m-2))*size/100;
    // Keep only prominent stars clear of the word as a whole.
    const pointExtent=style!=='round' && m<=accent ? r*2.7 : r;
    function near(x0,y0,x1,y1){
      return Math.hypot(Math.max(x0-x,0,x-x1),Math.max(y0-y,0,y-y1))<pointExtent+6;
    }
    if(opts.clear!==false && m<=6.5 && (near(541,741,1786,855)||near(541,840,642,921))) continue;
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
  // Trace the actual Didot outlines behind the letters, including the descending p.
  const clearance=opts.clear===false?'':'<use xmlns:xlink="http://www.w3.org/1999/xlink" xlink:href="#wordmark" stroke="#070d1e" stroke-width="24" stroke-linejoin="round"/>';
  const layer='<defs><clipPath id="disc-clip"><circle cx="'+cx+'" cy="'+cy+'" r="'+rad+'"/></clipPath></defs>\n'+
    '<g id="starfield" clip-path="url(#disc-clip)" data-count="'+count+'" data-limit="'+(limit===18?'all':limit)+'" data-style="'+style+'">\n'+
    '<g stroke-linecap="round" fill="none">'+faint.join('')+'</g>'+points.join('')+rays.join('')+clearance+'</g>\n';
  const marker=opts.throughMesh?'<path id="ring"':'<path id="backing"';
  const svg=labelled.replace(marker,layer+marker).replace('</metadata>',
    ' AT-HYG v3.2 background, same oblique Lambert cylindrical equal-area projection. Visual magnitudes and B−V colours mapped for display.</metadata>');
  return {svg,count,highlights:rays.length};
}
if(typeof module!=='undefined' && module.exports){
  const fs=require('fs');
  const data=JSON.parse(fs.readFileSync(0,'utf8'));
  process.stdout.write(render(data,JSON.parse(process.argv[2])).svg);
}
