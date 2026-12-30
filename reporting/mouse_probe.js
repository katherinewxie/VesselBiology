// Body of the async browser probe. Test archived pixels and restore the entry state.
const muRoot = document.getElementById("mouse-study");
const mu = key => document.getElementById("mu-"+key);
const muCheck = (ok,what) => {if (!ok) throw Error("Mouse probe · "+what)};
const muSet = (id,val) => {
  const c = mu(id);
  if (c.type === "checkbox") c.checked = val;
  else c.value = val;
  c.dispatchEvent(new Event("change", {bubbles:true}));
};
await showFinding("mouse");
await muRoot.mouseReady;
muCheck(muRoot.dataset.ready === "true" && !mu("status").textContent, "initial render");
const muData = JSON.parse(mu("data").textContent);
const geo = muData.geometry, graph = mu("thresholds");
muCheck(geo.pairs.length===32 && [0,1].every(j => new Set(geo.pairs.map(v=>v[j])).size===32),
  "unique matches");
muCheck(mu("guide").value==="pair-"+geo.start && geo.start===9, "first pair");
const columns = get("mouse-matching").querySelectorAll("tbody tr");
muCheck(columns.length===6 && geo.limits.join()==="100,15,2000,0.1,0.1,120", "six calipers");
let pairMeasures = 0;
for (const mode of ["area","density"]) {
  muSet("geometry",mode);
  for (const level of [3,2,1,0]) {
    muSet("threshold",String(level));
    await checkPlot(graph);
    const key=geo[mode][level], metric=geo.metrics[key];
    muCheck(graph.dataset.measure===key && !mu("tied").hidden===!!metric.tied, "paired measure");
    const order = graph.data[1].customdata;
    muCheck(order.length===32 && new Set(order).size===32,"all pairs shown");
    const sums=[0,0];
    let previous=Infinity;
    const signs=[0,0,0];
    order.forEach((id,i) => {
      const values = geo.pairs[id].map((tile,j) => {
        const num = muData.samples[j].fields[tile].counts;
        const base = mode==="area" ? 4 : 1;
        const count = level===3 ? num[base]-num[base+2] : num[base+level];
        const value = (mode==="area" ? 100 : 1e6)*count/num[0];
        muCheck(value===graph.data[1+j].y[i] && value===graph.data[0].y[3*i+j]
          && graph.data[1+j].customdata[i]===id, "connected pair endpoint");
        sums[j]+=value;
        return value;
      });
      const d=values[1]-values[0];
      muCheck(d<=previous,"sort by difference");
      previous=d;
      signs[1+Math.sign(d)]++;
    });
    muCheck(signs.join()===[metric.lower,metric.tied,metric.higher].join() &&
      mu("directions").textContent.includes("higher in "+metric.higher+" pairs"), "direction count");
    ["sensitive","resistant"].forEach((side,j)=>{
      muCheck(mu(side).textContent===(sums[j]/order.length).toFixed(mode==="area"?3:1)+
        (mode==="area"?"%":""), "mean of rates");
    });
    pairMeasures++;
  }
}
muCheck(mu("directions").textContent.includes("23 pairs") && mu("change").textContent==="+62.1",
  "paired density change");
// Exercise the actual Plotly hit target, not just the separate pair selector.
graph.scrollIntoView({block:"center"});
await paint();
const point = graph.querySelectorAll(".scatterlayer .trace .point")[0].getBoundingClientRect();
const target = graph.querySelector(".nsewdrag");
const pointId = graph.data[1].customdata[0];
const pointer = type => target.dispatchEvent(new MouseEvent(type, {
  view:window,button:0,buttons:type==="mousedown"?1:0,bubbles:true,cancelable:true,
  clientX:point.x+point.width/2,clientY:point.y+point.height/2
}));
pointer("mousemove");
await new Promise(resolve=>setTimeout(resolve,130));
pointer("mousedown"); pointer("mouseup"); pointer("click");
await paint();
muCheck(mu("guide").value==="pair-"+pointId && onScreen(get("mouse-maps")), "open pair from plot");
document.querySelector('a[href="#mouse-maps"]').click();
await paint();
muCheck(onScreen(get("mouse-maps")),"map link");
const muBytes = await Promise.all(muData.samples.map(async (s,j) => {
  await mu("map"+j).querySelector("img").decode();
  const bytes = Uint8Array.from(atob(s.packed), c => c.charCodeAt(0));
  const raw = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  const pixels = new Uint8Array(await new Response(raw).arrayBuffer());
  muCheck(s.fields.length === [242,351][j] && pixels.length === 40000*s.fields.length, "tile count");
  s.fields.forEach((t,n) => {
    const freq = new Uint32Array(16);
    for (let p=n*40000; p<(n+1)*40000; p++) freq[(pixels[p]>>4)&7]++;
    muCheck(40000-freq[0]===t.area && freq[2]===t.unknown &&
      freq[3]+freq[4]===t.direct && freq[4]+freq[6]===t.multi &&
      t.direct+freq[5]+freq[6]===t.wall, "evidence counts");
  });
  return pixels;
}));
const muPalette = [null,null,[189,152,255],[255,199,84],[76,246,205],[255,103,139],[255,103,139]];
const muDark = [9,23,36];
const muTones = Array.from({length:16}, (_,i)=>[13+8*i,26+11*i,48+13*i]);
const muPixels = id => {
  const c=mu(id);
  return c.getContext("2d").getImageData(0,0,c.width,c.height).data;
};
let mapMatches=0;
muSet("mark",true);
for (const side of [0,1]) {
  const map=mu("map"+side), markers=map.querySelectorAll("i");
  muCheck(markers.length===geo.pairs.length, "pair locations on map");
  markers.forEach((marker,k)=>{
    const b=marker.getBoundingClientRect();
    muCheck(b.width>0 && b.height>0,"visible pair marker");
    marker.dispatchEvent(new MouseEvent("click", {
      clientX:b.left+b.width/2,clientY:b.top+b.height/2,bubbles:true
    }));
    muCheck(mu("guide").value==="pair-"+k &&
      geo.pairs[k].every((i,j)=>+mu("view"+j).dataset.index===i), "pair from map");
    mapMatches++;
  });
}
muSet("mark",false);
muCheck(!visible(mu("map0").querySelector("i")), "hide matched locations");
let matchedOverlayChecks=0;
for (let k=0; k<geo.pairs.length; k++) {
  muSet("guide","pair-"+k);
  const features=mu("features").querySelectorAll("tbody tr");
  const [s,r]=geo.features[k];
  muCheck(!mu("balance").hidden && features.length===6, "feature readout");
  let cost=0;
  geo.limits.forEach((limit,i) => {
    const gap=Math.abs(s[i]-r[i]);
    muCheck(gap<=limit && features[i].cells[0].textContent===geo.labels[i], "feature limit");
    const share=features[i].querySelector(".mu-gap");
    muCheck(share.textContent===(100*gap/limit).toFixed(1)+"%" &&
      Math.abs(parseFloat(share.querySelector("i").style.width)-100*gap/limit)<=.05001, "share of matching limit");
    cost+=(gap/limit)**2;
    const unit=i===3 || i===4 ? 100 : 1;
    [s[i],r[i],gap,limit].forEach((val,c)=>{
      const reading=parseFloat(features[i].cells[c+1].textContent.replaceAll(",",""));
      muCheck(Math.abs(reading-val*unit)<=.005001,"match features and differences");
    });
  });
  muCheck(mu("features").querySelector("caption").textContent.includes(cost.toFixed(3)), "match cost");
  for (const [level,layer] of ["all","multi","four","small"].entries()) {
    muSet("layer",layer);
    geo.pairs[k].forEach((n,j) => {
      const t=muData.samples[j].fields[n], view=mu("view"+j).dataset;
      const raw=muPixels("raw"+j), image=muPixels("view"+j);
      const anchors = level===3 ? t.counts[1]-t.counts[3] : t.counts[1+level];
      const wall = level===3 ? t.counts[4]-t.counts[6] : t.counts[4+level];
      muCheck(+view.index===n && view.matched==="true" && +view.area===t.counts[0]
        && +view.visible===wall, "paired area and field");
      muCheck(mu("read"+j).textContent.includes((1e6*anchors/t.counts[0]).toFixed(2)+" profiles/mm²"),
        "paired rate");
      let area=0;
      for(let y=0;y<200;y++) for(let x=0;x<200;x++) {
        const p=y*200+x, v=muBytes[j][n*40000+p], c=(v>>4)&7;
        const keep=t.mask[Math.floor(y/25)] & (1 << Math.floor(x/25));
        const dapi=c ? muTones[v%16] : muDark;
        const show=[c>2,c===4||c===6,v&128,c>2&&!(v&128)][level];
        const overlay=!keep ? muDark : show ? muPalette[c] : dapi;
        if (keep && c) area++;
        for(let ch=0;ch<3;ch++) muCheck(raw[4*p+ch]===dapi[ch] && image[4*p+ch]===overlay[ch],
          "masked paired image");
      }
      muCheck(area===t.inside, "mask orientation");
      matchedOverlayChecks++;
    });
  }
}
muSet("layer","all"); muSet("number0","1");
muCheck(mu("balance").hidden && mu("selection").textContent.includes("Independent fields")
  && [0,1].every(j=>mu("view"+j).dataset.matched==="false") && !mu("features").childElementCount,
  "manual selections release both fields");
let muDraws = 0;
for (let k=0; k<5; k++) {
  muSet("guide",String(k));
  for (const layer of ["all","direct","multi","four","small","mask"]) {
    muSet("layer",layer);
    muSet("unknown",k%2===0);
    muData.samples.forEach((s,j) => {
      const raw = muPixels("raw"+j), view = muPixels("view"+j);
      const n = s.presets[k], start = 40000*n;
      muCheck(+mu("view"+j).dataset.index === n, "preset field");
      for (let p=0; p<40000; p++) {
        const value=muBytes[j][start+p], c=(value>>4)&7;
        const dapi = c ? muTones[value%16] : muDark;
        const enabled = layer==="multi" ? [4,6] : layer==="direct" ? [3,4] : [3,4,5,6];
        const overlay = (layer==="four" ? (value&128) : layer==="small" ?
          (c>2 && !(value&128)) : enabled.includes(c)) || (c===2 && k%2===0)
          ? muPalette[c] : layer==="mask" ? muDark : dapi;
        for (let ch=0; ch<3; ch++) muCheck(
          raw[4*p+ch]===dapi[ch] && view[4*p+ch]===overlay[ch], "DAPI and overlay pixels");
      }
      muDraws++;
    });
  }
}
muSet("layer","all"); muSet("unknown",false); muSet("guide","0");
muData.samples.forEach((s,j) => {
  const node=mu("map"+j), image=mu("view"+j);
  node.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowLeft",bubbles:true,cancelable:true}));
  muCheck(+image.dataset.index !== s.presets[0] && mu("guide").value==="-1","map keyboard");
  const b=node.getBoundingClientRect(), t=s.fields[s.presets[2]];
  node.dispatchEvent(new MouseEvent("click",{
    clientX:b.left+b.width*(t.col+.5)/43,clientY:b.top+b.height*(t.row+.5)/16,bubbles:true}));
  muCheck(+image.dataset.index===s.presets[2], "map pointer");
});

let muScanned=0;
muData.samples.forEach((s,j) => {
  const number="number"+j, view=mu("view"+j);
  for (let i=0; i<s.fields.length; i++) {
    muSet(number,String(i+1));
    muCheck(+view.dataset.index===i && +view.dataset.visible===s.fields[i].wall, "numbered field");
    muCheck(mu("read"+j).textContent.includes("DAPI at 1 µm"), "detail pitch");
    const raw=muPixels("raw"+j), image=muPixels("view"+j);
    for (let p=0; p<40000; p++) {
      const v=muBytes[j][i*40000+p], c=(v>>4)&7;
      const dapi=c ? muTones[v%16] : muDark, overlay=c>2 ? muPalette[c] : dapi;
      for(let ch=0;ch<3;ch++) muCheck(raw[4*p+ch]===dapi[ch] && image[4*p+ch]===overlay[ch], "1 µm field pixel");
    }
    muScanned++;
  }
  muCheck(mu("next"+j).disabled && !mu("prev"+j).disabled, "last field");
  mu("prev"+j).click();
  muCheck(+view.dataset.index===s.fields.length-2, "previous field");
  muSet(number,"1");
  muCheck(mu("prev"+j).disabled, "first field");
  mu("next"+j).click();
  muSet(number,"0");
  muCheck(+view.dataset.index===1 && +mu(number).value===2, "reject invalid field");
});
const muWidth=mu("view0").getBoundingClientRect().width;
muSet("large",true);
muCheck(mu("view0").getBoundingClientRect().width>1.9*muWidth &&
  document.documentElement.scrollWidth<=document.documentElement.clientWidth+1,"enlarged view");
muSet("large",false);
muSet("guide","pair-"+geo.start);
await showFinding("mouse-mural");
muData.mural.forEach(([n,total],i)=>muCheck(Math.abs(mu("neighbors").data[0].x[i]-100*n/total)<1e-9,
  "mural profile shares"));
const muDetails = mu("stains"), muWasOpen = muDetails.open;
if (!muWasOpen) muDetails.querySelector("summary").click();
muCheck(muDetails.open,"stain controls");
let muImages = 0;
for (const ch of ["dapi","mixed","boundary","ribosomal"]) {
  muSet("channel",ch);
  for (let k=0; k<3; k++) {
    muSet("case",String(k)); muSet("outline",false); await muRoot.mouseStains;
    const raw = [0,1,2,3].map(j => muPixels("stain"+j));
    muSet("outline",true); await muRoot.mouseStains;
    raw.forEach((image,j) => {
      const meta=mu("stain"+j).dataset, marked=muPixels("stain"+j);
      const item=muData.stains[j%2][2*k+Math.floor(j/2)];
      muCheck(meta.ch===ch && +meta.n===k && +meta.area===item.area, "focus image identity");
      let altered=0;
      for(let i=0; i<image.length; i+=4) {
        muCheck(image[i]===image[i+1] && image[i]===image[i+2], "unmarked channel");
        if(marked[i]!==marked[i+1]) altered++;
      }
      muCheck(altered>0 && altered===+meta.outline && altered<=item.area, "stain outline count");
      muImages++;
    });
  }
}
muSet("channel","dapi"); muSet("case","0"); await muRoot.mouseStains;
if (!muWasOpen) muDetails.querySelector("summary").click();
await showFinding("mouse-biology");
get("mouse-biology").querySelector('.lead a[href="#mu-definitions"]').click();
await paint();
const definitions = mu("definitions"), genes = [...definitions.querySelectorAll(".mu-genes")];
muCheck(onScreen(mu("definitions-title")) && location.hash==="#mu-definitions",
  "cell definitions bookmark");
muCheck(genes.length===2 && genes.every(p=>visible(p) && p.querySelectorAll("i").length===12)
  && new Set(genes.flatMap(p=>[...p.querySelectorAll("i")].map(i=>i.textContent))).size===24,
  "distinct melanoma and division panels");
const countRows = definitions.querySelectorAll("tbody tr");
muCheck(countRows.length===2 && definitions.querySelector(".table-wrap").scrollWidth<=definitions.clientWidth+1,
  "cell counts fit");
muData.chart.fraction.values.forEach((series,j)=>{
  const [pct,,,positive,tumor] = series[0], cells = countRows[j].cells;
  muCheck(cells[2].textContent===tumor.toLocaleString("en-US")
    && cells[3].textContent===positive.toLocaleString("en-US") && cells[4].textContent===pct.toFixed(1)+"%",
    "tumor denominator and division-positive count");
});
await showFinding("mouse-biology");
for (const [key,metric] of Object.entries(muData.chart)) {
  muSet("metric",key);
  await checkPlot(mu("plot"));
  const plot=mu("plot");
  muCheck(mu("measure").textContent===metric.label && mu("support").querySelector("caption").textContent===metric.label,
    "measurement and units in title and table");
  muCheck(plot.querySelector(".main-svg") && plot.data.length===2 &&
          mu("support").querySelectorAll("tbody tr").length===10,"distance chart and support");
  plot.data.forEach((trace,j) => trace.y.forEach((v,i) => {
    const [value,lo,hi,y,z]=metric.values[j][i+1];
    muCheck(Math.abs(v-(key==="fraction"?100:1e6)*y/z)<1e-8 && Math.abs(v-value)<1e-8 &&
      Math.abs(v-trace.error_y.arrayminus[i]-lo)<1e-8 && Math.abs(v+trace.error_y.array[i]-hi)<1e-8,
      "distance chart estimate or uncertainty");
  }));
}
muSet("metric","fraction"); await checkPlot(mu("plot"));
for (const [id,group,table] of [["mouse-endothelium","endothelium","ec"],["mouse-rna","tumor","rna"]]) {
  await showFinding(id);
  const d = mu(table).closest("details");
  d.querySelector("summary").click();
  muCheck(d.open && mu(table).parentElement.scrollWidth<=mu(table).parentElement.clientWidth+1,"RNA table "+id);
  muData.expression[group].forEach((row,k)=>{
    const t = mu(group).data[k], v=t.x[0];
    muCheck(Math.abs(2**v-row.resistant/row.sensitive)<1e-8 &&
      Math.abs(2**(v+t.error_x.array[0])-row.hi)<1e-8 && Math.abs(2**(v-t.error_x.arrayminus[0])-row.lo)<1e-8,
      "RNA ratio "+row.label);
    muCheck(mu(table).tBodies[0].rows[k].cells[3].textContent===row.mean.toFixed(3)+"×","Table "+row.label);
  });
  d.querySelector("summary").click();
}
return {markerPanels:genes.length, cellCounts:countRows.length, thresholdMeasures:pairMeasures,
  matchedPairs:geo.pairs.length, matchedFields:geo.pairs.flat().length,
  matchedOverlayChecks, mapMatches, pairClick:true, muralShares:2, expressionRatios:5, fields:muScanned,
  overlayChecks:muDraws, enlarged:true, focusChannels:muImages, plots:5, keyboard:true, pointer:true};
