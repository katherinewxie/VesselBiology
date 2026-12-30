// Async function body, run at every supported viewport. Restore the displayed defaults.
const stGet = key => document.getElementById("st-" + key);
const stRequire = (ok, text) => { if (!ok) throw Error("Steele — " + text); };
const stSet = (id, index) => {
  const control = stGet(id);
  control.selectedIndex = index;
  control.dispatchEvent(new Event("change", {bubbles: true}));
};
const stData = JSON.parse(stGet("data").textContent);
const stGene = stGet("gene-chart"), stDensity = stGet("density");
await Promise.all([stGene.drawn, stDensity.drawn]);
stRequire(stGene.querySelector(".main-svg") && stDensity.querySelector(".main-svg"), "missing plots");
for (let i=0; i<5; i++) {
  stSet("gene", i);
  await checkPlot(stGene);
  const pair = stData.genes[stGet("gene").value];
  const series = pair.filter(r => r.values.length);
  stRequire(stGene.data.length === 2 * series.length, "estimable groups");
  series.forEach((r, j) => {
    const points = stGene.data[2*j].x, mean = stGene.data[2*j+1];
    const ordered = [...r.values].sort((a,b) => a-b);
    stRequire(points.every((x,i) => x===ordered[i]), "donor positions");
    stRequire(points.length === r.n && Math.abs(points.reduce((x,y)=>x+y,0)/r.n - mean.x[0]) < 1e-9, "donor estimates");
    stRequire(Math.abs(mean.x[0]+mean.error_x.array[0]-r.hi) < 1e-9 &&
              Math.abs(mean.x[0]-mean.error_x.arrayminus[0]-r.lo) < 1e-9, "gene interval");
  });
}
stSet("gene",0);
await stGene.drawn;
await showFinding("steele-width");
for (let i=0; i<3; i++) {
  stSet("width",i);
  await checkPlot(stDensity);
  const estimates = stData.density[stGet("width").value];
  stDensity.data.forEach((trace,j) => trace.x.forEach((v,k) => {
    const q = estimates[j][k];
    stRequire(Math.abs(v-100*(Math.pow(2,q.mean)-1)) < 1e-9 &&
      Math.abs(v-trace.error_x.arrayminus[k]-100*(Math.pow(2,q.lo)-1)) < 1e-9 &&
      Math.abs(v+trace.error_x.array[k]-100*(Math.pow(2,q.hi)-1)) < 1e-9, "width estimate");
  }));
}
stSet("width",0);
await stDensity.drawn;
const stImages = [...document.querySelectorAll("#st-widths img")];
await Promise.all(stImages.map(img => img.decode()));
stRequire(stImages.length===4 && stImages.every((img,i) =>
  img.naturalWidth===2276 && img.naturalHeight===560 && Math.abs(img.clientWidth-img.clientHeight)<=1 &&
  getComputedStyle(img).objectFit==="cover" && Math.abs(parseFloat(img.style.objectPosition)-100*i/3)<.001),
  "width montage");
await showFinding("steele-residency");
stData.residency.forEach((r,i) => {
  const t=stGet("resident").data[i], v=t.x[0];
  stRequire(Math.abs(2**v-r.mean)<1e-8 && Math.abs(2**(v+t.error_x.array[0])-r.hi)<1e-8 &&
    Math.abs(2**(v-t.error_x.arrayminus[0])-r.lo)<1e-8, "residency intervals");
});
await showFinding("steele-veins");
stRequire(stGet("veins").data[0].y.every((v,i)=>v===stData.cdh23[i]) &&
  stData.cdh23.filter(v=>v>0).length===13, "CDH23 donor bars");
await showFinding("steele-walls");
const stPairs=stGet("pairs");
for (let j=0;j<stGet("fraction").options.length;j++) {
  stSet("fraction",j);
  await checkPlot(stPairs);
  const r=stData.radial[stGet("fraction").value];
  stRequire(stPairs.data.length===2 && r.pairs.length===8, "near and far plot");
  stPairs.data.forEach((t,i)=>{
    stRequire(t.x.every((x,k)=>Math.abs(x-100*r.pairs[k][i])<1e-8), "matched fractions");
    stRequire(Math.abs(t.x.reduce((x,y)=>x+y,0)/800 - (i?r.far:r.near))<1e-8,"donor means");
  });
}
stSet("fraction",0); await stPairs.drawn;
stPairs.emit("plotly_click",{points:[{pointNumber:2}]});
await paint();
stRequire(stGet("donor").value==="3" && location.hash==="#st-fields" && onScreen(stGet("fields")),"donor link");
const stLeft = stGet("left").getContext("2d"), stRight = stGet("right").getContext("2d");
const stSize=224*224;
for (let i=0; i<16; i++) {
  stSet("donor",Math.floor(i/2));
  stSet("field",i%2);
  const field = stData.fields[i], raw = atob(field.planes);
  stRequire(raw.length === 5*stSize && stGet("counts").textContent.startsWith(field.cells.length + " "), "field count");
  for (let j=0; j<4; j++) {
    stSet("stain",j);
    const tile = stLeft.getImageData(0,0,672,672).data;
    for (let p=25; p<209*224; p+=787) {
      const dapi = raw.charCodeAt(p), channel = j===3 ? 0 : raw.charCodeAt((1+j)*stSize+p);
      const k = (3*(p%224)+1 + (3*Math.floor(p/224)+1)*672)*4;
      const expected = new Uint8ClampedArray([5+dapi*.52+channel*.15,10+dapi*.51+channel,24+dapi+channel*.63]);
      stRequire(expected.every((v,k2)=>tile[k+k2]===v), "stain pixels " + i + "/" + j);
    }
  }
}
stSet("donor",4);
stSet("field",0);
stSet("stain",0);
const stBase = stRight.getImageData(0,0,672,672).data;
for (const key of ["cells","bands"]) {
  stGet(key).click();
  const next = stRight.getImageData(0,0,672,672).data;
  stRequire(next.some((v,j) => stBase[j] !== v), key + " toggle");
  stGet(key).click();
}
const stMark = stData.fields[8].cells.find(c => c[2] & 19);
const stBox = stGet("right").getBoundingClientRect();
stGet("right").dispatchEvent(new MouseEvent("click", {
  clientX: stBox.x + stBox.width * stMark[0]/2240, clientY: stBox.y + stBox.height * stMark[1]/2240
}));
stRequire(stGet("counts").textContent.includes("µm from"), "marker pick");
for (const key of ["ArrowRight","ArrowLeft","Escape"]) {
  stGet("right").dispatchEvent(new KeyboardEvent("keydown", {key}));
  stRequire(stGet("counts").textContent.includes("µm from") === (key !== "Escape"), "marker key " + key);
}
for (const id of ["evidence","anatomy","followup"]) {
  await showFinding(stGet(id).closest("article").id);
  const panel = stGet(id), toggle = panel.querySelector("summary");
  const old = panel.open;
  toggle.click();
  stRequire(panel.open !== old, id + " details");
  toggle.click();
}
stRequire(stGet("anatomy").querySelectorAll("tbody tr").length === 18, "anatomy rows");
return {donorTests:5, nearFar:8, donorLink:true, residency:5, veinDonors:14, widthSettings:3, tissueFields:16, stainViews:64, layerToggles:2, markerPick:true, markerKeys:3, details:3};
