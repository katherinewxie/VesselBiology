// Injected only for validation. Confirm the numerical response to every selector.
const out={errors:[],hovers:0,lineages:0,ratios:0,states:0,contrasts:0,modules:0,associations:0,cells:0,tiles:0};
addEventListener("error",e=>out.errors.push(e.message+" @ "+e.lineno+":"+e.colno));
addEventListener("unhandledrejection",e=>out.errors.push(String(e.reason)));
addEventListener("securitypolicyviolation",e=>out.errors.push("CSP "+e.violatedDirective+" "+e.blockedURI));
const byId=id=>document.getElementById(id);
const all=s=>Array.from(document.querySelectorAll(s));
const pause=ms=>new Promise(r=>setTimeout(r,ms));
function ok(v,why){if(!v)throw Error(why)}
function choose(id,v) {
  const el=byId(id);el.value=v;ok(el.value===v,"Missing "+id+" = "+v);
  el.dispatchEvent(new Event("change",{bubbles:true}));
}
const choices=k=>Array.from(byId(k).options,o=>o.value);
const press=(id,name)=>{
  const button=byId(id+"-"+name);
  button.click();ok(button.getAttribute("aria-pressed")==="true" &&
    all("#"+id+" [aria-pressed=true]").length===1,"Stuck button "+id);
};
async function ready(id,signature){
  const el=byId(id);
  for(let i=0;i<160;i++){
    if(el.dataset.ready==="yes" && (signature==null || el.dataset.signature===signature))return el;
    await pause(20);
  }
  throw Error("Plot not ready "+id+" want "+signature+" observed "+el.dataset.signature);
}
function compare(observed,expected,why) {
  ok(observed.length===expected.length && expected.length>0 &&
    expected.every((v,i)=>v==null?observed[i]==null:Math.abs(v-observed[i])<1e-9),
    "Numerical mismatch "+why+" "+observed.length+" / "+expected.length);
}
async function main() {
  out.viewport=[innerWidth,innerHeight];
  const D=JSON.parse(byId("st-data").textContent);
  const geneNames=["Rhoj","Cdc42"];
  const ranks=r=>D.sections.findIndex(s=>s.region===r.region);
  const bySection=(a,b)=>ranks(a)-ranks(b);
  const ids=all("[id]").map(e=>e.id);
  ok(new Set(ids).size===ids.length,"Repeated identifier");
  ok(!all("script[src],img[src],iframe,object,embed,link[rel=stylesheet]").length,"Network dependency");
  ok(!document.body.innerText.match(/@@[A-Z_0-9]+@@|\bNaN\b|undefined|\binfinity\b/i),"Unresolved text");
  ok(!all("a[href^='#']").some(a=>!byId(a.hash.slice(1))),"Broken anchor");
  for(const link of all(".s-mast nav a")){
    if(innerWidth<1160)choose("st-jump",link.hash);else link.click();
    await pause(25);
    ok(location.hash===link.hash,"Navigation "+link.hash);
  }
  out.nav=all(".s-mast nav a").length;
  ok(choices("st-jump").length===out.nav+1 && (byId("st-jump").offsetWidth>0)===(innerWidth<1160),"Navigation mode");
  for(const d of all("details")){
    const old=d.open;
    d.querySelector("summary").click();
    ok(d.open!==old,"Disclosure stuck");
    d.querySelector("summary").click();
    ok(d.open===old,"Disclosure did not close");
  }
  out.details=all("details").length;
  out.overflow=document.documentElement.scrollWidth-innerWidth;
  ok(out.overflow<=1,"Width "+out.overflow);
  out.comparison=await auditReconciliation();
  out.hovers=out.comparison.hovers;
  out.toggles=all(".s-toggle").length;
  out.plots=all(".js-plotly-plot").length;
  for(let i=1;i<=10;i++){
    const g=await ready("c"+i);
    ok(g._fullLayout._size.w>104 && g.clientWidth<=g.parentElement.clientWidth+2,"Clipped plot c"+i);
    g.scrollIntoView({block:"center",behavior:"instant"});
    await pause(80);
    const j=g.data[0].y.findIndex(v=>Number.isFinite(v));
    Plotly.Fx.hover(g,[{curveNumber:0,pointNumber:j}]);await pause(120);
    ok(g.querySelector(".hoverlayer .hovertext,.hoverlayer .legend"),"Hover c"+i);
    Plotly.Fx.unhover(g);out.hovers++;
  }
  const before=byId("heat").innerHTML;
  press("hg","Cdc42");
  ok(before!==byId("heat").innerHTML && all("#heat td[title]").every(t=>t.title.includes("Cdc42")),"Heat change");
  ok(all("#heat tbody tr").length===11 && all("#qt tbody tr").length===15 &&
    all("#heat td[title]").length===D.lineages.filter(r=>r.gene==="Cdc42" && r.exposure>=5000).length,"Heat support");
  press("hg","Rhoj");ok(before===byId("heat").innerHTML,"Heat reset");
  for(const type of choices("ct")){
    choose("ct",type);const c=await ready("c1",type);
    for(const [i,name] of geneNames.entries()){
      const a=D.lineages.filter(r=>r.type===type && r.gene===name && r.exposure>=5000).sort(bySection);
      compare(c.data[i].x,a.map(r=>r.cpm),type+" "+name);
    }
    out.lineages++;
  }
  for(const key of choices("rt")){
    choose("rt",key);const c=await ready("c2",key);
    const rows=D.within.filter(r=>r.gene+" · "+r.num+" / "+r.den===key).sort(bySection);
    compare(c.data[0].x,rows.map(r=>r.ratio),key);out.ratios++;
  }
  for(const name of geneNames){
    press("sg",name);
    for(const type of choices("sct")){
      choose("sct",type);
      for(const view of choices("sview")){
        choose("sview",view);
        const c=await ready("c8",[name,type,view].join("|"));
        const rows=D.states.filter(r=>r.type===type && r.gene===name &&
            (view==="All supported states" || r.state===view))
            .sort((a,b)=>a.state.localeCompare(b.state,"en")||bySection(a,b));
        compare(c.data[0].x,rows.map(r=>r.vs_type),"State "+name+" "+type);
        compare(c.data[1].x,rows.flatMap(r=>[r.vs_type_lo,r.vs_type_hi,null]),"Counting bounds");
        out.stateViews=(out.stateViews||0)+1;
      }
      out.states++;
    }
    press("fg",name);
    for(const type of choices("fct")){
      choose("fct",type);
      const c=await ready("c5",name+"|"+type);
      const rows=D.contrasts.filter(r=>r.type===type && r.gene===name);
      compare(c.data[0].x,rows.map(r=>r.log2fc),"Contrast "+name+" "+type);
      compare(c.data[1].x,rows.map(r=>r.log2fc_depth),"Depth "+name+" "+type);
      out.contrasts++;
    }
    press("dg",name);
    for(const [id,source,bin] of [["c6","depth","bin"],["c7","distance","band"]]){
      const c=await ready(id,name);
      for(const [i,s] of D.sections.filter(r=>r.tier==="A").entries()){
        const a=D[source].filter(r=>r.gene===name && r.region===s.region);
        compare(c.data[i].y,[0,1,2,3,4].map(b=>a.find(r=>r[bin]===b)?.cpm ?? null),source+" "+s.region);
      }
    }
  }
  for(const geneSet of choices("pm")){
    choose("pm",geneSet);const c=await ready("c9",geneSet);
    const rows=D.modcon.filter(r=>r.module===geneSet);
    compare(c.data[0].x,rows.map(r=>r.z),"Between-section "+geneSet);
    compare(c.data[1].x,rows.map(r=>r.z_depth),"Between-section depth");
    ok(all("#mtab tbody tr").length===rows.length,"Between-section table");
    out.modules++;
  }
  for(const name of geneNames){
    press("ag",name);
    for(const type of choices("act")){
      choose("act",type);
      for(const geneSet of choices("am")){
        choose("am",geneSet);const c=await ready("c10",[name,type,geneSet].join("|"));
        const rows=D.modass.filter(r=>r.module===geneSet && r.type===type && r.gene===name).sort(bySection);
        compare(c.data[0].x,rows.map(r=>r.log2fc),"Within-section "+geneSet);
        compare(c.data[1].x,rows.map(r=>r.log2fc_far),"Far from stroma");
        ok(all("#atab tbody tr").length===rows.length,"Within-section table");
        out.associations++;out.cells+=rows.length;
      }
    }
  }
  const last=new Map();
  for(const cohort of ["Tumors","Skin"]){
    press("mt",cohort);
    for(const name of geneNames){
      press("mg",name);
      const tiles=all("#mp canvas");
      ok(tiles.length===(cohort==="Tumors"?7:8),"Tile count");
      for(const el of tiles){
        const code=el.id.substring(4),s=D.sections.find(o=>o.region===code);
        ok(el.dataset.display===(s.qc_only?"QC":name) && Number(el.dataset.squares)>0,"Map "+code);
        const ctx=el.getContext("2d"),pixels=ctx.getImageData(0,0,el.width,el.height).data;
        let v=0;
        for(let i=0;i<pixels.length;i+=4)v+=pixels[i]+3*pixels[i+1]+7*pixels[i+2];
        if(last.has(code))ok((last.get(code)===v)===s.qc_only,"Unchanged map or QC colored "+code);
        last.set(code,v);
        el.focus();el.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowRight",bubbles:true}));
        ok(byId("read").textContent.includes(s.qc_only?"Quality control only":"CPM"),"Keyboard "+code);
        const r=el.getBoundingClientRect();
        el.dispatchEvent(new PointerEvent("pointermove",{clientX:r.left+2,clientY:r.top+2,bubbles:true}));
        ok(byId("read").textContent.startsWith(s.label),"Pointer "+code);
        out.tiles++;
      }
    }
  }
  ok(!document.body.innerText.match(/\bNaN\b|undefined|\binfinity\b/i),"Nonfinite visible values");
  ok(!performance.getEntriesByType("resource").some(r=>/^https?:/.test(r.name)),"Remote load");
  ok(document.documentElement.scrollWidth<=innerWidth+1,"Overflow after interaction");
}
addEventListener("load",async()=>{
  try{
    await pause(400);
    if(!out.errors.length)await main();
    await pause(100);
  }catch(e){out.errors.push(String(e)+" "+String(e.stack).slice(0,520))}
  finally{dump("\n__MARKER__"+JSON.stringify(out)+"\n")}
});
