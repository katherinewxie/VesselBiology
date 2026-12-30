// The offline page contains only group-level measurements. No runtime file requests.
(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const D = JSON.parse($("st-data").textContent);
  const genes = ["Rhoj", "Cdc42"], state = {};
  const sec = new Map(D.sections.map(s => [s.region, s]));
  const lab = r => sec.get(r).label;
  const rank = r => D.sections.findIndex(s => s.region === r);
  const bySection = (a,b) => rank(a.region) - rank(b.region);
  const first = a => [...new Set(a)];
  const num = (x,d=0) => Number.isFinite(x) ? x.toLocaleString("en-US",{
    minimumFractionDigits:d,maximumFractionDigits:d}).replace("-","−") : "—";
  const pct = x => Number.isFinite(x) ? num(100*x,1)+"%" : "—";
  const bound = (r,d=0) => num(r.lo,d)+" to "+num(r.hi,d);
  const color = name => getComputedStyle(document.documentElement).getPropertyValue("--"+name).trim();
  const pos = () => color("sea"), alt = () => color("fire");
  const chartConfig = {displayModeBar:false, displaylogo:false, scrollZoom:false,
    showAxisDragHandles:false, doubleClick:false, responsive:true};
  const compact = r => lab(r).replace("Yummer1.7","YUMMER").replace("Yumm1.7","YUMM")
    .replace(" + ARN22089"," ARN").replace(" control"," ctrl")
    .replace(" sensitive"," S").replace(" resistant"," R");
  const shortPair = name => name.replace("Yummer1.7 resistant / sensitive","YUMMER R / S")
    .replace("Yumm1.7","YUMM").replaceAll("control","ctrl").replaceAll("ARN22089","ARN")
    .replace("Rosacea ctrl / skin ctrl","Rosacea / skin");
  function select(id, choices, preferred) {
    const sel = $(id);
    const want = preferred || sel.value;
    sel.replaceChildren(...choices.map(v => new Option(v,v)));
    if(choices.includes(want))sel.value = want;
  }
  function toggle(id, choices, fn) {
    const target = $(id);
    state[id] = choices[0];
    choices.forEach((name,i) => {
      const b = document.createElement("button");
      b.type="button";b.id=id+"-"+name;b.textContent=name;
      b.setAttribute("aria-pressed",String(i===0));
      b.onclick = () => {
        for(const t of target.children)t.setAttribute("aria-pressed",String(t===b));
        state[id]=name; fn();
      };
      target.appendChild(b);
    });
  }
  function table(id, caption, labels, rows) {
    const wrap=document.createElement("div"), t=document.createElement("table");
    wrap.className="xr-scroll";wrap.tabIndex=0;wrap.setAttribute("role","region");
    wrap.setAttribute("aria-label",caption);t.createCaption().textContent=caption;
    const add = (part, row, head=false) => {
      const tr=part.insertRow();
      row.forEach((v,i) => {
        const cell=document.createElement(head || !i ? "th":"td");
        if(head || !i)cell.scope=head?"col":"row";
        if(v!==null && typeof v==="object"){
          cell.textContent=v.text;cell.title=v.title;cell.tabIndex=0;
          cell.setAttribute("aria-label",v.title);
          cell.style.background=v.bg;cell.style.color=v.fg;
        } else cell.textContent=v;
        tr.appendChild(cell);
      });
    };
    add(t.createTHead(),labels,true);
    const body=t.createTBody();rows.forEach(row=>add(body,row));
    wrap.appendChild(t);$(id).replaceChildren(wrap);
  }
  function palette(gene, value) {
    const stop = gene==="Rhoj" ? [0,90,82] : [144,51,25];
    const start = gene==="Rhoj" ? [241,249,245] : [255,245,232];
    const weight = Math.sqrt(Math.min(1,value/(gene==="Rhoj"?1100:350)));
    const rgb=stop.map((v,i)=>Math.round(weight*v+(1-weight)*start[i]));
    const light=0.2126*rgb[0]+0.7152*rgb[1]+0.0722*rgb[2];
    return {bg:"rgb("+rgb.join(",")+")",fg:light>137?"#05191f":"white"};
  }
  function key(id,gene) {
    const bar=document.createElement("span"),max=gene==="Rhoj"?1100:350;
    bar.className="s-line";
    bar.style.background="linear-gradient(90deg,"+
      Array.from({length:11},(_,i)=>palette(gene,max*i/10).bg).join(",")+")";
    $(id).replaceChildren("0",bar,"≥ "+num(max)+" CPM · square-root scale");
  }
  const adequate = D.lineages.filter(t=>t.exposure>=5000);
  function heat() {
    const g=state.hg;key("hkey",g);
    const rows=D.sections.filter(s=>!s.qc_only).map(s=>[s.label,...D.types.map(k=>{
      const r=adequate.find(t=>t.region===s.region && t.gene===g && t.type===k);
      if(!r)return "—";
      const title=s.label+" · "+k+" · "+num(r.n)+" "+g+" / "+num(r.exposure)+
        " transcripts · "+num(r.cpm,1)+" CPM · "+num(r.cells)+" cells";
      return {text:num(r.cpm),title,...palette(g,r.cpm)};
    })]);
    table("heat",g+" · assigned RNA per million panel gene transcripts",["Section",...D.types],rows);
    $("heat").dataset.gene=g;
  }
  const chart = async (id, signature, traces, layout) => {
    const el=$(id);
    el.dataset.ready="no";el.dataset.request=signature;
    el.style.height=layout.height+"px";
    const axis = {showline:false,zeroline:false,fixedrange:true,gridcolor:color("grid"),
      tickfont:{size:12},automargin:true};
    await Plotly.react(el,traces,{
      font:{family:"system-ui, sans-serif",size:12,color:color("ink")},
      paper_bgcolor:color("paper"),plot_bgcolor:color("paper"),
      autosize:true,dragmode:false,showlegend:false,hovermode:"closest",
      hoverlabel:{namelength:0,align:"left",font:{size:12,color:"#fff"},bgcolor:color("deep")},
      ...layout, xaxis:{...axis,...layout.xaxis}, yaxis:{...axis,...layout.yaxis}
    },chartConfig);
    if(el.dataset.request===signature){
      el.dataset.ready="yes";el.dataset.signature=signature;
    }
  };
  function points(rows, x, tip, secondary=false, offset=0) {
    return {type:"scatter",mode:"markers",x:rows.map(x), y:rows.map((_,i)=>i+offset),
      marker:{symbol:secondary?"diamond-open":"circle",size:secondary?9:9,
        color:secondary?alt():pos(),line:{width:secondary?2:1,color:secondary?alt():pos()}},
      text:rows.map(tip),hovertemplate:"%{text}<extra></extra>",cliponaxis:false};
  }
  function bars(rows, lo, hi, offset=0, wide=false, secondary=false) {
    const x=[],y=[];
    rows.forEach((r,i)=>{
      if(!Number.isFinite(lo(r))||!Number.isFinite(hi(r)))return;
      x.push(lo(r),hi(r),null);y.push(i+offset,i+offset,null);
    });
    return {x,y,type:"scatter",mode:"lines",hoverinfo:"skip",opacity:wide?.62:.83,
      line:{width:wide?9:1.8,color:wide?color("bar"):secondary?alt():pos()}};
  }
  function horizontal(id,signature,labels,traces,title,{ratio=false,zero=true,stripe=false,step=34}={}) {
    const small=$(id).clientWidth<505;
    const two=labels.some(l=>l.includes("<br>"));
    const height=Math.max(210,labels.length*Math.max(step,two?43:31)+75);
    const shapes=[];
    if(stripe)shapes.push({type:"rect",x0:-D.zc,x1:D.zc,y0:0,y1:1,yref:"paper",
      fillcolor:color("band"),layer:"below",line:{width:0}});
    if(zero)shapes.push({type:"line",x0:ratio?1:0,x1:ratio?1:0,y0:0,y1:1,yref:"paper",
      line:{width:1.2,color:color("bar"),dash:"dot"},layer:"below"});
    const values=traces.flatMap(t=>t.x).filter(Number.isFinite);
    const axis={nticks:small?4:7,title:{text:title,font:{size:12},standoff:10}};
    if(ratio){
      const lo=Math.log10(Math.min(1,...values)),hi=Math.log10(Math.max(1,...values));
      const valuesLog=[.001,.01,.1,.25,.5,1,2,4,10,30,100,300,1000,10000];
      const ticks=valuesLog.filter(v=>Math.log10(v)>=lo-.05 && Math.log10(v)<=hi+.05)
        .filter(v=>Math.abs(Math.log10(v)%1)<.01 || hi-lo<2);
      Object.assign(axis,{type:"log",range:[lo-.09*(hi-lo),hi+.09*(hi-lo)],tickvals:ticks,ticktext:ticks.map(String)});
    } else if(zero){
      const limit=Math.max(.03,...values.map(Math.abs),stripe?D.zc:0)*1.09;
      axis.range=[-limit,limit];
    } else axis.rangemode="tozero";
    return chart(id,signature,traces,{height,shapes,margin:{l:8,r:18,t:10,b:46},xaxis:axis,
      yaxis:{range:[labels.length-.4,-.6],tickmode:"array",tickvals:labels.map((_,i)=>i),
        ticktext:labels.map(t=>t+"  "),tickfont:{size:small?10.5:12},showgrid:true}});
  }
  const rnaTip=r=>lab(r.region)+"<br>"+r.gene+" · "+num(r.cpm,1)+" CPM"+
    "<br>95% "+bound(r,1)+"<br>"+num(r.n)+" / "+num(r.exposure)+" RNA<br>"+num(r.cells)+" cells";
  function concentrations() {
    const type=$("ct").value;
    const rows=adequate.filter(t=>t.type===type);
    const a=rows.filter(r=>r.gene===genes[0]).sort(bySection);
    const b=rows.filter(r=>r.gene===genes[1]).sort(bySection);
    const traces=[points(a,r=>r.cpm,rnaTip,false,-.145),points(b,r=>r.cpm,rnaTip,true,.145),
      bars(a,r=>r.lo,r=>r.hi,-.145),bars(b,r=>r.lo,r=>r.hi,.145,false,true)];
    $("c1info").textContent=a.length+" sections meet the threshold.";
    table("ltab",type+" · within-section concentration",["Section","Gene","Cells","Counts","Panel RNA","CPM","95% interval"],
      rows.map(r=>[lab(r.region),r.gene,num(r.cells),num(r.n),num(r.exposure),num(r.cpm,1),bound(r,1)]));
    return horizontal("c1",type,a.map(t=>compact(t.region)),traces,"CPM",{zero:false,step:41});
  }
  const pair = r=>r.gene+" · "+r.num+" / "+r.den;
  function ratios() {
    const name=$("rt").value;
    const rows=D.within.filter(r=>pair(r)===name).sort(bySection);
    const tip=r=>lab(r.region)+"<br>"+num(r.ratio,2)+"× ("+bound(r,2)+")"+
      "<br>"+num(r.n_num)+" / "+num(r.n_den)+" counts<br>"+r.blocks+" occupied blocks";
    table("wtab",name,["Section","Counts","Panel RNA","Ratio","95% interval","Blocks","Usable draws"],
      rows.map(r=>[lab(r.region),num(r.n_num)+" / "+num(r.n_den),num(r.exposure_num)+" / "+num(r.exposure_den),
        num(r.ratio,2),bound(r,2),r.blocks,r.bootstrap_usable]));
    return horizontal("c2",name,rows.map(r=>compact(r.region)),
      [points(rows,r=>r.ratio,tip),bars(rows,r=>r.lo,r=>r.hi)],"Within-section ratio (×)",{ratio:true});
  }
  function quality() {
    const rows=D.sections.filter(s=>s.tier==="A");
    for(const [id,k,title,p] of [["c3","naive_mean","Mean counts per cell",4],["c4","cpm","Assigned CPM",1]]) {
      const traces=genes.map((g,i)=>({
        type:"scatter",mode:"markers",x:rows.map(r=>r.median_tx),y:rows.map(r=>r[g+"_"+k]),
        marker:{color:i?alt():pos(),size:11,symbol:i?"diamond":"circle",line:{width:1,color:color("paper")}},
        text:rows.map(r=>r.label+"<br>Median depth "+num(r.median_tx)+"<br>"+g+" · "+num(r[g+"_"+k],p)+
          "<br>"+num(r[g+"_n"])+" counts"),hovertemplate:"%{text}<extra></extra>"
      }));
      chart(id,k,traces,{height:317,margin:{l:48,r:14,t:8,b:51},
        xaxis:{type:"log",tickvals:[25,50,100,200,400,800],ticktext:["25","50","100","200","400","800"],
          title:{text:"Median RNA depth (log scale)",font:{size:12}}},
        yaxis:{rangemode:"tozero",title:{text:title,font:{size:12}}}});
    }
    table("qt","Section quality · cell and molecule counts before cell-type selection",
      ["Section","Tier","Cells","Median depth","Cells ≥50","Assigned","Cdc42","Rhoj","Artifact share","Genomic / million"],
      D.sections.map(r=>[r.label,r.tier==="C"?"C · QC only":r.tier,num(r.cells),num(r.median_tx),num(r.cells50),
        pct(r.assigned),num(r.Cdc42_n),num(r.Rhoj_n),pct(r.artifact_frac),num(r.genomic_ppm,1)]));
  }
  function contrasts(){
    const g=state.fg, type=$("fct").value;
    const rows=D.contrasts.filter(r=>r.gene===g && r.type===type);
    const tip=r=>shortPair(r.contrast)+"<br>"+g+" · "+type+"<br>"+num(r.n_ref)+" → "+num(r.n_test)+
      " counts<br>Log₂ "+num(r.log2fc,2)+" ("+bound(r,2)+")<br>After depth match "+num(r.log2fc_depth,2)+
      "<br>Matched genes "+num(r.null_lo,2)+" to "+num(r.null_hi,2)+"<br>As extreme "+pct(r.more_extreme);
    return horizontal("c5",g+"|"+type,rows.map(r=>shortPair(r.contrast)),
      [points(rows,r=>r.log2fc,tip,false,-.12),points(rows,r=>r.log2fc_depth,tip,true,.15),
        bars(rows,r=>r.null_lo,r=>r.null_hi,0,true),bars(rows,r=>r.lo,r=>r.hi,-.12)],
      "Log₂ change",{step:48});
  }
  const depthNames=["50–99","100–199","200–399","400–799","≥800"];
  const distanceNames=["0–19","20–49","50–99","100–199","≥200"];
  const symbols=["triangle-up","square","cross","x","triangle-down","circle","diamond"];
  function bands() {
    const g = state.dg, secA=D.sections.filter(r=>r.tier==="A");
    const colors=[color("blue"),color("blue"),color("blue"),color("bar"),color("bar"),pos(),alt()];
    const marks=["▲","■","✚","✕","▼","●","◆"];
    $("series-key").replaceChildren(...secA.map((s,i)=>{
      const k=document.createElement("span");k.style.color=colors[i];k.textContent=marks[i]+" "+compact(s.region);return k;
    }));
    const summary=[];
    for(const [id,rows,k,ticks,xlabel] of [
      ["c6",D.depth,"bin",depthNames,"Transcripts per cell"],
      ["c7",D.distance,"band",distanceNames,"Distance (µm)"]]){
      const traces=secA.map((s,i)=>{
        const take=rows.filter(r=>r.region===s.region && r.gene===g);
        const a=ticks.map((_,j)=>take.find(r=>r[k]===j));
        for(const r of take)summary.push([s.label,id==="c6"?"Depth":"Distance",ticks[r[k]],num(r.cells),num(r.n),
          num(r.exposure),num(r.cpm,1),bound(r,1)]);
        return {type:"scatter",mode:"lines+markers",name:s.label,x:[0,1,2,3,4],y:a.map(r=>r?.cpm ?? null),
          line:{color:colors[i],width:i>4?2.5:1.2,dash:["dot","dash","solid","dash","solid","solid","solid"][i]},
          marker:{size:i>4?9:7,color:colors[i],symbol:symbols[i]},
          text:a.map((r,i)=>r?rnaTip(r)+"<br>"+ticks[i]:""),hovertemplate:"%{text}<extra></extra>"};
      });
      chart(id,g,traces,{height:338,margin:{l:43,r:9,t:8,b:62},
        xaxis:{tickvals:[0,1,2,3,4],ticktext:ticks,tickfont:{size:11},tickangle:$(id).clientWidth<400?-27:0,
               title:{text:xlabel,font:{size:12}}},
        yaxis:{rangemode:"tozero",title:{text:g+" CPM",font:{size:12}}}});
    }
    table("btab",g+" · tumor-like cells",["Section","Measure","Band","Cells","Count","Panel RNA","CPM","95% interval"],summary);
  }
  const shorten=s=>s.replace("Inflammatory / lipid macrophage","Inflammatory macrophage")
      .replace("Resident / C1q-like macrophage","C1q-like macrophage");
  function states(){
    const g=state.sg,type=$("sct").value;
    const group=D.states.filter(r=>r.gene===g && r.type===type)
        .sort((a,b)=>a.state.localeCompare(b.state,"en")||bySection(a,b));
    const allStates="All supported states";
    select("sview",[allStates,...first(group.map(r=>r.state))],$("sview").value||"Neural crest-like");
    const view=$("sview").value;
    const rows=group.filter(r=>view===allStates || r.state===view);
    $("st-support").textContent=view+" · "+g+" in "+first(rows.map(r=>r.region)).length+" of 7 sections";
    const tip=r=>r.state+"<br>"+lab(r.region)+"<br>"+num(r.cells)+" cells · "+pct(r.share)+
      "<br>"+num(r.n)+" / "+num(r.parent_n)+" "+g+" counts<br>"+num(r.cpm,1)+" CPM"+
      "<br>Log₂ "+num(r.vs_type,2)+" ("+num(r.vs_type_lo,2)+" to "+num(r.vs_type_hi,2)+")";
    const labels=rows.map(r=>(view===allStates?shorten(r.state)+"<br>":"")+compact(r.region));
    return horizontal("c8",g+"|"+type+"|"+view,labels,
      [points(rows,r=>r.vs_type,tip),bars(rows,r=>r.vs_type_lo,r=>r.vs_type_hi)],"Log₂ vs parent");
  }
  const zTip=(r,base)=>base+"<br>Log₂ "+num(r.log2fc,3)+" · z "+num(r.z,2)+
    "<br>Adjusted empirical "+num(r.padj_empirical,6);
  function modules(){
    const name=$("pm").value;
    const rows=D.modcon.filter(r=>r.module===name);
    $("ptitle").textContent=name+" · "+rows[0].genes+" panel genes · "+rows.length+" comparisons";
    const tip=r=>zTip(r,shortPair(r.contrast)+"<br>"+r.type)+"<br>Depth-matched z "+num(r.z_depth,2);
    table("mtab",name+" · between sections",["Contrast","Type","Genes","Counts","Log₂","z","Depth log₂","Depth z","Adjusted empirical"],
      rows.map(r=>[r.contrast,r.type,r.genes,num(r.n_ref)+" → "+num(r.n_test),num(r.log2fc,3),num(r.z,2),
        num(r.log2fc_depth,3),num(r.z_depth,2),num(r.padj_empirical,6)]));
    return horizontal("c9",name,rows.map(r=>shortPair(r.contrast)+"<br>"+r.type),
      [points(rows,r=>r.z,tip,false,-.12),points(rows,r=>r.z_depth,tip,true,.12)],"Reference z",{stripe:true});
  }
  function associations() {
    const g=state.ag;
    const all=D.modass.filter(r=>r.gene===g);
    select("act",D.types.filter(t=>all.some(r=>r.type===t)));
    const type=$("act").value, options=all.filter(r=>r.type===type);
    select("am",D.modules.filter(m=>options.some(r=>r.module===m)),$("am").value||"Hallmark: Hypoxia");
    const name=$("am").value;
    const rows=options.filter(r=>r.module===name).sort(bySection);
    const tip=r=>zTip(r,lab(r.region)+"<br>"+g+"+ "+num(r.cells_pos)+" · "+g+"− "+num(r.cells_neg))+
      "<br>Away log₂ "+num(r.log2fc_far,3);
    const away=rows.some(r=>Number.isFinite(r.log2fc_far));
    $("atitle").textContent=name+" · "+rows.length+(rows.length===1?" section":" sections")+
      (away?"":" · No supported distance restriction");
    table("atab",name+" · "+g+" in "+type,["Section","Positive","Negative","Log₂","z","Adjusted empirical","Away log₂","Away z"],
      rows.map(r=>[lab(r.region),num(r.cells_pos),num(r.cells_neg),num(r.log2fc,3),num(r.z,2),
        num(r.padj_empirical,6),num(r.log2fc_far,3),num(r.z_far,2)]));
    return horizontal("c10",g+"|"+type+"|"+name,rows.map(r=>compact(r.region)),
      [points(rows,r=>r.log2fc,tip,false,away?-.12:0),points(rows,r=>r.log2fc_far,tip,true,.12)],
      "Log₂ positive / negative",{step:43});
  }
  function pool(data) {
    const index=new Map(data.x.map((x,i)=>[x+","+data.y[i],i]));
    const pixels=data.x.map((x,i)=>{
      let Rhoj=0,Cdc42=0,total=0;
      for(let u=-1;u<=1;u++)for(let v=-1;v<=1;v++){
        const j=index.get((x+u)+","+(data.y[i]+v));
        if(j!==undefined){Rhoj+=data.r[j];Cdc42+=data.c[j];total+=data.t[j];}
      }
      return {x,y:data.y[i],raw:data.t[i],total,Rhoj,Cdc42};
    });
    return {pixels,w:Math.max(...data.x)+1,h:Math.max(...data.y)+1};
  }
  const maps=new Map(D.sections.map(s=>[s.region,pool(D.maps[s.region])]));
  function tile(s,g) {
    const container=document.createElement("div"),el=document.createElement("canvas");
    const map=maps.get(s.region),qc=s.qc_only;
    const label=s.label+" · "+(qc?"QC only":s.tier);
    container.className="s-tile";container.textContent=label;
    if(qc)container.classList.add("s-qc");
    container.appendChild(el);el.id="map-"+s.region;el.width=560;el.height=500;
    const ctx=el.getContext("2d");
    const size=Math.floor(Math.min(550/map.w,445/map.h));
    const x0=Math.floor((560-size*map.w)/2), y0=Math.floor((451-size*map.h)/2);
    const visible=map.pixels.filter(p=>qc?p.raw>0:p.raw>=20 && p.total>=(s.tier==="A"?5000:1500));
    visible.forEach(p=>{
      ctx.fillStyle=qc?"#8a9ba2":palette(g,1e6*p[g]/p.total).bg;
      ctx.fillRect(x0+size*p.x,y0+size*p.y,size,size);
    });
    ctx.fillStyle="#effbff";ctx.fillRect(12,469,10*size,6);
    ctx.font=(innerWidth<700?"35px":"27px")+" system-ui";ctx.fillText("1 mm",26+10*size,483);
    el.setAttribute("role","img");
    el.setAttribute("aria-label",label+" · "+visible.length+" squares · "+(qc?"coverage":g+" CPM"));
    el.dataset.squares=String(visible.length);el.dataset.display=qc?"QC":g;
    el.tabIndex=0;
    const display = p => {
      const prefix=s.label+" · ";
      $("read").textContent=prefix+(!p?"Outside the displayed area":qc?
        "Quality control only · "+num(p.raw)+" gene transcripts in this square":
        g+" · "+num(p[g])+" / "+num(p.total)+" pooled transcripts · "+num(1e6*p[g]/p.total,1)+" CPM");
    };
    el.onpointermove = el.onpointerdown = e=>{
      const r=el.getBoundingClientRect();
      const a=Math.floor(((e.clientX-r.left)*el.width/r.width-x0)/size);
      const b=Math.floor(((e.clientY-r.top)*el.height/r.height-y0)/size);
      display(visible.find(p=>p.x===a && p.y===b));
    };
    let i=Math.floor(visible.length/2);
    el.onfocus=()=>display(visible[i]);
    el.onkeydown=e=>{
      if(visible.length && ["ArrowRight","ArrowLeft"].includes(e.key)){
        e.preventDefault();
        i=(i+(e.key==="ArrowRight"?1:-1)+visible.length)%visible.length;display(visible[i]);
      }
    };
    return container;
  }
  function mapView() {
    const g=state.mg;
    key("mkey",g);
    $("mp").replaceChildren(...D.sections.filter(s=>(s.group==="Skin")===(state.mt==="Skin")).map(s=>tile(s,g)));
    $("read").textContent="Point at a square, tap it or focus a map and use the left and right arrow keys.";
  }
  function auditTables() {
    table("rtab","YUMMER tumor profiles · CPM for whole cells or nuclei as indicated",
      ["Cell selection","Rhoj S","Rhoj R","Cdc42 S","Cdc42 R"],D.robust);
    table("ctab","Gene contrasts · counts and CPM read reference → test. The log₂ change uses test / reference.",
      ["Test / reference","Cell type","Gene","Target counts","CPM","Log₂","95% interval","Calibrated","Depth log₂","As extreme"],
      D.contrasts.map(r=>[r.contrast,r.type,r.gene,num(r.n_ref)+" → "+num(r.n_test),
        num(r.cpm_ref,1)+" → "+num(r.cpm_test,1),num(r.log2fc,2),bound(r,2),num(r.calibrated,2),
        num(r.log2fc_depth,2),pct(r.more_extreme)]));
    table("stab","Named state compared with all cells of its parent type · counting intervals only",
      ["Section","Cell type","State","Gene","Cells","Share","Target / parent","CPM","Log₂","95% interval"],
      D.states.map(r=>[lab(r.region),r.type,r.state,r.gene,num(r.cells),pct(r.share),num(r.n)+" / "+num(r.parent_n),
        num(r.cpm,1),num(r.vs_type,2),num(r.vs_type_lo,2)+" to "+num(r.vs_type_hi,2)]));
    table("vt","Held-out labels in each model · precision and recall use the top profile",
      ["Model","Reference","Cells","Recall","Recall if confident","Confident","Precision"],
      D.validation.map(r=>[r.group,r.ref,num(r.n),pct(r.recall),pct(r.recall_confident),pct(r.confident),pct(r.precision)]));
  }
  const jump=$("st-jump");
  for(const a of document.querySelectorAll(".s-mast nav a"))jump.add(new Option(a.textContent,a.hash));
  jump.onchange=()=>{if(jump.value)location.hash=jump.value;};
  function syncNav(){jump.value=Array.from(jump.options).some(opt=>opt.value===location.hash)?location.hash:"";}
  syncNav();window.addEventListener("hashchange",syncNav);
  toggle("hg",genes,heat);toggle("sg",genes,states);toggle("fg",genes,contrasts);toggle("dg",genes,bands);
  toggle("ag",genes,associations);toggle("mt",["Tumors","Skin"],mapView);toggle("mg",genes,mapView);
  select("ct",D.types);
  select("rt",first(D.within.map(pair)),"Rhoj · Endothelial / Tumor");
  select("sct",D.stypes);select("fct",D.ctypes);
  select("pm",D.modules,"Hallmark: Interferon gamma response");
  for(const [id,fn] of Object.entries({ct:concentrations,rt:ratios,sct:states,sview:states,fct:contrasts,
    pm:modules,act:associations,am:associations}))$(id).onchange=fn;
  function paint() {
    heat();concentrations();ratios();states();quality();mapView();contrasts();modules();associations();bands();
  }
  auditTables();paint();
  matchMedia("(prefers-color-scheme:dark)").addEventListener("change",paint);
  let width=innerWidth,timer;
  addEventListener("resize",()=>{
    if(innerWidth===width)return;
    width=innerWidth;clearTimeout(timer);timer=setTimeout(paint,200);
  });
})();
