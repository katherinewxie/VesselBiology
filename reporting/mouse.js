// All fields come from the archived 1 µm labels, including abstentions and added links.
(() => {
  "use strict";
  const el = id => document.getElementById("mu-" + id);
  const root = document.getElementById("mouse-study");
  const data = JSON.parse(el("data").textContent);
  const names = ["Sensitive", "Resistant"];
  const integer = n => n.toLocaleString("en-US", {maximumFractionDigits: 0});
  const check = (ok, msg) => { if (!ok) throw Error("Mouse · " + msg) };
  const colors = [null, null, [189,152,255], [255,199,84], [76,246,205], [255,103,139], [255,103,139]];
  const dark = [9,23,36];
  const tones = Array.from({length:16}, (_,i) => [13+8*i,26+11*i,48+13*i]);
  const geo = data.geometry;
  const subsets = ["All profiles","≥2 cells","≥4 cells","1–3 cells"];
  const layers = ["all","multi","four","small"];
  const pairName = n => "Pair " + String(n+1).padStart(2,"0");
  let pair = geo.start;

  function describePair() {
    el("balance").hidden = pair === null;
    if (pair === null) {
      el("selection").textContent = "Independent fields · These whole-field views are outside the paired comparison.";
      el("features").replaceChildren();
      return;
    }
    const [s,r] = geo.features[pair];
    const columns = ["Feature","Sensitive","Resistant","Gap","Limit","Share of limit"];
    let cost = 0;
    const rows = geo.labels.map((label,j) => {
      const percent = j===3 || j===4, gap = Math.abs(r[j]-s[j]);
      const fmt = (v,delta) => percent ? (v*100).toFixed(2)+(delta?" pp":"%") :
        v.toLocaleString("en-US",{maximumFractionDigits:2});
      const width = (100*gap/geo.limits[j]).toFixed(1)+"%";
      cost += (gap/geo.limits[j])**2;
      return "<tr><th scope='row'>"+label+"</th>"+
        [s[j],r[j],gap,geo.limits[j]].map((v,k)=>"<td data-label='"+columns[k+1]+"'>"+
          fmt(v,k>1)+"</td>").join("")+"<td data-label='Share of limit'><div class='mu-gap'>"+
        "<span aria-hidden='true'><i style='width:"+width+"'></i></span>"+width+"</div></td></tr>";
    });
    el("features").innerHTML = "<table class='stack'><caption>"+pairName(pair)+
      " · Matching cost "+cost.toFixed(3)+" · pp = percentage points</caption><thead><tr>"+
      columns.map(x=>"<th scope='col'>"+x+"</th>").join("")+"</tr></thead><tbody>"+rows.join("")+"</tbody></table>";
    el("selection").textContent = pairName(pair)+" · All six matching limits met. "+
      "Only tumor-rich tissue contributes to the measurements.";
  }

  function paint(s, preview=null) {
    const t = s.fields[s.current], i = s.index;
    const matched = pair !== null;
    if (matched) check(geo.pairs[pair][i]===s.current && t.mask, "matched field");
    el("number"+i).value = s.current + 1;
    el("prev"+i).disabled = !s.current;
    el("next"+i).disabled = s.current === s.fields.length - 1;
    const guide = el("map"+i).querySelector("span");
    guide.style.left = t.col * 100 / 43 + "%";
    guide.style.top = t.row * 100 / 16 + "%";
    const layer = el("layer").value, show = el("unknown").checked;
    const raw = el("raw"+i).getContext("2d"), view = el("view"+i).getContext("2d");
    const base = raw.createImageData(200,200), image = view.createImageData(200,200);
    let visible = 0, uncertain = 0, area = 0;
    for (let p=0, offset=s.current*40000; p<40000; p++) {
      const word = preview ? preview[p] : s.pixels[offset+p], kind = (word >> 4) & 7;
      const color = kind ? tones[word & 15] : dark;
      // The archived 8 × 8 mask is already in display orientation, like the 1 µm pixels.
      const inside = !matched || (t.mask[Math.floor(p/5000)] & (1 << Math.floor(p%200/25)));
      const active = inside && kind > 2 && (layer === "direct" ? kind < 5 :
        layer === "multi" ? (kind === 4 || kind === 6) : layer === "four" ? (word & 128) :
        layer === "small" ? !(word & 128) : true);
      const unknown = inside && kind === 2 && show;
      const fill = (active || unknown) ? colors[kind] : layer === "mask" || !inside ? dark : color;
      if (inside && kind) area++;
      if (active) visible++;
      if (unknown) uncertain++;
      base.data.set(color,p*4); image.data.set(fill,p*4);
      base.data[p*4+3] = image.data[p*4+3] = 255;
    }
    const threshold = Math.max(0,layers.indexOf(layer));
    const count = offset => layer==="small" ? t.counts[offset]-t.counts[offset+2] : t.counts[offset+threshold];
    check(area===(matched?t.inside:t.area),"display area");
    if (matched) {
      check(layer==="direct" ? visible<=t.counts[4] : visible===count(4),"paired wall area");
    } else {
      const expected = layer === "direct" ? t.direct : [t.wall,t.multi,t.four,t.wall-t.four][threshold];
      check(visible===expected && uncertain===(show?t.unknown:0), "field rendering");
    }
    raw.putImageData(base,0,0); view.putImageData(image,0,0);
    Object.assign(view.canvas.dataset, {index:s.current, visible, uncertain, layer, area, matched});
    const read = el("read"+i), line = document.createElement("b");
    const title = el("patch"+i);
    title.textContent = matched ? pairName(pair)+" · "+integer(area)+" µm² in region" : "Independent field";
    if (matched) {
      const n = count(1);
      const subset = subsets[threshold];
      line.textContent = subset+" · "+(1e6*n/area).toFixed(2)+" profiles/mm²";
      read.replaceChildren(line,document.createElement("br"),
        n+" anchor"+(n===1?"":"s")+" in "+integer(area)+" µm² of tumor-rich tissue",document.createElement("br"),
        (layer==="direct"?"Direct wall":"Wall coverage")+" · "+(100*visible/area).toFixed(3)+"% · "+
        integer(visible)+" µm²");
      return;
    }
    line.textContent = (100*visible/t.area).toFixed(2)+"% shown · "+integer(visible)+" µm² · "+t.profiles+" anchor"+(t.profiles===1?"":"s");
    read.replaceChildren(line, document.createElement("br"),
      "DAPI at 1 µm · "+
      (100*t.inside/t.area).toFixed(0)+"% in region", document.createElement("br"),
      integer(t.direct)+" µm² direct + "+integer(t.wall-t.direct)+" µm² linked · "+
      integer(t.unknown)+" µm² uncertain");
  }

  function select(s,j) {
    if (!Number.isInteger(j) || j < 0 || j >= s.fields.length) return;
    const wasMatched = pair !== null;
    pair = null;
    s.current = j;
    el("guide").value = "-1";
    if (wasMatched) {
      describePair();
      data.samples.forEach(side => paint(side));
    } else paint(s);
  }

  function chooseFields() {
    const choice = el("guide").value;
    pair = choice.startsWith("pair-") ? Number(choice.slice(5)) : null;
    for (const s of data.samples) {
      if (choice!=="-1") s.current = pair===null ? s.presets[+choice] : geo.pairs[pair][s.index];
      paint(s);
    }
    describePair();
  }

  function openPair(index) {
    el("guide").value="pair-"+index;
    chooseFields();
  }

  async function load(s,i) {
    s.index = i; s.current = geo.pairs[geo.start][i];
    const first = Uint8Array.from(atob(s.preview), x => x.charCodeAt(0));
    paint(s, first);
    const input = Uint8Array.from(atob(s.packed), x => x.charCodeAt(0));
    const stream = new Blob([input]).stream().pipeThrough(new DecompressionStream("deflate"));
    s.pixels = new Uint8Array(await new Response(stream).arrayBuffer());
    check(s.pixels.length === s.fields.length*40000, "field bytes");
    check(first.every((v,k) => v === s.pixels[40000*s.current+k]), "first field");
  }

  function mapControls(s,i) {
    const map = el("map"+i);
    geo.pairs.forEach((link,k) => {
      const t=s.fields[link[i]], mark=document.createElement("i");
      mark.style.left=t.col*100/43+"%";
      mark.style.top=t.row*100/16+"%";
      mark.title="Open "+pairName(k);
      mark.setAttribute("aria-hidden","true");
      map.append(mark);
    });
    el("prev"+i).addEventListener("click", () => select(s, s.current-1));
    el("next"+i).addEventListener("click", () => select(s, s.current+1));
    const field = el("number"+i);
    function jump() {
      select(s, field.valueAsNumber - 1);
      field.value = s.current + 1;
    }
    field.addEventListener("change", jump);
    field.addEventListener("keydown", e => {
      if (e.key === "Enter") {e.preventDefault(); jump()}
    });
    map.addEventListener("click", e => {
      const b = map.getBoundingClientRect();
      const x = (e.clientX-b.left)*43/b.width-.5, y = (e.clientY-b.top)*16/b.height-.5;
      let best = Infinity, found = -1;
      s.fields.forEach((t,j) => {
        const d = (t.col-x)**2 + (t.row-y)**2;
        if (d < best) {best=d; found=j}
      });
      if (el("mark").checked) {
        const k = geo.pairs.findIndex(link=>link[i]===found);
        const t = s.fields[found];
        if (k>=0 && Math.abs(t.col-x)<=.5 && Math.abs(t.row-y)<=.5) return openPair(k);
      }
      select(s,found);
    });
    map.addEventListener("keydown", e => {
      const direction = {ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
      if (!direction) return;
      e.preventDefault();
      const old = s.fields[s.current];
      let best = Infinity, found = -1;
      s.fields.forEach((t,j) => {
        const x = t.col-old.col, y = t.row-old.row;
        const along = x*direction[0]+y*direction[1], across = x*direction[1]-y*direction[0];
        const d = along**2 + 4*across**2;
        if (along>0 && d<best) {best=d; found=j}
      });
      select(s,found);
    });
    paint(s);
  }

  const decoded = new Map();
  function pixels(src) {
    if (!decoded.has(src)) {
      const img = new Image();
      img.src = "data:image/png;base64,"+src;
      decoded.set(src, img.decode().then(() => {
        check(img.naturalWidth===144 && img.naturalHeight===144, "focus dimensions");
        const c = document.createElement("canvas"); c.width = c.height = 144;
        const ctx = c.getContext("2d");
        ctx.drawImage(img,0,0);
        return ctx.getImageData(0,0,144,144).data;
      }));
    }
    return decoded.get(src);
  }

  let generation = 0;
  async function stains() {
    const turn = ++generation, ch = el("channel").value, n = Number(el("case").value);
    const show = el("outline").checked;
    const pictures = await Promise.all([0,1,2,3].map(async j => {
      const item = data.stains[j%2][2*n+Math.floor(j/2)];
      const [raw,mask] = await Promise.all([pixels(item.channels[ch]),pixels(item.layer)]);
      return {item,raw,mask};
    }));
    if (turn!==generation) return;
    pictures.forEach(({item,raw,mask},j) => {
      const ctx = el("stain"+j).getContext("2d"), image = ctx.createImageData(144,144);
      image.data.set(raw);
      let area = 0, outline = 0;
      for (let p=0; p<144*144; p++) {
        if (mask[4*p]!==3) continue;
        area++;
        if (show && (p%144===0 || p%144===143 ||
           [p-1,p+1,p-144,p+144].some(k => mask[4*k]!==3))) {
          image.data.set(colors[4],4*p); outline++;
        }
      }
      check(area===item.area && Boolean(outline)===show, "focus outline");
      ctx.putImageData(image,0,0);
      el("area"+j).textContent = item.sources+" cells · "+area+" µm²";
      Object.assign(ctx.canvas.dataset, {area,outline,ch,n});
    });
  }

  const descriptions = ["All bands","0–25",">25–50",">50–100",">100"];
  function chart() {
    const k = el("metric").value, m = data.chart[k];
    el("measure").textContent = m.label;
    const fmt = v => k==="fraction" ? v.toFixed(1)+"%" : integer(v);
    const support = r => integer(r[3])+" / "+(k==="fraction" ? integer(r[4])+" cells" :
      (r[4]/1e6).toFixed(3)+" mm²");
    const limits = r => fmt(r[1])+" – "+fmt(r[2]);
    const traces = m.values.map((v,j) => {
      const p = v.slice(1), color = Charts.colors[j];
      return {
        type:"scatter", mode:"lines+markers", name:names[j],
        x:p.map((r,i) => i + (j ? .055 : -.055)), y:p.map(r => r[0]),
        line:{color,width:2,dash:j?"solid":"dot"},
        marker:{color,size:10,symbol:j?"diamond":"circle"},
        error_y:{type:"data",symmetric:false,color,thickness:1.8,width:4,
          array:p.map(r => r[2]-r[0]),arrayminus:p.map(r => r[0]-r[1])},
        text:p.map((r,i) => names[j]+" · "+descriptions[i+1]+" µm<br>"+fmt(r[0])+
          " ("+limits(r)+")<br>"+support(r)),
        hovertemplate:"%{text}<extra></extra>"
      };
    });
    const columns = ["Band (µm)", "Estimate", "95% spatial range", "Support", "Valid draws"];
    const header = ["Section",...columns].map(label=>"<th scope='col'>"+label+"</th>").join("");
    const table = m.values.map((items,j) => items.map((r,i) => {
      const values = [descriptions[i],fmt(r[0]),limits(r),support(r),integer(r[5])];
      return "<tr><th scope='row'>"+names[j]+"</th>"+
        values.map((v,k)=>"<td data-label='"+columns[k]+"'>"+v+"</td>").join("")+"</tr>";
    }).join("")).join("");
    el("support").innerHTML = "<table class='stack'><caption>"+m.label+"</caption><thead><tr>"+
      header+"</tr></thead><tbody>"+table+"</tbody></table>";
    const box = el("plot"), narrow = box.clientWidth < 450;
    box.dataset.metric = k;
    return Plotly.react(box,traces,{
      ...Charts.common,
      font:{...Charts.common.font,size:narrow?11:13},
      margin:{l:narrow?43:66,r:narrow?9:20,b:60,t:42},height:322,
      xaxis:{tickvals:[0,1,2,3],ticktext:descriptions.slice(1),range:[-.42,3.42],
        fixedrange:true,zeroline:false,showgrid:false,
        title:{text:narrow?"Distance to wall (µm)":"Distance to nearest predicted wall (µm)",font:{size:12}}},
      yaxis:{rangemode:"tozero",ticksuffix:k==="fraction"?"%":"",nticks:6,gridcolor:"#d4dfe0",
        zerolinecolor:"#526677",fixedrange:true},
      hovermode:"closest",dragmode:false
    },Charts.config);
  }

  function profiles() {
    const category = el("geometry").value, level = +el("threshold").value;
    const key = geo[category][level], metric = geo.metrics[key];
    const area = category==="area", graph = el("thresholds");
    const units = area ? "Wall coverage (%)" : "Profiles per mm²";
    const fmt = (n,delta=false,hover=false) => {
      const sign = delta && n>0 ? "+" : "";
      const unit = area ? (delta?" pp":"%") : "";
      return sign+n.toFixed(area?3:hover?2:1).replace("-","−")+unit;
    };
    el("sensitive").textContent = fmt(metric.means[0]);
    el("resistant").textContent = fmt(metric.means[1]);
    el("change").textContent = fmt(metric.difference,true);
    el("directions").textContent = "Resistant higher in "+metric.higher+" pairs · Sensitive higher in "+
      metric.lower+" · "+metric.tied+" tied. Median Δ "+fmt(metric.median,true)+
      (area?" (percentage points).":" profiles/mm².");
    graph.dataset.measure = key;
    graph.setAttribute("aria-label", units+" · "+subsets[level]+
      ". "+el("directions").textContent);
    const order = metric.values.map(([s,r],id) => ({s,r,id,d:r-s})).sort((a,b)=>b.d-a.d || a.id-b.id);
    const ids = order.map(o=>o.id);
    const positions = order.map((_,i)=>i);
    const hover = order.map(({s,r,d,id}) => "<b>"+pairName(id)+"</b> · "+units+
      "<br>Sensitive  "+fmt(s,false,true)+"<br>Resistant  "+fmt(r,false,true)+
      "<br>Difference  "+fmt(d,true,true)+"<br>Click to inspect");
    const traces = [{
      x:positions.flatMap(i=>[i,i,null]), y:order.flatMap(o=>[o.s,o.r,null]),
      type:"scatter",mode:"lines",line:{color:"#90a6ac",width:2.3},hoverinfo:"skip"
    },...names.map((name,j)=>({
      x:positions, y:order.map(o=>j?o.r:o.s), name, type:"scatter",mode:"markers",
      customdata:ids, text:hover, hovertemplate:"%{text}<extra></extra>",
      marker:{color:Charts.colors[j],symbol:j?"diamond":"circle",size:j?8:11,
        line:{color:"white",width:1.1}}
    }))];
    // Distinguish exact ties from very small differences like pair 01.
    if (metric.tied) {
      const ties = positions.filter(i=>!order[i].d);
      traces.push({x:ties,y:ties.map(i=>order[i].s), name:"Tied",type:"scatter",mode:"markers",
        customdata:ties.map(i=>ids[i]), text:ties.map(i=>hover[i]), hovertemplate:"%{text}<extra></extra>",
        marker:{symbol:"square",color:"#486071",size:10,line:{color:"white",width:1}}});
    }
    el("tied").hidden = !metric.tied;
    const pairs = {fixedrange:true,showgrid:false,zeroline:false,
      tickvals:positions,ticktext:ids.map(n => String(n+1).padStart(2,"0")),tickangle:0,
      tickfont:{size:graph.clientWidth<700?10:12},range:[-.6,ids.length-.4],
      title:{text:"Patch pair",font:{size:12},standoff:8}};
    const high = Math.max(...metric.values.flat());
    const rate = {...Charts.axis,nticks:6,range:[-high*.04,high*1.06],
      ticksuffix:area?"%":"",tickfont:{size:12},
      title:{text:units,font:{size:12},standoff:8}};
    return Plotly.react(graph,traces,{
      ...Charts.common, showlegend:false, height:318,
      margin:{l:66,r:12,t:14,b:50},xaxis:pairs,yaxis:rate
    },Charts.config).then(() => {
      if (graph.hasPairListener) return;
      graph.hasPairListener=true;
      graph.on("plotly_click", async event => {
        const index = event.points[0]?.customdata;
        if (!Number.isInteger(index)) return;
        await root.mouseReady;
        el("layer").value=layers[+el("threshold").value];
        openPair(index);
        el("show-maps").click();
      });
    });
  }

  function mural() {
    const shares = data.mural.map(([n,total]) => 100*n/total);
    const small = el("neighbors").clientWidth < 420;
    return Plotly.react(el("neighbors"),[{
      type:"bar", orientation:"h", x:shares, y:names,
      marker:{color:Charts.colors},
      text:shares.map(v=>v.toFixed(1)+"%"), textposition:"outside", cliponaxis:false,
      customdata:data.mural.map(([n,total]) => n+" / "+total+" profiles"),
      hovertemplate:"%{y} · %{text}<br>%{customdata}<extra></extra>"
    }], {
      ...Charts.common, height:180, showlegend:false, bargap:.42,
      margin:{l:75,r:22,t:12,b:30},
      xaxis:{...Charts.axis,dtick:small?25:10,range:[0,100],ticksuffix:"%",tickfont:{size:small?10:12}},
      yaxis:{fixedrange:true,automargin:true,autorange:"reversed",tickfont:{size:small?11:13}}
    },Charts.config);
  }

  function fail(err) {
    el("status").textContent = "The viewer could not open the archived maps. Use a current browser with DecompressionStream support.";
    throw err;
  }
  const updateStains = () => { root.mouseStains = stains().catch(fail) };

  async function setup() {
    el("large").addEventListener("change", () => {
      el("pair").classList.toggle("mu-large", el("large").checked);
    });
    Charts.register("mu-thresholds", profiles, "mu-geometry");
    el("threshold").addEventListener("change", () => Charts.draw(el("thresholds")));
    Charts.register("mu-neighbors", mural);
    Charts.register("mu-plot", chart, "mu-metric");
    Charts.register("mu-endothelium", () =>
      Charts.intervals("mu-endothelium", data.expression.endothelium, [.25,.5,1,2,4,8]));
    Charts.register("mu-tumor", () =>
      Charts.intervals("mu-tumor", data.expression.tumor, [.4,.5,.7,1], 3));
    updateStains();
    for (const control of ["case","channel","outline"]) el(control).addEventListener("change",updateStains);
    describePair();
    await Promise.all([root.mouseStains, ...data.samples.map(load)]);
    data.samples.forEach(mapControls);
    el("guide").disabled = false;
    el("guide").addEventListener("change", chooseFields);
    el("mark").addEventListener("change", () => {
      el("pair").classList.toggle("mu-marked", el("mark").checked);
    });
    for (const control of ["layer","unknown"]) {
      el(control).addEventListener("change",() => data.samples.forEach(s => paint(s)));
    }
    el("status").textContent = "";
    root.dataset.ready = "true";
  }
  root.mouseReady = setup().catch(fail);
})();
