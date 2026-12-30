/* All data for this section are coded aggregates and anonymous local tissue coordinates. */
(() => {
  "use strict";
  const byId = name => document.getElementById("st-" + name);
  const data = JSON.parse(byId("data").textContent);
  const {colors, config, common, axis} = Charts;
  const names = ["Steele", "SSc"];
  function geneChart() {
    const key = byId("gene").value;
    const rows = data.genes[key];
    const compare = {
      ADRA2B: "ADRA2B in mural labels, observed relative to the expected count from total RNA.",
      CCL26: "CCL26 in mural labels, observed relative to the expected count from total RNA.",
      SELE: "SELE RNA rate, T-cell-rich relative to T-cell-free endothelial groups.",
      LEPR: "LEPR RNA rate in nearby F1 fibroblasts, T-cell-rich relative to T-cell-free groups.",
      panel: "Pooled SELE, SELP, ICAM1, VCAM1, NFKB2 and RELB RNA rate beyond 15 µm from T-cell centers, rich relative to free groups."
    };
    const target = byId("gene-chart");
    const traces = [], captions = [], annotations = [];
    const ratios = rows.flatMap(row => row.values);
    const lo = Math.min(0, ...ratios), hi = Math.max(0, ...ratios);
    const ticks = Array.from({length: Math.floor(hi)-Math.ceil(lo)+1}, (_, j) => Math.ceil(lo)+j);
    const small = target.clientWidth < 430;
    const scale = (target.clientWidth - 68) / (hi-lo+.44);
    const diameter = small ? 7 : 10;
    const ratio = x => (2 ** x).toFixed(2) + "×";
    rows.forEach((r, i) => {
      const y = 1 - i, color = colors[i];
      if (!r.values.length) {
        captions.push("<div><strong>—</strong><b>SSc · "+r.n+" donors</b><span>No events in either group</span></div>");
        annotations.push({x: (lo+hi)/2, y, text: "No events", showarrow: false});
        return;
      }
      // Stack close observations without moving any donor along the ratio axis.
      const values = [...r.values].sort((a, b) => a - b);
      const ends = [];
      const lanes = values.map(value => {
        let lane = ends.findIndex(x => (value-x)*scale >= diameter+1);
        if (lane < 0) lane = ends.length;
        ends[lane] = value;
        return lane;
      });
      const spacing = Math.min(.135, .5/Math.max(1,ends.length-1));
      traces.push({
        type: "scatter", mode: "markers", x: values,
        y: lanes.map(lane => y + .20 + (lane-(ends.length-1)/2)*spacing),
        marker: {color, size:diameter, opacity: .85, line: {color: "#fff", width: .6}},
        text: values.map(ratio), hovertemplate: names[i] + " donor · %{text}<extra></extra>"
      });
      traces.push({
        type: "scatter", mode: "markers", x: [r.mean], y: [y - .22],
        marker: {color, size: 13, symbol: "diamond"},
        error_x: {type: "data", symmetric: false, array: [r.hi - r.mean],
          arrayminus: [r.mean - r.lo], color, thickness: 3, width: 5},
        hovertemplate: names[i] + " · " + ratio(r.mean) + " (" + ratio(r.lo) + " – " + ratio(r.hi) + ")<extra></extra>"
      });
      captions.push("<div><strong>" + ratio(r.mean) + "</strong><b>" + names[i] + " · " +
        r.n + " donors</b><span>95% interval <em>" + ratio(r.lo) + "–" + ratio(r.hi) +
        "</em><i> · </i>Holm P = " + Number(r.holm.toPrecision(3)) + "</span></div>");
    });
    byId("gene-readout").innerHTML = captions.join("");
    byId("gene-note").textContent = compare[key] + " Circles show donors, diamonds show geometric means and bars mark 95% donor intervals. The 1× line marks equal rates on a log scale.";
    return Plotly.react(target, traces, {
      ...common, showlegend: false, height: small?252:225, margin: {l: 54, r: 14, t: 17, b: 27}, annotations,
      xaxis: {...axis, tickfont:{size:small ? 11 : 13}, range: [lo - .22, hi + .22], tickvals: ticks,
        ticktext: ticks.map(x => (2 ** x) + "×")},
      yaxis: {fixedrange: true, range: [-.44, 1.56], showgrid: false, zeroline: false,
        tickvals: [1, 0], ticktext: names}
    }, config);
  }

  const pct = v => 100 * (2 ** v - 1);
  const signed = v => (v >= 0 ? "+" : "") + v.toFixed(1).replace("-", "−") + "%";
  function widthChart() {
    const k = byId("width").value;
    const labels = ["T cells", "Macrophages", "Dendritic cells", "Other cells"];
    const pair = data.density[k];
    const traces = pair.map((series, i) => ({
      type: "scatter", mode: "markers", name: names[i] + " · " + series[0].donors,
      y: labels.map((_, j) => 3 - j + (i ? -.155 : .155)), x: series.map(q => pct(q.mean)),
      marker: {color: colors[i], size: 10, symbol: i ? "diamond" : "circle"},
      error_x: {type: "data", symmetric: false, array: series.map(q => pct(q.hi) - pct(q.mean)),
        arrayminus: series.map(q => pct(q.mean) - pct(q.lo)), thickness: 2, color: colors[i], width: 4},
      text: series.map((q, j) => labels[j] + " · " + names[i] + "<br>" + signed(pct(q.mean)) + " (" +
        signed(pct(q.lo)) + " to " + signed(pct(q.hi)) + ")"),
      hovertemplate: "%{text}<extra></extra>"
    }));
    const target = byId("density");
    const ready = Plotly.react(target, traces, {
      ...common, height: 312, showlegend: true, margin: {l: 102, r: 16, t: 42, b: 32},
      legend: {...common.legend, font:{size:target.clientWidth<420?11:13}},
      xaxis: {...axis, ticksuffix: "%", nticks: 5, rangemode:"tozero"},
      yaxis: {fixedrange: true, showgrid: false, zeroline: false, tickvals: [3, 2, 1, 0],
        ticktext: labels, tickfont:{size:target.clientWidth<450?11:13}, range: [-.49, 3.49]}
    }, config);
    byId("width-note").textContent = "Bars mark 95% donor intervals. The estimated T-cell density changes were " +
      pair.map((s, i) => signed(pct(s[0].mean)) + " (" + signed(pct(s[0].lo)) +
        " to " + signed(pct(s[0].hi)) + ") in " + names[i]).join(" and ") + ".";
    return ready;
  }

  async function pairsChart() {
    const m = data.radial[byId("fraction").value];
    const target = byId("pairs"), rows = m.pairs;
    const ys = rows.map((_,j) => rows.length-j);
    const group = ["Near", "Far"];
    const traces = group.map((name,k) => ({
      type:"scatter", mode:"markers", name,
      x:rows.map(pair => 100*pair[k]), y:ys,
      marker:{color:colors[k], size:11, symbol:k?"diamond":"circle", line:{color:"#fff",width:.8}},
      text:rows.map((_,j) => "D"+(j+1)+" · "+name),
      hovertemplate:"%{text} · %{x:.1f}%<extra></extra>"
    }));
    const pct = x => (100*x).toFixed(1);
    byId("share").textContent = "Donor means · "+pct(m.near)+"% near vs "+pct(m.far)+
      "% far · "+(m.mean>0?"+":"")+pct(m.mean)+" percentage points (95% interval "+
      pct(m.lo)+" to "+pct(m.hi)+")";
    const maximum = Math.ceil(10*Math.max(...rows.flat()))*10;
    await Plotly.react(target, traces, {
      ...common, showlegend:true, height:310, margin:{l:34,r:16,b:32,t:44},
      shapes:rows.map((pair,j) => ({
        type:"line", x0:100*pair[0], x1:100*pair[1], y0:ys[j], y1:ys[j],
        line:{color:"#a5b9bd",width:2.5}, layer:"below"
      })),
      xaxis:{...axis,range:[-maximum*.04,maximum*1.04],nticks:6,ticksuffix:"%",zeroline:false},
      yaxis:{fixedrange:true,showgrid:false,zeroline:false,range:[.4,rows.length+.6],
        tickvals:ys,ticktext:ys.map((_,i)=>"D"+(i+1)+" ")}
    },config);
    if (!target.linked) {
      target.on("plotly_click", e => {
        byId("donor").selectedIndex = e.points[0].pointNumber;
        tissue();
        if (location.hash === "#st-fields") byId("fields").scrollIntoView();
        else location.hash = "st-fields";
      });
      target.linked = true;
    }
  }

  function veinChart() {
    const x = data.cdh23.map((_,j) => j+1);
    const values = data.cdh23;
    const small = byId("veins").clientWidth < 450;
    return Plotly.react(byId("veins"), [{
      type:"bar", x, y:values, marker:{color:values.map(v => colors[Number(v<0)])},
      hovertemplate:"Donor rank %{x} · %{y:+.2f}<extra></extra>"
    }], {
      ...common, showlegend:false, height:290, margin:{l:52,r:10,b:56,t:15},
      xaxis:{fixedrange:true, showgrid:false, zeroline:false, tickvals:x,
        tickfont:{size:small?10:12}, title:{text:"Donor rank",font:{size:13}}},
      yaxis:{...axis,title:{text:"Log rate contrast",font:{size:13}}}
    },config);
  }

  const side = 224, size = side * side;
  const bands = [[8,17,29], [11,33,51], [18,105,87], [14,36,51], [69,54,99], [11,25,40]];
  const types = [
    {bit: 1, label: "T cell", color: "#ffdb60"},
    {bit: 16, label: "F3 fibroblast", color: "#ff8fbb"},
    {bit: 2, label: "Macrophage", color: "#7df4eb"}
  ];
  const raster = document.createElement("canvas");
  raster.width = raster.height = side;
  const native = raster.getContext("2d");
  const tile = native.createImageData(side, side);

  let selection;
  function tissue(selected) {
    selection = selected;
    const index = byId("donor").selectedIndex * 2 + byId("field").selectedIndex;
    const field = data.fields[index];
    if (!field.raw) {
      const b = atob(field.planes);
      field.raw = new Uint8Array(b.length);
      for (let p=0; p<b.length; p++) field.raw[p] = b.charCodeAt(p);
    }
    const raw = field.raw, stain = byId("stain").selectedIndex;
    const showBands = byId("bands").checked, showCells = byId("cells").checked;
    byId("cell-key").hidden = !showCells;
    byId("band-key").hidden = !showBands;
    byId("stain-name").textContent = "DAPI" + (stain === 3 ? "" : " + " + byId("stain").value);
    const right = byId("right").getContext("2d");
    for (const id of ["left", "right"]) {
      const ctx = byId(id).getContext("2d");
      const map = id === "right";
      for (let p=0; p<size; p++) {
        const d = raw[p], s = stain === 3 ? 0 : raw[(stain+1)*size+p];
        const bg = bands[showBands ? raw[4*size+p] : 0];
        tile.data[p*4]   = map ? bg[0] + d*.23 : 5  + .52*d + .15*s;
        tile.data[p*4+1] = map ? bg[1] + d*.25 : 10 + .51*d + s;
        tile.data[p*4+2] = map ? bg[2] + d*.45 : 24 + d + .63*s;
        tile.data[p*4+3] = 255;
      }
      native.putImageData(tile, 0, 0);
      ctx.setTransform(3, 0, 0, 3, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(raster, 0, 0);
      if (map) {
        ctx.beginPath();
        for (const line of field.lines) {
          ctx.moveTo(line[0]/10, line[1]/10);
          for (let i=2; i<line.length; i+=2) ctx.lineTo(line[i]/10, line[i+1]/10);
        }
        ctx.strokeStyle = "#f7faf8";
        ctx.lineWidth = 1.05;
        ctx.stroke();
      }
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#fff";
      ctx.fillStyle = "#061524d6";
      ctx.fillRect(5, 209, 59, 10);
      ctx.beginPath();
      ctx.moveTo(9, 214);
      ctx.lineTo(59, 214);
      ctx.stroke();
    }
    const counts = [0, 0, 0];
    for (const cell of field.cells) {
      const [cx,cy,flags] = cell;
      const which = types.findIndex(t => t.bit & flags);
      if (which < 0) continue;
      counts[which]++;
      if (!showCells) continue;
      const x = cx/10, y = cy/10;
      right.save();
      right.translate(x, y);
      right.beginPath();
      if (which === 0) right.arc(0, 0, 1.95, 0, 2*Math.PI);
      else {
        if (which === 1) right.rotate(Math.PI/4);
        right.rect(-1.9, -1.9, 3.8, 3.8);
      }
      right.fillStyle = types[which].color;
      right.strokeStyle = "#060e19";
      right.lineWidth = .55;
      right.fill();
      right.stroke();
      if (cell === selected) {
        right.beginPath();
        right.arc(0, 0, 4.6, 0, Math.PI * 2);
        right.lineWidth = 1.1;
        right.strokeStyle = "#fff";
        right.stroke();
      }
      right.restore();
    }
    const report = byId("counts");
    report.textContent = selected ?
      types.find(t => t.bit & selected[2]).label + " · " + (selected[3]/10).toFixed(1) + " µm from the assigned exterior" :
      field.cells.length + " assigned cells · " + counts[0] + " T cells · " + counts[1] + " F3 fibroblasts · " + counts[2] + " macrophages";
  }

  function pick(event) {
    if (!byId("cells").checked) return;
    const box = byId("right").getBoundingClientRect();
    const x = side*(event.clientX-box.left)/box.width, y = side*(event.clientY-box.top)/box.height;
    const field = data.fields[2*byId("donor").selectedIndex + byId("field").selectedIndex];
    let best=6, match;
    for (const cell of field.cells) {
      if (!types.some(t => t.bit & cell[2])) continue;
      const r = Math.hypot(cell[0]/10 - x, cell[1]/10 - y);
      if (r < best) { best=r; match=cell; }
    }
    tissue(match);
  }

  function start() {
    Charts.register("st-gene-chart", geneChart, "st-gene");
    Charts.register("st-pairs", pairsChart, "st-fraction");
    Charts.register("st-density", widthChart, "st-width");
    Charts.register("st-resident", () => Charts.intervals("st-resident", data.residency, [.4,.6,.8,1,1.2]));
    Charts.register("st-veins", veinChart);
    for (const id of ["donor","field","stain","bands","cells"]) byId(id).addEventListener("change", () => tissue());
    byId("right").addEventListener("click", pick);
    byId("right").addEventListener("keydown", event => {
      if (!byId("cells").checked || !["ArrowLeft","ArrowRight","Escape"].includes(event.key)) return;
      event.preventDefault();
      const field = data.fields[2*byId("donor").selectedIndex + byId("field").selectedIndex];
      const markers = field.cells.filter(c => types.some(t => t.bit & c[2]));
      if (event.key === "Escape" || !markers.length) return tissue();
      const direction = event.key === "ArrowRight" ? 1 : -1;
      const pos = selection ? markers.indexOf(selection) : (direction === 1 ? -1 : 0);
      tissue(markers[(pos + direction + markers.length) % markers.length]);
    });
    tissue();
  }
  start();
})();
