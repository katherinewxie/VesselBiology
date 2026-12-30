/* Plot only visible panels. Redraw with the selected controls when a panel reopens. */
const Charts = (() => {
  "use strict";
  const colors = ["#07756e", "#b5502f"];
  const axis = {
    fixedrange:true, zeroline:true, zerolinecolor:"#708483", zerolinewidth:1.4,
    gridcolor:"#dbe4e3", showline:false, automargin:true
  };
  const config = {displayModeBar:false, responsive:false, scrollZoom:false};
  const common = {
    plot_bgcolor:"rgba(0,0,0,0)", paper_bgcolor:"rgba(0,0,0,0)",
    font:{family:"system-ui, sans-serif", size:13, color:"#263f4b"},
    hovermode:"closest", dragmode:false, hoverlabel:{align:"left"},
    legend:{x:0,y:1.03,yanchor:"bottom",orientation:"h",itemclick:false,itemdoubleclick:false}
  };
  const drawings = new Map();
  function draw(target) {
    if (!target.clientWidth) return;
    target.chartWidth = target.clientWidth;
    target.drawn = Promise.resolve(drawings.get(target)()).then(() => {
      if (target.clientWidth && target._fullLayout?.width !== target.clientWidth) {
        return Plotly.relayout(target, {width:target.clientWidth});
      }
    });
    return target.drawn;
  }
  const resize = new ResizeObserver(entries => {
    for (const {target} of entries) {
      // Plotly also sets the plot height. Wait for the next frame so those
      // changes are never delivered inside the current resize notification.
      if (target.clientWidth && target.clientWidth !== target.chartWidth) {
        requestAnimationFrame(() => {
          if (target.clientWidth !== target.chartWidth) draw(target);
        });
      }
    }
  });
  function register(id, render, control) {
    const target = document.getElementById(id);
    drawings.set(target, render);
    if (control) document.getElementById(control).addEventListener("change", () => draw(target));
    resize.observe(target);
  }

  // Rows contain estimates and interval endpoints in the original ratio units.
  function intervals(id, rows, ticks, digits = 2) {
    const el = document.getElementById(id);
    const small = el.clientWidth < 480;
    const pos = rows.map((_, j) => rows.length - j);
    const fmt = x => x.toFixed(digits) + "×";
    const toX = Math.log2;
    const min = Math.min(...ticks.map(toX), ...rows.map(r => toX(r.lo)));
    const max = Math.max(...ticks.map(toX), ...rows.map(r => toX(r.hi)));
    const pad = (max - min) * .055;
    const traces = rows.map((r,j) => {
      const color = colors[r.color || 0];
      return {
        type:"scatter", mode:"markers", x:[toX(r.mean)], y:[pos[j]],
        marker:{size:small?8:12, color, symbol:r.color ? "diamond" : "circle"},
        error_x:{type:"data", symmetric:false, thickness:2.7, width:5, color,
          array:[toX(r.hi) - toX(r.mean)], arrayminus:[toX(r.mean) - toX(r.lo)]},
        hovertemplate:r.label+"<br>"+fmt(r.mean)+" ("+fmt(r.lo)+" – "+fmt(r.hi)+")<extra></extra>"
      };
    });
    const labels = rows.map((r,i) => ({
      x:1, xref:"paper", y:pos[i], xanchor:"left", xshift:small?3:14, showarrow:false,
      font:{size:small?11:13,color:colors[r.color||0]}, text:"<b>"+fmt(r.mean)+"</b>"
    }));
    return Plotly.react(el,traces,{
      ...common, showlegend:false, height:94+rows.length*52,
      margin:{l:12,r:small?55:86,t:16,b:40},annotations:labels,
      xaxis:{...axis,range:[min-pad,max+pad],tickvals:ticks.map(toX),ticktext:ticks.map(k=>k+"×"),
        tickfont:{size:small?10:12}},
      yaxis:{fixedrange:true, automargin:true, showgrid:false, zeroline:false, range:[.4,rows.length+.6],
        tickfont:{size:small?11:13}, tickvals:pos, ticktext:rows.map(r=>r.label+"  ")}
    },config);
  }
  return {draw, register, colors, axis, common, config, intervals};
})();
