// Both versions use identical aggregate bytes. No remote requests or identifiers.
(() => {
  'use strict';
  const root=document.getElementById('gt-compare');
  if(!root) return;
  const el=k=>document.getElementById('xr-'+k);
  const d=JSON.parse(el('data').textContent);
  const color=k=>getComputedStyle(root).getPropertyValue('--xr-'+k).trim();
  const n=(v,p=0)=>Number.isFinite(v)?v.toLocaleString('en-US',{minimumFractionDigits:p,maximumFractionDigits:p}):'—';
  const options=(id,items)=>items.forEach(([v,t])=>el(id).add(new Option(t,v)));
  function tab(id,caption,header,rows) {
    const box=document.createElement('div'),table=document.createElement('table');
    box.className='xr-scroll';box.tabIndex=0;box.setAttribute('aria-label',caption);box.setAttribute('role','region');
    table.createCaption().textContent=caption;
    const add=(part,values,head=false)=>{
      const tr=part.insertRow();
      values.forEach((s,i)=>{
        const cell=document.createElement(head || i===0?'th':'td');
        if(head || i===0)cell.scope=head?'col':'row';
        cell.textContent=s;tr.append(cell);
      });
    };
    add(table.createTHead(),header,true);
    const body=table.createTBody();
    rows.forEach(row=>add(body,row));
    box.append(table);el(id).replaceChildren(box);
  }
  async function plot(id,rows,a,b,axis,signature,skin=false){
    const target=el(id);
    const small=target.getBoundingClientRect().width<455;
    const y=rows.map((r,i)=>rows.length-i);
    const points=(k,title,c,sym,shift)=>({
      type:'scatter',mode:'markers',name:title,
      x:rows.map(r=>r[k]),y:y.map(i=>i+shift),
      marker:{symbol:sym,size:small?9:11,line:{width:1,color:color('paper')},color:color(c)},
      text:rows.map(r=>r['tip'+k]),hovertemplate:'%{text}<extra></extra>',cliponaxis:false
    });
    const xmax=Math.max(...rows.map(r=>Math.max(r.a,r.b)),0.01);
    const layout={
      font:{family:'system-ui, sans-serif',color:color('text'),size:small?11:12},
      margin:{l:skin?(small?107:137):(small?94:116),r:skin?8:small?41:55,b:52,t:12},
      paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',
      xaxis:{range:[-.035*xmax,xmax*1.07],gridcolor:color('line'),zeroline:false,nticks:small?4:6,
        fixedrange:true,title:{text:axis,font:{size:small?11:12}},tickformat:'~g'},
      yaxis:{range:[.35,rows.length+.65],tickvals:y,ticktext:rows.map(r=>r.label+' '),
        showgrid:false,zeroline:false,fixedrange:true,tickfont:{size:small?10:12}},
      showlegend:false,hovermode:'closest',hoverdistance:15,dragmode:false,
      hoverlabel:{bgcolor:color('paper'),bordercolor:color('line'),font:{color:color('text'),size:12}},
      annotations:skin?[]:rows.map((r,i)=>({
        text:r.a>0?n(r.b/r.a,2)+'×':'—',x:1.015,xref:'paper',y:y[i],xanchor:'left',showarrow:false,
        font:{size:small?10:12,color:color('text')}
      })),
      shapes:skin&&rows.length>13?[{type:'line',y0:4.5,y1:4.5,x0:0,x1:1,xref:'paper',line:{width:1.3,color:color('muted'),dash:'dot'}}]:[]
    };
    const offset=skin ? .065 : .07;
    target.dataset.ready='no';
    await Plotly.react(target,[points('a',a,'s','circle',offset),points('b',b,'r','diamond',-offset)],
      {...layout,shapes:[...layout.shapes,...rows.map((r,i)=>({
        type:'line',x0:r.a,x1:r.b,y0:y[i]+offset,y1:y[i]-offset,line:{color:color('line'),width:3},layer:'below'
      }))]}, {responsive:true,displayModeBar:false,scrollZoom:false,displaylogo:false});
    target.dataset.signature=signature;target.dataset.ready='yes';
  }
  const scope=new Map(d.scopes.map(v=>[[v.side,v.scope,v.gene].join('|'),v]));
  const intervals=new Map(d.intervals.map(v=>[[v.scope,v.gene].join('|'),v]));
  function balance(gene,unit,near){
    const precision=unit===1?2:4;
    const rows=[
      ['Both tumor calls','intersection'],
      ['Other cells inside','region','intersection'],
      ['Cells outside','outside'],
      ['No assigned cell','unassigned'],
      ['All Q20','all_q20']
    ].map(([label,key,remove])=>{
      const parts=['S','R'].map(side=>{
        const value=k=>scope.get([side,k,gene].join('|'));
        const ref=value('all_q20').denominator;
        const count=value(key).molecules-(remove?value(remove).molecules:0);
        const exposure=value(key).denominator-(remove?value(remove).denominator:0);
        return {count,share:100*exposure/ref,part:1e6*count/ref/unit};
      });
      const [s,r]=parts,delta=r.part-s.part;
      return [label,n(s.count)+' / '+n(r.count),n(s.share,2)+' / '+n(r.share,2),
        n(s.part,precision),n(r.part,precision),(delta>0?'+':'')+n(delta,precision)];
    });
    tab('balance',gene+' · contributions to all Q20 RNA in the section. The first four rows add to the total before rounding.',
      ['RNA pool','Counts S / R','RNA share (%) S / R','S '+near,'R '+near,'R − S'],rows);
  }
  async function drawScope() {
    const gene=el('gene').value, view=Number(el('view').value), unit=Number(el('units').value);
    const table=[], choices=d.panels[view];
    let incomplete=false, single=false, undefinedRatio=false;
    const near=unit===1?'CPM':'per 10,000';
    const precision=unit===1?2:3;
    const rows=choices.map(([key,label])=>{
      const [s,r]=['S','R'].map(side=>scope.get([side,key,gene].join('|')));
      const ci=intervals.get(key+'|'+gene);
      const detail=v=>label+' · '+(v.side==='S'?'S':'R')+'<br>'+gene+' '+n(v.cpm/unit,precision)+' '+near+
        '<br>'+n(v.molecules)+' of '+n(v.denominator)+'<br>'+(v.cells==null?'Includes unassigned RNA':n(v.cells)+' cells');
      if(ci && ci.finite<ci.draws)incomplete=true;
      if(s.molecules===1)single=true;
      if(!s.molecules)undefinedRatio=true;
      const range=ci?n(ci.low,3)+'–'+n(ci.high,3):'—';
      const usable=ci?n(ci.finite)+' / '+n(ci.draws):'—';
      table.push([label,n(s.cells)+' / '+n(r.cells),n(s.molecules)+' / '+n(r.molecules),
        n(s.denominator)+' / '+n(r.denominator), n(s.cpm/unit,precision)+' / '+n(r.cpm/unit,precision),
        n(r.cpm/s.cpm,3),range,usable]);
      return {a:s.cpm/unit,b:r.cpm/unit,label,tipa:detail(s),tipb:detail(r)};
    });
    const notes=[
      'Profiles use the full section. Markers use the tumor-rich region. Both calls require agreement on the same cells.',
      '“Only” means the other rule did not call that cell tumor-like. The final row uses distance to a predicted wall.',
      'The profile rule spans the full section unless marked “in region”. Marker calls are regional. EC means endothelial. Myel. means myeloid.'
    ];
    el('readout').textContent='Numbers on the right give resistant / sensitive. '+notes[view]+
      (undefinedRatio?' A dash on the plot means zero sensitive counts.':'')+
      (single?' Some sensitive groups contain just one molecule. Their ratios are unstable.':'')+
      (incomplete?' Some spatial draws have no defined ratio. The table reports the usable draws and their conditional ranges.':'');
    balance(gene,unit,near);
    tab('current',gene+' · S / R. Spatial intervals are shown when estimated.',
      ['Set','Cells','Molecules','Total RNA',near,'R / S','95% range','Usable draws'],table);
    await plot('plot',rows,'Sensitive','Resistant',gene+' '+near,[gene,view,unit].join('|'));
  }
  async function drawSkin(){
    const gene=el('target').value;
    const only=gene==='Rhoq';
    if(only)el('base').value='cpm';
    el('base').disabled=only;
    const base=el('base').value;
    const units=d.skin.filter(r=>r.gene===gene);
    const counts=[0,0], table=[];
    let atlas=0, spatial=0;
    const rows=units.map(r=>{
      const isAtlas=r.assay==='atlas';
      const a=r['fib_'+base],b=r['epi_'+base];
      const label=isAtlas?r.unit.replace('_PWD',' d').replace(/_/g,' '):r.unit.replace('w_','Skin ').replace('ll37_','LL37 ').replace('v_skin','ctrl').replace('arn22089','ARN').replace(/ v$/,' ctrl');
      if(isAtlas)atlas++;else spatial++;
      if(a>b)counts[isAtlas?0:1]++;
      const tip=(key,v)=>r.unit+'<br>'+(key==='fib'?'Fibroblast':'Epidermal')+' · '+n(v,1)+' CPM<br>'+
        n(r[key+'_n'])+' counts in '+n(r[key+'_cells'])+' cells';
      table.push([r.unit,n(r.fib_cells)+' / '+n(r.epi_cells),n(r.fib_n)+' / '+n(r.epi_n),n(a,1),n(b,1)]);
      return {a,b,label,tipa:tip('fib',a),tipb:tip('epi',b)};
    });
    el('skininfo').textContent='Higher in fibroblasts in '+counts[0]+' of '+atlas+' atlas libraries'+
      (only?'. Rhoq has no Xenium probe. The overlap denominator is unavailable.':
      ' and '+counts[1]+' of '+spatial+' Xenium sections below the dotted line. Compare within rows. ARN labels indicate ARN22089.');
    tab('skindata',gene+' · fibroblast (F) and epidermal (E) calls',
      ['Unit','Cells F / E','Counts F / E','F CPM','E CPM'],table);
    await plot('skinplot',rows,'Fibroblast','Epidermal',gene+' per million',[gene,base].join('|'),true);
  }
  function file(){
    const item=d.files[Number(el('file').value)];
    const a=el('save');
    a.href='data:text/tab-separated-values;base64,'+item.data;
    a.download=item.name+'.tsv';
    el('rows').textContent=a.download+' · '+n(item.rows)+' rows · SHA-256 '+item.sha;
  }
  options('gene',d.genes.map(g=>[g,g]));options('file',d.files.map((v,i)=>[i,v.title]));
  for(const k of ['view','units','gene'])el(k).addEventListener('change',drawScope);
  for(const k of ['target','base'])el(k).addEventListener('change',drawSkin);
  el('file').addEventListener('change',file);
  const all=()=>Promise.all([drawScope(),drawSkin()]);
  file();all().then(()=>{root.dataset.ready='yes'});
  let timer;
  function redraw(){clearTimeout(timer);timer=setTimeout(all,140)}
  window.addEventListener('resize',redraw);
  matchMedia('(prefers-color-scheme:dark)').addEventListener('change',redraw);
  new MutationObserver(redraw).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});
})();
