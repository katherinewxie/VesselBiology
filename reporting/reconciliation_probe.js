// Shared by both mouse pages and the independently generated 15-section document.
async function auditReconciliation(){
  const e=k=>document.getElementById('xr-'+k), root=document.getElementById('gt-compare');
  const ok=(v,why)=>{if(!v)throw Error('RNA comparison · '+why)};
  const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
  async function until(test,why){
    for(let i=0;i<180;i++){if(test())return;await pause(45)}
    ok(false,'timeout '+why);
  }
  const hash=async a=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',a)),
      x=>x.toString(16).padStart(2,'0')).join('');
  await until(()=>root?.dataset.ready==='yes','initial plot render');
  const raw=e('data').textContent, d=JSON.parse(raw);
  const res={version:d.version, payload:await hash(new TextEncoder().encode(raw)),
    scopeViews:0,skinViews:0,hovers:0,downloads:0,details:root.querySelectorAll('details').length};
  ok(res.payload===root.dataset.version && d.scopes.length===444,'payload or denominators');
  ok(root.innerText.includes('348 → 159') && root.innerText.includes('82.0 → 80.2') &&
    root.innerText.includes('55,598') && root.innerText.includes('31,528'),'joint estimates');
  for(const elem of root.querySelectorAll('a[href^="#"]'))ok(document.getElementById(elem.hash.slice(1)),'links');
  const change=(k,v)=>{
    const node=e(k);node.value=String(v);ok(node.value===String(v),'missing '+k+' '+v);
    node.dispatchEvent(new Event('change',{bubbles:true}));
  };
  const plot=e('plot'), skin=e('skinplot');
  const shown=(chart,key)=>chart.dataset.ready==='yes' && chart.dataset.signature===key &&
        chart.querySelectorAll('.scatterlayer .point').length>0;
  const close=(a,b)=>Math.abs(a-b)<1e-7;
  for(const gene of d.genes)for(const view of [0,1,2])for(const unit of [1,100]){
    e('gene').value=gene;e('view').value=String(view);change('units',unit);
    await until(()=>shown(plot,[gene,view,unit].join('|')),'rate chart '+[gene,view,unit]);
    const menu=d.panels[view];
    ok(plot.data.length===2 && e('current').querySelectorAll('tbody tr').length===menu.length,'count table');
    for(let i=0;i<2;i++)for(let j=0;j<menu.length;j++){
      const v=d.scopes.find(r=>r.gene===gene && r.scope===menu[j][0] && r.side==='SR'[i]);
      ok(close(plot.data[i].x[j],v.molecules*1e6/v.denominator/unit),'rate '+[i,j,gene,view,unit]);
    }
    const dataRows=Array.from(e('current').querySelectorAll('tbody tr'));
    for(const [j,row] of dataRows.entries()){
      const ci=d.intervals.find(x=>x.scope===menu[j][0] && x.gene===gene);
      const expected=ci?ci.finite+' / '+ci.draws:'—';
      ok(row.cells[7].textContent.replaceAll(',','')===expected,'usable spatial draws');
      if(ci && ci.finite<ci.draws)ok(e('readout').textContent.includes('conditional'),'sparse warning');
      if(plot.data[0].x[j]===0)ok(plot.layout.annotations[j].text==='—','zero baseline ratio');
    }
    const pieces=Array.from(e('balance').querySelectorAll('tbody tr'));
    ok(pieces.length===5 && e('balance').querySelector('caption').textContent.startsWith(gene+' ·'),
       'missing RNA contributions');
    const number=s=>Number(s.replaceAll(',','').replace('−','-'));
    for(let i=0;i<2;i++){
      const vals=pieces.map(r=>number(r.cells[3+i].textContent));
      const find=k=>d.scopes.find(r=>r.gene===gene && r.side==='SR'[i] && r.scope===k);
      const expected=['intersection','region','outside','unassigned','all_q20'].map(k=>find(k).molecules);
      expected[1]-=expected[0];
      const tolerance=unit===1?.00501:.0000501;
      ok(vals.every((v,j)=>Math.abs(v-expected[j]*1e6/find('all_q20').denominator/unit)<tolerance) &&
        Math.abs(vals.slice(0,4).reduce((a,b)=>a+b,0)-vals[4])<5*tolerance,'RNA contribution totals');
    }
    res.scopeViews++;
  }
  e('gene').value='Rhoj'; e('view').value='0';change('units','1');
  await until(()=>shown(plot,'Rhoj|0|1'),'rate reset');
  for(const gene of ['Cdc42','Rhoj','Rhoq']){
    change('target',gene);
    await until(()=>shown(skin,gene+'|'+e('base').value),'target '+gene);
    ok(e('base').disabled===(gene==='Rhoq'),'absent probe');
    for(const base of gene==='Rhoq'?['cpm']:['cpm','shared_cpm','without_pair_cpm']){
      if(gene!=='Rhoq')change('base',base);
      await until(()=>shown(skin,gene+'|'+base),'skin '+[gene,base]);
      const data=d.skin.filter(r=>r.gene===gene);
      ok(data.length===(gene==='Rhoq'?13:17) && data.length===skin.data[0].x.length &&
        data.length===e('skindata').querySelectorAll('tbody tr').length,'skin source rows');
      const key=({cpm:'total',shared_cpm:'shared',without_pair_cpm:'without_pair'})[base];
      let higher=0;
      data.forEach((t,j)=>{
        for(const [i,f] of ['fib','epi'].entries()){
          ok(close(skin.data[i].x[j],t[f+'_n']*1e6/t[f+'_'+key]),'skin rates '+[i,j]);
        }
        if(t.assay==='atlas' && skin.data[0].x[j]>skin.data[1].x[j])higher++;
      });
      ok(higher===(gene==='Cdc42'?(base==='shared_cpm'?0:8):13),'skin direction');
      res.skinViews++;
    }
  }
  change('target','Cdc42');
  await until(()=>shown(skin,'Cdc42|cpm') && !e('base').disabled,'skin reset');
  for(const g of [plot,skin]){
    g.scrollIntoView({block:'center',behavior:'instant'});await pause(90);
    Plotly.Fx.hover(g,[{curveNumber:0,pointNumber:1}]);await pause(150);
    ok(!!g.querySelector('.hoverlayer .hovertext,.hoverlayer .legend'),'hover '+g.id);
    Plotly.Fx.unhover(g);res.hovers++;
  }
  for(const [i,item] of d.files.entries()){
    change('file',i);
    const a=e('save'), raw=a.href.split(',')[1];
    ok(a.download===item.name+'.tsv' && raw===item.data,'download '+item.name);
    const bytes=Uint8Array.from(atob(raw),c=>c.charCodeAt(0));
    ok(await hash(bytes)===item.sha && new TextDecoder().decode(bytes).trimEnd().split('\n').length-1===item.rows,
       'download digest '+item.name);
    res.downloads++;
  }
  change('file',0);
  ok(!root.querySelector('img,iframe,object') && root.scrollWidth<=root.clientWidth+2,'resource or overflow');
  return res;
}
