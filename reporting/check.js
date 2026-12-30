(() => {
  const report = {errors:[], navigation:[], plots:{}, interactions:{}, details:0};
  const error = e => report.errors.push(String(e).slice(0,600));
  addEventListener("error",e=>error(e.message||e.target?.nodeName),true);
  addEventListener("securitypolicyviolation",e=>error("CSP "+e.violatedDirective+" "+e.blockedURI));
  addEventListener("unhandledrejection",e=>error(e.reason));
  console.error = (...args)=>error(args.join(" "));
  const require=(test,reason)=>{if(!test)throw Error(reason)};
  const paint=()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
  const width=()=>{
    const d=document.documentElement;
    require(d.scrollWidth<=d.clientWidth+1,"Page overflow "+d.scrollWidth+"/"+d.clientWidth+" "+location.hash);
  };
  const ids=__FINDINGS__;
  const get = id => document.getElementById(id);
  const visible = el => el && el.getBoundingClientRect().width > 0;
  function checkChoices(panel) {
    // Native dropdowns can truncate a choice even when the page fits the viewport.
    const ctx = document.createElement("canvas").getContext("2d");
    for (const select of panel.querySelectorAll("select")) {
      if (!visible(select)) continue;
      const cs = getComputedStyle(select);
      ctx.font = cs.fontWeight+" "+cs.fontSize+" "+cs.fontFamily;
      const width = select.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
      for (const option of select.options) {
        require(ctx.measureText(option.text).width+12 <= width, "Clipped option "+select.id+" "+option.text);
      }
    }
  }
  const onScreen = el => visible(el) && el.getBoundingClientRect().top<innerHeight &&
    el.getBoundingClientRect().bottom>0;
  const checkPlot = async el => {
    await el.drawn;
    const marks = el.querySelector(".scatterlayer .point,.scatterlayer .js-line,.barlayer .point path");
    require(visible(el) && el._fullLayout && el.data?.length && el.querySelector(".main-svg") && marks,"Plotly "+el.id);
    const svg = el.querySelector(".main-svg").getBoundingClientRect();
    require(Math.abs(svg.width-el.clientWidth)<2,"Plot width "+el.id+" "+svg.width+" vs "+el.clientWidth);
    const legend = el.querySelector(".legend");
    if (legend) require(legend.getBoundingClientRect().bottom<=svg.y+el._fullLayout._size.t+1,"Legend overlaps "+el.id);
    for (const t of el.querySelectorAll(".xtick text,.ytick text,.annotation-text,.bartext,.legendtext")) {
      const b = t.getBoundingClientRect();
      require(b.left>=svg.left-2 && b.right<=svg.right+2 && b.top>=svg.top-2 && b.bottom<=svg.bottom+2,
        "Clipped chart label "+el.id+" "+t.textContent+" x="+(b.left-svg.left)+" y="+(b.top-svg.top));
    }
    return el.data.length;
  };
  async function selected(id) {
    await paint();
    const tab=get("tab-"+id), panel=get(id);
    require(location.hash==="#"+id && tab.getAttribute("aria-selected")==="true" && tab.tabIndex===0,
      "Wrong selection "+id);
    require(visible(panel) && !panel.hidden && panel.getAttribute("aria-labelledby")===tab.id &&
      panel.getBoundingClientRect().top<innerHeight, "Panel "+id);
    require(document.querySelectorAll('[role="tab"][aria-selected="true"]').length===1 &&
      document.querySelectorAll('[role="tabpanel"]:not([hidden])').length===1, "Selection not unique");
    if (visible(get("picker"))) {
      require(!visible(get("findings-list")) && get("selection").textContent.includes(tab.lastChild.textContent),
        "Compact menu "+id);
    } else require(onScreen(tab), "Active tab out of view "+id);
    width();
    return panel;
  }
  async function showFinding(id) {
    const tab=get("tab-"+id);
    if (!visible(tab)) get("picker").click();
    require(visible(tab),"Unreachable tab "+id);
    tab.click();
    return selected(id);
  }
  function disclosures(parent) {
    for (const d of parent.querySelectorAll("details")) {
      const original=d.open, s=d.querySelector("summary");
      require(visible(s),"Hidden disclosure "+d.id);
      s.click(); require(d.open!==original,"Details did not toggle");
      width(); s.click(); require(d.open===original,"Details did not reset");
      for (const wrap of d.querySelectorAll(".table-wrap")) {
        d.open = true;
        require(wrap.clientWidth && wrap.scrollWidth<=wrap.clientWidth+1, "Table overflow "+s.textContent);
        if (getComputedStyle(wrap.querySelector("thead")).position==="absolute") {
          for (const cell of wrap.querySelectorAll("td")) require(cell.dataset.label, "Missing table label");
        }
        d.open = original;
      }
      report.details++;
    }
  }
  addEventListener("load",async()=>{
    try {
      await paint();
      report.viewport=[innerWidth,innerHeight];
      width();
      const tabs=[...document.querySelectorAll('[role="tab"]')];
      require(tabs.length===ids.length && tabs.every((a,i) => a.hash==="#"+ids[i] &&
        a.getAttribute("aria-controls")===ids[i]), "Findings index");
      require(!get(ids[0]).hidden, "First finding");
      for (const id of ids) {
        const panel=await showFinding(id);
        checkChoices(panel);
        for (const key of ["h2",".lead","figure figcaption",".significance p",".implication p"]) {
          const e=panel.querySelector(key);
          require(visible(e) && e.textContent.trim().length>12,"Missing "+key+" in "+id);
        }
        require(!/\blicen[cs]e\b|permission is hereby granted/i.test(document.body.innerText),"License in reading view");
        const plots=[...panel.querySelectorAll(".plot")];
        require(plots.length,"No plot "+id);
        for (const plot of plots) report.plots[plot.id]=await checkPlot(plot);
        report.navigation.push("#"+id);
        disclosures(panel);
      }
      disclosures(document.querySelector("footer"));
      require(report.details===document.querySelectorAll("details").length,"Disclosure coverage");
      const key=(el,key)=>el.dispatchEvent(new KeyboardEvent("keydown",{key,bubbles:true,cancelable:true}));
      const compact=visible(get("picker"));
      if (compact) get("picker").click();
      key(tabs.at(-1),"Home");
      if (compact) key(document.activeElement,"Enter");
      await selected(ids[0]);
      if (compact) get("picker").click();
      key(tabs[0],"ArrowDown");
      if (compact) key(document.activeElement," ");
      await selected(ids[1]);
      get(ids[1]).querySelector('[data-step="-1"]').click();
      await selected(ids[0]);
      get(ids[0]).querySelector('[data-step="1"]').click();
      await selected(ids[1]);
      async function historyStep(direction, id) {
        const changed = new Promise((resolve,reject)=>{
          const timer=setTimeout(()=>reject(Error("History "+direction)),3000);
          window.addEventListener("hashchange",()=>{clearTimeout(timer);resolve()},{once:true});
        });
        history[direction]();
        await changed;
        await selected(id);
      }
      await historyStep("back",ids[0]);
      await historyStep("forward",ids[1]);
      // Direct hash changes cover the same entry points as old study links.
      location.hash="stage2"; await paint();
      require(get("steele-limits").open && onScreen(get("stage2")),"Clinical bookmark");
      location.hash="mu-pair"; await paint();
      require(!get("mouse").hidden && onScreen(get("mu-pair")),"Map bookmark");
      location.hash="dx-tissue"; await paint();
      require(!get("steele-walls").hidden && onScreen(get("st-fields")),"Archived tissue bookmark");
      for (const a of document.querySelectorAll("header a")) {
        a.click(); await paint();
        require(location.hash===a.hash && onScreen(get(a.hash.slice(1))), "Navigation "+a.hash);
        report.navigation.push(a.hash);
      }
      get("overview").querySelector('a[href="#steele-limits"]').click(); await paint();
      require(onScreen(get("steele-limits")) && get("steele-limits").open, "Cross-finding links");
      get("steele-limits").open=false;
      report.tabs={count:ids.length,compact,keyboard:true,arrows:true,bookmarks:true,history:true};
      await showFinding("steele");
      const main=document.querySelector("main"), plot=get("st-gene-chart");
      const initial=plot.clientWidth;
      main.style.width="94%"; await paint(); await paint();
      require(plot.clientWidth<initial,"Resize not exercised");
      await checkPlot(plot);
      main.style.removeProperty("width"); await paint(); await paint();
      require(plot.clientWidth===initial,"Failed to restore width");
      await checkPlot(plot);
      report.tabs.resize=true;
      __STUDIES__
      await paint();
      width();
      const loaded=performance.getEntriesByType("resource").filter(e=>!e.name.startsWith("data:")&&!e.name.startsWith("blob:"));
      report.resourceRequests=loaded.length;
      require(!loaded.length,"Unexpected resources "+loaded.map(e=>e.name).join(","));
    } catch(e) {error(e+" "+e.stack)}
    window.dump("__MARKER__"+JSON.stringify(report)+"\n");
  });
})();
