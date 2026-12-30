/* Route both finding links and existing field, figure and methods bookmarks. */
(() => {
  "use strict";
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  const panels = tabs.map(t => document.getElementById(t.getAttribute("aria-controls")));
  const menu = document.querySelector(".index");
  const picker = document.getElementById("picker");
  const selection = document.getElementById("selection");
  const compact = matchMedia("(max-width: 940px)");
  const originalTitle = document.title;
  // Bookmarks in the original study guides predate the combined edition.
  const bookmarks = new Map(Object.entries({
    vascular:"steele", biology:"steele-walls", "dx-tissue":"st-fields",
    "dx-family":"st-anatomy", "dx-context":"st-anatomy", "dx-order":"st-anatomy",
    yummer:"mouse", "mu-title":"mouse", pv:"mouse-biology", gt:"mouse-rna"
  }));
  let current = -1;

  function expand(open) {
    picker.setAttribute("aria-expanded", String(open));
    menu.classList.toggle("expanded", open);
  }

  function route(hash, focus = false) {
    const key = hash.slice(1);
    const target = document.getElementById(bookmarks.get(key) || key);
    const owner = target?.closest('[role="tabpanel"]');
    const index = owner ? panels.indexOf(owner) : (hash ? Math.max(0, current) : 0);
    if (index !== current) {
      current = index;
      panels.forEach((panel, n) => {
        panel.hidden = n !== index;
        tabs[n].tabIndex = n === index ? 0 : -1;
        tabs[n].setAttribute("aria-selected", String(n === index));
      });
      const label = tabs[index].lastChild.textContent;
      selection.textContent = tabs[index].firstChild.textContent + "  " + label;
      document.title = label + " · " + originalTitle;
      for (const el of panels[index].querySelectorAll(".plot")) Charts.draw(el);
    }
    expand(false);
    if (target && target !== owner && target !== document.body) {
      for (let p = target; p; p = p.parentElement) {
        if (p.tagName === "DETAILS") p.open = true;
      }
      target.scrollIntoView({block:"start"});
      if (focus) {
        const dest = target.tagName === "DETAILS" ? target.querySelector("summary") : target;
        if (!dest.hasAttribute("tabindex") && dest.tabIndex < 0) dest.tabIndex = -1;
        dest.focus({preventScroll:true});
      }
    } else {
      scrollTo(0, 0);
      if (focus) (compact.matches ? picker : tabs[current]).focus({preventScroll:true});
      if (!compact.matches) {
        // Keep the active item visible in short landscape windows.
        const list = tabs[current].closest('[role="tablist"]');
        const box = list.getBoundingClientRect(), tab = tabs[current].getBoundingClientRect();
        if (tab.top < box.top) list.scrollTop += tab.top - box.top;
        if (tab.bottom > box.bottom) list.scrollTop += tab.bottom - box.bottom;
      }
    }
  }

  function visit(hash) {
    if (location.hash !== hash) history.pushState(null, "", hash);
    route(hash, true);
  }

  function step(delta) {
    visit(tabs[(current + delta + tabs.length) % tabs.length].hash);
  }

  document.addEventListener("click", e => {
    if (!menu.contains(e.target)) expand(false);
    const link = e.target.closest('a[href^="#"]');
    if (link && !e.ctrlKey && !e.metaKey && !e.shiftKey && !e.altKey && !e.button) {
      e.preventDefault();
      visit(link.hash);
    }
    const button = e.target.closest("[data-step]");
    if (button) step(Number(button.dataset.step));
  });
  picker.addEventListener("click", () => {
    const open = !menu.classList.contains("expanded");
    expand(open);
    if (open) tabs[current].focus();
  });
  menu.addEventListener("keydown", event => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const key = event.key;
    if (key === "Escape") {
      if (compact.matches) {expand(false); picker.focus()}
      return;
    }
    if (event.target === picker) return;
    const focused = tabs.indexOf(event.target);
    if (focused === -1) return;
    let next;
    if (key === "Home") next = 0;
    else if (key === "End") next = tabs.length - 1;
    else if (key === "ArrowUp" || key === "ArrowLeft") next = (focused + tabs.length - 1) % tabs.length;
    else if (key === "ArrowDown" || key === "ArrowRight") next = (focused + 1) % tabs.length;
    else if (key === " " || key === "Enter") next = focused;
    else return;
    event.preventDefault();
    // In the compact menu, let people browse choices before closing it.
    if (compact.matches && key !== " " && key !== "Enter") tabs[next].focus();
    else visit(tabs[next].hash);
  });
  menu.addEventListener("focusout", event => {
    if (event.relatedTarget && !menu.contains(event.relatedTarget)) expand(false);
  });
  compact.addEventListener("change", () => expand(false));
  history.scrollRestoration = "manual";
  window.addEventListener("hashchange", () => route(location.hash));
  document.documentElement.classList.add("interactive");
  route(location.hash);
})();
