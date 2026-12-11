"use strict";
// Emerge-Harness (Skill4Harness) — Editorial Interactive Renderer
(() => {
  const c = window.PAPER_CONTENT;
  if (!c) return;
  const $ = id => document.getElementById(id);
  const esc = text => String(text ?? "").replace(/[&<>"']/g, x => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[x]));
  const fmt = text => esc(text)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/__(.+?)__/g, '<span class="metric-second">$1</span>')
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/π₀\.₅/g, 'π<sub>0.5</sub>')
    .replace(/π₀/g, 'π<sub>0</sub>');
  const paragraphs = text => String(text ?? "").split(/\n\s*\n/).filter(Boolean).map(p => `<p>${fmt(p)}</p>`).join("");
  const url = (value, local = true) => {
    const text = String(value || "").trim();
    if (!text) return "";
    if (local && !/^[a-z][a-z\d+.-]*:/i.test(text) && !text.startsWith("//")) return text;
    try { const u = new URL(text); return ["https:", "http:"].includes(u.protocol) ? u.href : ""; } catch { return ""; }
  };
  const setText = (id, value) => { if ($(id)) $(id).textContent = value || ""; };

  let statusTimer;
  function status(message) {
    clearTimeout(statusTimer);
    setText("status-message", message);
    $("status-message").classList.add("visible");
    statusTimer = setTimeout(() => $("status-message").classList.remove("visible"), 3200);
  }

  function figureHtml(item) {
    const src = url(item?.src);
    if (!src) return "";
    const maxW = item.maxWidth ? ` style="max-width:${esc(item.maxWidth)}"` : "";
    const capPlain = String(item.caption || item.alt || "").replace(/\*\*/g, "").replace(/__/g, "").replace(/`/g, "");
    return `<figure class="paper-figure reveal"><button type="button" class="figure-media" data-zoom-src="${esc(src)}" data-zoom-cap="${esc(capPlain)}" aria-label="Enlarge figure"><img src="${esc(src)}" alt="${esc(item.alt || "")}" loading="lazy"${maxW} /></button>${item.caption ? `<figcaption>${fmt(item.caption)}</figcaption>` : ""}</figure>`;
  }

  function renderFigures(id, figOrList) {
    const el = $(id);
    if (!el) return false;
    const list = Array.isArray(figOrList) ? figOrList : (figOrList ? [figOrList] : []);
    const html = list.map(figureHtml).filter(Boolean).join("");
    if (!html) { el.replaceChildren(); return false; }
    el.innerHTML = html;
    return true;
  }

  function tableInnerHtml(b) {
    if (!b || !b.headers?.length) return "";
    const compact = b.headers.length <= 5 ? " compact-table" : "";
    return `<div class="table-wrap" role="region" aria-label="${esc(b.name || "Results table")}" tabindex="0"><table class="results-table${compact}"><caption class="sr-only">${esc(b.name || "Results")}</caption><thead><tr>${b.headers.map(h => `<th scope="col">${esc(h)}</th>`).join("")}</tr></thead><tbody>${b.rows.map(r => `<tr${r.highlight ? ' class="highlight-row"' : ""}><th scope="row">${fmt(r.name)}</th>${r.values.map(v => `<td>${fmt(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>${b.note ? `<p class="table-caption">${fmt(b.note)}</p>` : ""}`;
  }

  function tableBlockHtml(b, idxAttr = "") {
    if (!b || !b.headers?.length) return "";
    return `<div class="table-block reveal"${idxAttr}>${b.name ? `<h3 class="table-block-title">${esc(b.name)}</h3>` : ""}${tableInnerHtml(b)}</div>`;
  }

  /* ---------- Hero ---------- */
  const p = c.project;
  document.title = `${p.name.replace(/:$/, "")} — ${p.subtitle}`;
  document.querySelector('meta[name="description"]').content = p.description;
  document.querySelector('meta[property="og:title"]').content = document.title;
  document.querySelector('meta[property="og:description"]').content = p.description;

  const nameRaw = String(p.name || "").trim();
  const displayTitle = p.subtitle ? nameRaw.replace(/:$/, "") : nameRaw;
  const titleParts = displayTitle.match(/^([^-:]+)(-)(.+?)(:?)$/);
  if (titleParts) {
    $("project-name").innerHTML = `<span class="title-lead">${esc(titleParts[1])}</span><span class="title-sep">${esc(titleParts[2])}</span><span class="title-main">${esc(titleParts[3])}</span>${titleParts[4] ? `<span class="title-colon">${esc(titleParts[4])}</span>` : ""}`;
  } else {
    setText("project-name", displayTitle);
  }
  setText("project-subtitle", p.subtitle);
  setText("project-venue", p.venue); $("project-venue").hidden = !p.venue;
  setText("author-note", p.authorNote); $("author-note").hidden = !p.authorNote;
  setText("draft-note", p.draftNote); $("draft-note").hidden = !p.draftNote;

  if (url(p.logo)) {
    $("project-logo").hidden = false;
    $("project-logo").innerHTML = `<img src="${esc(url(p.logo))}" alt="${esc(displayTitle)} logo" />`;
    if ($("nav-logo")) $("nav-logo").src = url(p.logo);
  }

  $("authors").innerHTML = p.authors.map((a, i) => {
    const nameHtml = url(a.url, false) ? `<a href="${esc(url(a.url, false))}" target="_blank" rel="noopener noreferrer">${esc(a.name)}</a>` : esc(a.name);
    const supHtml = a.affiliation || a.mark ? `<sup>${esc(a.affiliation || "")}${esc(a.mark || "")}</sup>` : "";
    const comma = i < p.authors.length - 1 ? "," : "";
    return `<span class="author">${nameHtml}${supHtml}${comma}</span>${a.lineBreak ? "<br />" : ""}`;
  }).join(" ");
  $("authors").hidden = !p.authors.length;

  $("affiliations").innerHTML = p.affiliations.map((a, i) => `<span class="affiliation">${p.affiliations.length > 1 ? `<sup>${i + 1}</sup>` : ""}${esc(a)}</span>`).join("");
  $("affiliations").hidden = !p.affiliations.length;

  const validLogos = (p.institutionLogos || []).filter(x => url(x.src));
  if (validLogos.length) {
    $("institution-logos").hidden = false;
    $("institution-logos").innerHTML = validLogos.map(x => {
      const style = x.height ? ` style="height:${esc(x.height)}"` : "";
      const img = `<img src="${esc(url(x.src))}" alt="${esc(x.alt || "")}"${style} />`;
      return url(x.url, false) ? `<a href="${esc(url(x.url, false))}" target="_blank" rel="noopener noreferrer">${img}</a>` : img;
    }).join("");
  }

  const resources = [
    ["paper", "Paper", "fa-file-pdf-o"],
    ["model", "Model", "fa-cubes"],
    ["code", "Code", "fa-github"],
    ["lab", "THU IC Lab", "fa-university"]
  ];
  $("resource-links").innerHTML = resources.map(([key, label, icon], i) => {
    const href = url(c.links[key] || (key === "lab" ? c.links.data : ""));
    const className = `button${i === 0 ? " special" : ""}`;
    const inner = `<span class="fa ${icon}" aria-hidden="true"></span>${label}`;
    return href ? `<a class="${className}" href="${esc(href)}" target="_blank" rel="noopener noreferrer">${inner}</a>` : `<button type="button" class="${className}" data-resource="${key}">${inner}</button>`;
  }).join("");
  $("resource-links").addEventListener("click", event => {
    const button = event.target.closest("[data-resource]");
    if (button) status(`${resources.find(r => r[0] === button.dataset.resource)[1]} link will be available soon.`);
  });

  /* ---------- Video Demonstrations + Interactive Filter Tabs ---------- */
  function videoCard(item, className, idx = 0) {
    const src = url(item.src), poster = url(item.poster);
    const badge = item.speed ? `<span class="video-speed-badge" aria-label="Playback speed ${esc(item.speed)}">${esc(item.speed)}</span>` : "";
    const media = src
      ? `<div class="video-frame"><video controls autoplay muted loop playsinline preload="metadata" aria-label="${esc(item.title)}"${poster ? ` poster="${esc(poster)}"` : ""}><source src="${esc(src)}" type="video/mp4" /></video>${badge}</div>`
      : `<div class="media-placeholder" role="img" aria-label="Video placeholder">${poster ? `<img src="${esc(poster)}" alt="${esc(item.title)}" />` : `<span>${esc(item.placeholder || "Video coming soon")}</span>`}</div>`;
    return `<figure class="${className} reveal" style="--d:${(idx * 0.08).toFixed(2)}s">${media}</figure>`;
  }

  const activeGroups = c.demos.groups.filter(g => c.demos.items.some(i => i.category === g.category));
  const shortCatLabel = cat => ({ "Real-world": "Real Robot", "RoboDojo": "RoboDojo", "LIBERO-Plus": "LIBERO-Plus" }[cat] || cat);

  if ($("demo-tabs") && activeGroups.length > 1) {
    const tabItems = [{ id: "all", label: "All" }, ...activeGroups.map(g => ({ id: g.category, label: shortCatLabel(g.category) }))];
    $("demo-tabs").innerHTML = tabItems.map((t, i) => `<button type="button" class="tab-btn" role="tab" aria-selected="${i === 0}" data-demo-tab="${esc(t.id)}">${esc(t.label)}</button>`).join("");
    $("demo-tabs").addEventListener("click", e => {
      const btn = e.target.closest("[data-demo-tab]");
      if (!btn) return;
      const sel = btn.dataset.demoTab;
      $("demo-tabs").querySelectorAll(".tab-btn").forEach(b => b.setAttribute("aria-selected", String(b === btn)));
      $("demonstrations").querySelectorAll(".demo-section").forEach(sec => {
        const show = sel === "all" || sec.dataset.cat === sel;
        sec.hidden = !show;
        if (show) {
          sec.classList.remove("tab-swap"); void sec.offsetWidth; sec.classList.add("tab-swap");
          sec.querySelectorAll(".reveal").forEach(el => el.classList.add("in"));
        }
        sec.querySelectorAll("video").forEach(v => {
          if (!show) v.pause();
          else if (v.autoplay && !document.hidden) v.play().catch(() => {});
        });
      });
    });
  }

  $("demonstrations").innerHTML = activeGroups.map(group => {
    const items = c.demos.items.filter(i => i.category === group.category);
    let media, cls;
    if (group.layout === "two-col" || (group.layout === "hero" && items.length === 2 && !items.some(i => i.pair))) {
      media = items.map((i, idx) => videoCard(i, "demo-two-item", idx)).join("");
      cls = "demo-two-col";
    } else if (group.layout === "hero") {
      media = items.map((i, idx) => videoCard(i, "hero-clip", idx)).join("");
      cls = "hero-clips";
    } else {
      media = items.map((i, idx) => videoCard(i, "robodojo-clip", idx)).join("");
      cls = "robodojo-video-grid";
    }
    const aspectCls = group.aspect === "square" ? " is-square" : (group.aspect === "4x3" ? " is-4x3" : "");
    return `<div class="demo-section reveal${aspectCls}" data-cat="${esc(group.category)}" aria-label="${esc(group.title)}"><h3 class="video-section-title">${esc(group.title)}</h3><div class="${cls}">${media}</div></div>`;
  }).join("");

  const videos = [...document.querySelectorAll("video")];
  videos.forEach(v => {
    v.muted = true;
    v.addEventListener("volumechange", () => { if (!v.muted) v.muted = true; });
    v.addEventListener("error", () => status("A video could not be loaded. Please check its file path."));
  });
  if ("IntersectionObserver" in window) {
    const vidObs = new IntersectionObserver(entries => {
      entries.forEach(({target, isIntersecting}) => {
        if (isIntersecting && target.autoplay && !document.hidden && !target.closest("[hidden]")) target.play().catch(() => {});
        else target.pause();
      });
    }, {threshold: 0.15});
    videos.forEach(v => vidObs.observe(v));
  }
  document.addEventListener("visibilitychange", () => { if (document.hidden) videos.forEach(v => v.pause()); });

  /* ---------- Teaser & Abstract ---------- */
  const hasTeaser = renderFigures("overview-figure", c.overview.figures || c.overview.figure);
  if ($("teaser-section")) $("teaser-section").hidden = !hasTeaser;
  $("abstract-copy").innerHTML = paragraphs(c.overview.abstract);
  $("contributions").innerHTML = c.overview.contributions.map(x => `<li><strong>${esc(x.title)}</strong>${fmt(x.text)}</li>`).join("");

  function splitFigureCardHtml(f, delay = 0) {
    if (!f || !url(f.src)) return "";
    const capRaw = String(f.caption || "");
    const m = capRaw.match(/^\*\*(.+?)\.?\*\*\s*(.*)$/);
    const title = f.title || (m ? m[1] : "");
    const sub = f.subtitle || (m ? m[2] : capRaw);
    const capPlain = `${title}${title && sub ? ". " : ""}${sub}`.replace(/\*\*/g, "").replace(/__/g, "").replace(/`/g, "");
    const dAttr = delay ? ` style="--d:${delay.toFixed(2)}s"` : "";
    return `<div class="split-fig-card reveal"${dAttr}>${title ? `<h3 class="chart-title">${esc(title)}</h3>` : ""}${sub ? `<p class="chart-sub">${fmt(sub)}</p>` : ""}<button type="button" class="split-fig-btn" data-zoom-src="${esc(url(f.src))}" data-zoom-cap="${esc(capPlain)}" aria-label="Enlarge figure"><img src="${esc(url(f.src))}" alt="${esc(f.alt || title)}" loading="lazy" /></button></div>`;
  }

  /* ---------- Method (Main Figure + Architectural 3-Col Grid + Side-by-Side Subfigures) ---------- */
  $("method-intro").innerHTML = paragraphs(c.method.intro);
  renderFigures("method-figure", c.method.figures || c.method.figure);
  const methodCols = (c.method.details || []).map((x, idx) => {
    const cleanTitle = String(x.title || "").replace(/^\d+\.\s*/, "");
    return `<div class="method-col reveal" style="--d:${(idx * 0.06).toFixed(2)}s"><div class="method-num">STAGE 0${idx + 1}</div><h4>${esc(cleanTitle)}</h4>${paragraphs(x.text)}</div>`;
  }).join("");
  const methodSubFigs = (c.method.details || [])
    .flatMap(x => Array.isArray(x.figures) ? x.figures : (x.figure ? [x.figure] : []))
    .map((f, idx) => splitFigureCardHtml(f, idx * 0.08)).filter(Boolean).join("");
  $("method-details").innerHTML = `<div class="method-columns">${methodCols}</div>${methodSubFigs ? `<div class="method-subfigures">${methodSubFigs}</div>` : ""}`;

  /* ---------- Results + Interactive Benchmark Switcher ---------- */
  $("results-intro").innerHTML = paragraphs(c.results.intro);
  renderFigures("results-figure", c.results.figures || c.results.figure);
  const benchmarks = c.results.benchmarks || [];
  $("benchmark-tables").innerHTML = benchmarks.map((b, i) => tableBlockHtml(b, ` data-bench-idx="${i}"`)).join("");

  if ($("result-tabs") && benchmarks.length > 1) {
    const shortBenchName = name => {
      if (/libero/i.test(name)) return "LIBERO-Plus";
      if (/robodojo/i.test(name)) return "RoboDojo";
      if (/efficiency|api/i.test(name)) return "Efficiency";
      return name.split(" ")[0];
    };
    const rTabs = [{ id: "all", label: "All" }, ...benchmarks.map((b, i) => ({ id: String(i), label: shortBenchName(b.name) }))];
    $("result-tabs").innerHTML = rTabs.map((t, i) => `<button type="button" class="tab-btn" role="tab" aria-selected="${i === 0}" data-bench-tab="${esc(t.id)}">${esc(t.label)}</button>`).join("");
    $("result-tabs").addEventListener("click", e => {
      const btn = e.target.closest("[data-bench-tab]");
      if (!btn) return;
      const sel = btn.dataset.benchTab;
      $("result-tabs").querySelectorAll(".tab-btn").forEach(b => b.setAttribute("aria-selected", String(b === btn)));
      $("benchmark-tables").querySelectorAll(".table-block").forEach(blk => {
        const show = sel === "all" || blk.dataset.benchIdx === sel;
        blk.hidden = !show;
        if (show) {
          blk.classList.add("in");
          blk.classList.remove("tab-swap"); void blk.offsetWidth; blk.classList.add("tab-swap");
        }
      });
    });
  }

  /* ---------- Real-Robot Deployment ---------- */
  function barChartHtml(chart) {
    if (!chart || !chart.groups?.length) return "";
    const groupsHtml = chart.groups.map(g => {
      const rows = (g.bars || []).map((b, idx) => {
        const badge = b.badge ? `<span class="bar-badge">${esc(b.badge)}</span>` : "";
        const meta = b.meta ? `<span class="bar-meta">${esc(b.meta)}</span>` : "";
        return `<div class="bar-row"><div class="bar-head"><span class="bar-label">${fmt(b.label)}${meta}</span><span class="bar-val">${esc(b.value)}%${badge}</span></div><div class="bar-track"><span class="bar-fill tone-${esc(b.tone || "teal")}" style="--w:${Number(b.value)}%;--bd:${(idx * 0.08).toFixed(2)}s"></span></div></div>`;
      }).join("");
      return `<div class="chart-group"><p class="chart-group-title">${esc(g.heading)}</p>${rows}</div>`;
    }).join("");
    return `<div class="chart-card reveal" style="--d:.08s"><h3 class="chart-title">${esc(chart.title || "")}</h3>${chart.subtitle ? `<p class="chart-sub">${fmt(chart.subtitle)}</p>` : ""}${groupsHtml}</div>`;
  }

  $("deployment-copy").innerHTML = paragraphs(c.deployment.text);
  renderFigures("deployment-figure", c.deployment.figures || c.deployment.figure);
  if (c.deployment.splitSection) {
    const s = c.deployment.splitSection;
    const left = splitFigureCardHtml(s.figure, 0);
    const right = s.chart ? barChartHtml(s.chart) : "";
    $("deployment-figure").insertAdjacentHTML("beforeend", `<div class="deploy-split">${left}${right}</div>`);
  }
  if (c.deployment.tables?.length) {
    $("deployment-figure").insertAdjacentHTML("beforeend", c.deployment.tables.map(t => tableBlockHtml(t)).join(""));
  }

  /* ---------- Analysis ---------- */
  $("analysis-copy").innerHTML = (c.analysis || []).map(x => {
    const figs = (Array.isArray(x.figures) ? x.figures : (x.figure ? [x.figure] : [])).map(figureHtml).join("");
    const tbl = x.table ? tableInnerHtml(x.table) : "";
    return `<div class="table-block reveal"><h3 class="table-block-title">${esc(x.title)}</h3><div class="table-block-copy">${paragraphs(x.text)}</div>${figs}${tbl}</div>`;
  }).join("");

  /* ---------- Conclusion, BibTeX & Footer ---------- */
  $("conclusion-copy").innerHTML = paragraphs(c.conclusion);
  const bibText = String(c.citation?.bibtex || "").trim();
  const bibSec = $("citation");
  const bibNav = document.querySelector('#nav-links a[href="#citation"]');
  if (bibSec) bibSec.hidden = !bibText;
  if (bibNav) bibNav.hidden = !bibText;
  if (bibText) setText("bibtex", bibText);
  setText("footer-note", c.footer);

  $("copy-bib").addEventListener("click", async () => {
    let copied = false;
    if (navigator.clipboard && window.isSecureContext) {
      try { await navigator.clipboard.writeText(c.citation.bibtex); copied = true; } catch {}
    }
    if (!copied) {
      const field = document.createElement("textarea");
      field.value = c.citation.bibtex; field.style.cssText = "position:fixed;left:-9999px;top:-9999px";
      document.body.append(field); field.select();
      try { copied = document.execCommand("copy"); } catch {}
      field.remove();
    }
    status(copied ? "BibTeX copied to clipboard." : "Press Ctrl+C to copy the BibTeX.");
  });
  $("download-bib").addEventListener("click", () => {
    const blobURL = URL.createObjectURL(new Blob([c.citation.bibtex + "\n"], {type: "text/plain;charset=utf-8"}));
    const link = document.createElement("a"); link.href = blobURL; link.download = "emerge-harness.bib";
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(blobURL), 5000);
  });

  /* ---------- Lightbox ---------- */
  const lb = $("lightbox"), lbImg = $("lightbox-img"), lbCap = $("lightbox-cap");
  function closeLightbox() { lb.hidden = true; lbImg.src = ""; document.body.style.overflow = ""; }
  document.addEventListener("click", e => {
    const btn = e.target.closest("[data-zoom-src]");
    if (!btn) return;
    lbImg.src = btn.dataset.zoomSrc;
    lbImg.alt = btn.dataset.zoomCap || "";
    lbCap.textContent = btn.dataset.zoomCap || "";
    lb.hidden = false;
    document.body.style.overflow = "hidden";
  });
  lb.addEventListener("click", closeLightbox);
  $("lightbox-close").addEventListener("click", closeLightbox);
  document.addEventListener("keydown", e => { if (e.key === "Escape" && !lb.hidden) closeLightbox(); });

  /* ---------- Scroll Progress, Sticky Header, Count-up, Active Nav & Reveal ---------- */
  const header = $("site-header"), scrollBar = $("scroll-bar");
  const onScroll = () => {
    const y = window.scrollY || document.documentElement.scrollTop;
    if (header) header.classList.toggle("scrolled", y > 20);
    const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    if (scrollBar) scrollBar.style.transform = `scaleX(${Math.min(1, y / maxScroll)})`;
  };
  window.addEventListener("scroll", onScroll, {passive: true});
  onScroll();

  if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    document.querySelectorAll("[data-count]").forEach(el => {
      const target = parseFloat(el.dataset.count);
      const dec = parseInt(el.dataset.decimals || "0", 10);
      const prefix = el.dataset.prefix || "";
      const dur = 1100;
      const t0 = performance.now() + 350;
      const step = now => {
        const prog = Math.min(1, Math.max(0, (now - t0) / dur));
        const eased = 1 - Math.pow(1 - prog, 3);
        el.textContent = prefix + (target * eased).toFixed(dec);
        if (prog < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
  }

  const navLinks = [...document.querySelectorAll(".nav-links a[href^='#']")];
  const sections = navLinks.map(a => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  if ("IntersectionObserver" in window) {
    const revObs = new IntersectionObserver(entries => {
      entries.forEach(entry => {
        if (entry.isIntersecting) { entry.target.classList.add("in"); revObs.unobserve(entry.target); }
      });
    }, {threshold: 0.08, rootMargin: "0px 0px -65px 0px"});
    document.querySelectorAll(".reveal").forEach(el => revObs.observe(el));

    const navObs = new IntersectionObserver(entries => {
      const visible = entries.filter(e => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
      if (visible.length) {
        const id = "#" + visible[0].target.id;
        navLinks.forEach(a => a.classList.toggle("is-active", a.getAttribute("href") === id));
      }
    }, {rootMargin: "-18% 0px -65% 0px", threshold: [0, 0.15]});
    sections.forEach(s => navObs.observe(s));
  } else {
    document.querySelectorAll(".reveal").forEach(el => el.classList.add("in"));
  }
})();
