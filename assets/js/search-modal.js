/* Zero-dependency Ctrl+K / "/" command-palette search over Jekyll-generated index. */
(() => {
  'use strict';

  const dialog = document.getElementById('cj-search-dialog');
  const trigger = document.getElementById('search-trigger');
  if (!dialog) return;

  const input = document.getElementById('cj-search-input');
  const resultsEl = document.getElementById('cj-search-results');
  const statusEl = dialog.querySelector('[data-search-status]');
  const clearBtn = dialog.querySelector('[data-search-clear]');
  const closeBtn = dialog.querySelector('[data-search-close]');
  const indexUrl = dialog.dataset.indexUrl;
  const baseurl = (dialog.dataset.baseurl || '').replace(/\/$/, '');

  let indexData = null;
  let indexPromise = null;
  let activeIndex = -1;
  let renderedItems = [];

  const shortcutEl = trigger?.querySelector('.header-search-kbd');
  if (shortcutEl) {
    const isMac = /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent);
    shortcutEl.textContent = isMac ? '⌘K' : 'Ctrl K';
  }

  const withBase = (path) => `${baseurl}${path}`;

  const quickLinks = [
    { group: '快捷入口', title: '机器人学习 ROADMAP', meta: '7 条研究路线 · 24 篇代表论文', url: withBase('/roadmap/') },
    { group: '快捷入口', title: '具身智能学习系列（5 篇）', meta: '模仿学习 → 抓取几何 → 接触控制 → 世界模型 → 离线 RL', url: withBase('/posts/embodied-imitation-learning/') },
    { group: '快捷入口', title: '交互项目与方法原型', meta: '5 个专题 · 7 个交互演示', url: withBase('/projects/') },
    { group: '快捷入口', title: '论文解读与专题综述', meta: '按领域筛选论文精读', url: withBase('/publications/') }
  ];

  const loadIndex = () => {
    if (indexData) return Promise.resolve(indexData);
    if (!indexPromise) {
      indexPromise = fetch(indexUrl, { credentials: 'same-origin' })
        .then((res) => {
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          return res.json();
        })
        .then((data) => {
          indexData = data;
          return data;
        })
        .catch((err) => {
          indexPromise = null;
          throw err;
        });
    }
    return indexPromise;
  };

  const escapeRegExp = (str) => str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

  const appendHighlighted = (parent, text, terms) => {
    if (!text) return;
    if (!terms.length) {
      parent.textContent = text;
      return;
    }
    const pattern = new RegExp(`(${terms.map(escapeRegExp).join('|')})`, 'ig');
    const parts = text.split(pattern);
    parts.forEach((part, idx) => {
      if (!part) return;
      if (idx % 2 === 1) {
        const mark = document.createElement('mark');
        mark.textContent = part;
        parent.append(mark);
      } else {
        parent.append(document.createTextNode(part));
      }
    });
  };

  const setActive = (nextIndex) => {
    if (!renderedItems.length) {
      activeIndex = -1;
      return;
    }
    activeIndex = (nextIndex + renderedItems.length) % renderedItems.length;
    renderedItems.forEach((el, idx) => {
      const selected = idx === activeIndex;
      el.classList.toggle('is-selected', selected);
      el.setAttribute('aria-selected', String(selected));
      if (selected) el.scrollIntoView({ block: 'nearest' });
    });
  };

  const renderGroups = (groups, terms, statusText) => {
    resultsEl.textContent = '';
    renderedItems = [];
    activeIndex = -1;

    if (!groups.length) {
      const empty = document.createElement('div');
      empty.className = 'cj-search-empty';
      const title = document.createElement('strong');
      title.textContent = '没有找到匹配的文章或章节';
      const hint = document.createElement('p');
      hint.textContent = '可以换用英文缩写（如 VLA、IBVS、DINOv2、MPC）或更短的关键词试试。';
      empty.append(title, hint);
      resultsEl.append(empty);
      statusEl.textContent = statusText || '0 条结果';
      return;
    }

    let itemCounter = 0;
    groups.forEach((group) => {
      if (!group.items.length) return;
      const section = document.createElement('section');
      section.className = 'cj-search-group';

      const heading = document.createElement('h3');
      heading.className = 'cj-search-group__title';
      heading.textContent = group.label;
      section.append(heading);

      group.items.forEach((item) => {
        const link = document.createElement('a');
        link.className = 'cj-search-item';
        link.href = item.url;
        link.role = 'option';
        link.setAttribute('aria-selected', 'false');
        if (item.external) {
          link.target = '_blank';
          link.rel = 'noopener noreferrer';
        }

        const top = document.createElement('div');
        top.className = 'cj-search-item__top';

        const titleEl = document.createElement('span');
        titleEl.className = 'cj-search-item__title';
        appendHighlighted(titleEl, item.title, terms);
        top.append(titleEl);

        if (item.badge) {
          const badgeEl = document.createElement('span');
          badgeEl.className = 'cj-search-item__badge';
          badgeEl.textContent = item.badge;
          top.append(badgeEl);
        }

        link.append(top);

        if (item.meta) {
          const metaEl = document.createElement('div');
          metaEl.className = 'cj-search-item__meta';
          appendHighlighted(metaEl, item.meta, terms);
          link.append(metaEl);
        }

        const currentIdx = itemCounter++;
        link.addEventListener('mouseenter', () => setActive(currentIdx));
        link.addEventListener('click', () => {
          closeModal();
        });

        renderedItems.push(link);
        section.append(link);
      });

      resultsEl.append(section);
    });

    if (renderedItems.length) setActive(0);
    statusEl.textContent = statusText;
  };

  const renderDefault = () => {
    const groups = [{ label: '快捷入口', items: quickLinks }];
    if (indexData?.posts?.length) {
      groups.push({
        label: '最近文章',
        items: indexData.posts.slice(0, 5).map((p) => ({
          title: p.title,
          badge: p.type,
          meta: `${p.date} · ${p.domain}`,
          url: p.url
        }))
      });
    }
    renderGroups(groups, [], `共索引 ${indexData?.posts?.length || 0} 篇文章`);
  };

  const search = (rawQuery) => {
    const trimmed = rawQuery.trim();
    clearBtn.hidden = !trimmed;
    if (!indexData) return;

    if (!trimmed) {
      renderDefault();
      return;
    }

    const terms = trimmed.toLowerCase().split(/\s+/).filter(Boolean);
    const matchesAll = (haystack) => terms.every((t) => haystack.includes(t));

    const postHits = [];
    const sectionHits = [];

    indexData.posts.forEach((post) => {
      const titleL = post.title.toLowerCase();
      const tagsL = (post.tags || []).join(' ').toLowerCase();
      const domainL = (post.domain || '').toLowerCase();
      const typeL = (post.type || '').toLowerCase();
      const descL = (post.description || '').toLowerCase();
      const sectionsTextL = (post.sections || []).map((s) => s.text).join(' ').toLowerCase();
      const combined = `${titleL} ${domainL} ${typeL} ${tagsL} ${descL} ${sectionsTextL}`;

      if (matchesAll(combined)) {
        let score = 0;
        terms.forEach((t) => {
          if (titleL.includes(t)) score += 12;
          if (tagsL.includes(t)) score += 7;
          if (domainL.includes(t) || typeL.includes(t)) score += 5;
          if (descL.includes(t)) score += 4;
          if (sectionsTextL.includes(t)) score += 2;
        });
        postHits.push({
          score,
          title: post.title,
          badge: post.type,
          meta: `${post.date} · ${post.domain}${post.description ? ` — ${post.description.slice(0, 72)}` : ''}`,
          url: post.url
        });
      }

      (post.sections || []).forEach((sec) => {
        const secL = sec.text.toLowerCase();
        if (matchesAll(`${secL} ${titleL} ${tagsL}`) && terms.some((t) => secL.includes(t))) {
          let score = sec.level === 2 ? 6 : 4;
          terms.forEach((t) => {
            if (secL.includes(t)) score += 8;
          });
          sectionHits.push({
            score,
            title: sec.text,
            badge: sec.level === 2 ? '章节' : '小节',
            meta: `${post.title}`,
            url: `${post.url}#${sec.id}`
          });
        }
      });
    });

    const resourceHits = [];
    (indexData.routes || []).forEach((route) => {
      const blob = `${route.title} ${route.subtitle} ${route.keywords}`.toLowerCase();
      if (matchesAll(blob)) {
        resourceHits.push({
          title: `ROADMAP · ${route.title}`,
          badge: '路线',
          meta: route.subtitle,
          url: route.url
        });
      }
    });
    (indexData.projects || []).forEach((proj) => {
      const blob = `${proj.title} ${proj.category} ${proj.subtitle} ${proj.keywords}`.toLowerCase();
      if (matchesAll(blob)) {
        resourceHits.push({
          title: proj.title,
          badge: '交互演示',
          meta: `${proj.category} — ${proj.subtitle}`,
          url: proj.url,
          external: true
        });
      }
    });

    postHits.sort((a, b) => b.score - a.score);
    sectionHits.sort((a, b) => b.score - a.score);

    const groups = [];
    if (postHits.length) groups.push({ label: `文章（${postHits.length}）`, items: postHits.slice(0, 8) });
    if (sectionHits.length) groups.push({ label: `正文章节（${sectionHits.length}）`, items: sectionHits.slice(0, 8) });
    if (resourceHits.length) groups.push({ label: `路线与演示（${resourceHits.length}）`, items: resourceHits.slice(0, 6) });

    const total = postHits.length + sectionHits.length + resourceHits.length;
    renderGroups(groups, terms, total ? `找到 ${total} 条匹配` : '0 条结果');
  };

  const openModal = async () => {
    if (dialog.open) return;
    if (typeof dialog.showModal === 'function') dialog.showModal();
    else dialog.setAttribute('open', '');
    document.body.classList.add('cj-search-open');
    input.focus();
    input.select();

    if (!indexData) {
      statusEl.textContent = '正在加载索引...';
      try {
        await loadIndex();
      } catch {
        statusEl.textContent = '索引加载失败，请稍后重试';
        return;
      }
    }
    search(input.value);
  };

  const closeModal = () => {
    if (!dialog.open) return;
    if (typeof dialog.close === 'function') dialog.close();
    else dialog.removeAttribute('open');
    document.body.classList.remove('cj-search-open');
  };

  if (trigger) {
    // Capture at document level so Chirpy's legacy #search-trigger handler never runs.
    document.addEventListener(
      'click',
      (event) => {
        if (!(event.target instanceof Element)) return;
        if (!event.target.closest('#search-trigger')) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        openModal();
      },
      true
    );
    trigger.addEventListener('pointerenter', () => {
      loadIndex().catch(() => {});
    }, { once: true });
  }

  clearBtn.addEventListener('click', () => {
    input.value = '';
    search('');
    input.focus();
  });

  closeBtn.addEventListener('click', closeModal);

  dialog.addEventListener('click', (event) => {
    if (event.target === dialog) closeModal();
  });

  dialog.addEventListener('close', () => {
    document.body.classList.remove('cj-search-open');
  });

  input.addEventListener('input', () => search(input.value));

  input.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      event.preventDefault();
      closeModal();
    } else if (event.key === 'ArrowDown') {
      event.preventDefault();
      setActive(activeIndex + 1);
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      setActive(activeIndex - 1);
    } else if (event.key === 'Enter' && activeIndex >= 0 && renderedItems[activeIndex]) {
      event.preventDefault();
      renderedItems[activeIndex].click();
    }
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && dialog.open) {
      event.preventDefault();
      closeModal();
      return;
    }

    const key = event.key.toLowerCase();
    if ((event.ctrlKey || event.metaKey) && key === 'k') {
      event.preventDefault();
      if (dialog.open) closeModal();
      else openModal();
      return;
    }

    if (event.key === '/' && !event.ctrlKey && !event.metaKey && !event.altKey && !dialog.open) {
      const target = event.target;
      const editable =
        target instanceof HTMLElement &&
        (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable);
      if (!editable) {
        event.preventDefault();
        openModal();
      }
    }
  });
})();
