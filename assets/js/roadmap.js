(() => {
  const roadmap = document.querySelector('[data-roadmap]');
  if (!roadmap) return;

  const tracks = Array.from(roadmap.querySelectorAll('[data-roadmap-track]'));
  const buttons = Array.from(roadmap.querySelectorAll('[data-roadmap-route]'));
  const notedToggle = roadmap.querySelector('[data-roadmap-noted-only]');
  const status = roadmap.querySelector('[data-roadmap-status]');
  const controls = roadmap.querySelector('[data-roadmap-controls]');

  let currentRoute = 'all';
  let notedOnly = false;

  const render = () => {
    const selected = tracks.find((track) => track.dataset.roadmapTrack === currentRoute);
    const activeRoute = selected ? currentRoute : 'all';
    let paperCount = 0;
    let routeCount = 0;

    tracks.forEach((track) => {
      const papers = Array.from(track.querySelectorAll('[data-roadmap-paper]'));
      let visibleInTrack = 0;

      papers.forEach((paper) => {
        const hidePaper = notedOnly && paper.dataset.roadmapNoted !== 'true';
        paper.hidden = hidePaper;
        if (!hidePaper) visibleInTrack += 1;
      });

      const emptyHint = track.querySelector('[data-roadmap-track-empty]');
      const stepsList = track.querySelector('.roadmap-steps');

      if (activeRoute !== 'all') {
        track.hidden = track !== selected;
      } else {
        track.hidden = notedOnly && visibleInTrack === 0;
      }

      if (emptyHint) emptyHint.hidden = !(notedOnly && !track.hidden && visibleInTrack === 0);
      if (stepsList) {
        stepsList.classList.toggle('is-filtered', notedOnly);
        stepsList.hidden = notedOnly && visibleInTrack === 0;
      }

      if (!track.hidden) {
        routeCount += 1;
        paperCount += visibleInTrack;
      }
    });

    buttons.forEach((button) => {
      button.setAttribute('aria-pressed', String(button.dataset.roadmapRoute === activeRoute));
    });

    if (notedToggle) {
      notedToggle.setAttribute('aria-pressed', String(notedOnly));
      notedToggle.classList.toggle('is-active', notedOnly);
    }

    if (selected) {
      status.textContent = notedOnly
        ? `${selected.dataset.routeLabel} · ${paperCount} 篇站内精读`
        : `${selected.dataset.routeLabel} · ${paperCount} 篇论文`;
    } else {
      status.textContent = notedOnly
        ? `${routeCount} 条路线 · ${paperCount} 篇站内精读`
        : `${routeCount} 条路线 · ${paperCount} 篇论文`;
    }
  };

  const showRoute = (requestedRoute) => {
    currentRoute = requestedRoute || 'all';
    render();
  };

  buttons.forEach((button) => {
    button.addEventListener('click', () => {
      const route = button.dataset.roadmapRoute;
      const fragment = route === 'all' ? '' : `#${route}`;
      if (location.hash !== fragment) {
        history.pushState(null, '', `${location.pathname}${location.search}${fragment}`);
      }
      showRoute(route);
    });
  });

  if (notedToggle) {
    notedToggle.addEventListener('click', () => {
      notedOnly = !notedOnly;
      render();
    });
    notedToggle.hidden = false;
  }

  const restoreRoute = () => showRoute(location.hash.slice(1));
  window.addEventListener('popstate', restoreRoute);
  window.addEventListener('hashchange', restoreRoute);
  restoreRoute();
  controls.hidden = false;
})();
