(() => {
  const root = document.documentElement;
  if (root.hasAttribute('data-sericult-intro')) return;
  root.dataset.sericultIntro = 'playing';

  const screen = document.createElement('dialog');
  screen.className = 'silk-loader';
  screen.setAttribute('aria-labelledby', 'silk-loader-name');
  screen.innerHTML = __LOADING_MARKUP__;
  document.body.append(screen);
  screen.showModal();

  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const moth = screen.querySelector('.silk-moth');
  const flyer = screen.querySelector('.silk-flyer');
  const particles = [...screen.querySelectorAll('.silk-flight-trail circle')];
  const status = screen.querySelector('[role="status"]');
  const layers = {
    front: screen.querySelector('[data-silk-layer="front"]'),
    rear: screen.querySelector('[data-silk-layer="rear"]'),
  };

  // Moving the flyer and its trail between these layers lets the solid shell occlude both.
  const flightTempo = 1.18;
  const routes = {
    emerge: ['silk-emerge', 380, 'front'],
    outer: ['silk-outer', 860, 'front'],
    rear: ['silk-rear', 510, 'rear'],
    inner: ['silk-inner', 820, 'front'],
    return: ['silk-return', 900, 'rear'],
    land: ['silk-land', 670, 'front'],
    shortLand: ['silk-land-from-hatch', 580, 'front'],
  };
  const flight = Object.fromEntries(Object.entries(routes).map(([name, [id, duration, layer]]) => {
    const path = screen.querySelector('#' + id);
    return [name, {path, duration: duration * flightTempo, layer, length: path.getTotalLength()}];
  }));

  let phase = 'hatch';
  let phaseStart = performance.now();
  let repeat = false;
  let frame;
  let ready = false;
  let finished = false;
  let sawScriptRun = false;

  function close() {
    cancelAnimationFrame(frame);
    observer.disconnect();
    reducedMotion.removeEventListener('change', motionChanged);
    screen.remove();
    root.dataset.sericultIntro = 'complete';
  }

  function finish(immediate = false) {
    if (finished) return;
    finished = true;
    if (immediate) {
      close();
      return;
    }
    screen.dataset.phase = 'complete';
    setTimeout(close, 340);
  }

  function checkReadiness() {
    const app = document.querySelector('[data-testid="stApp"]');
    const state = app?.dataset.testScriptState;
    sawScriptRun ||= state === 'running' || state === 'rerunRequested';
    if (document.querySelector('[data-sericult-startup="error"], [data-testid="stException"]')
        || state === 'compilationError' || app?.dataset.testConnectionState === 'DISCONNECTED_FOREVER') {
      finish(true);
      return;
    }
    ready ||= Boolean(document.querySelector('[data-sericult-startup="ready"]'))
      || (sawScriptRun && state === 'notRunning');
    if (ready && reducedMotion.matches) finish(true);
  }

  const observer = new MutationObserver(checkReadiness);
  observer.observe(document.body, {
    childList: true, subtree: true, attributes: true,
    attributeFilter: ['data-test-script-state', 'data-test-connection-state', 'data-sericult-startup'],
  });
  screen.addEventListener('cancel', event => {
    event.preventDefault();
    finish(true);
  });

  function changePhase(next, now) {
    phase = next;
    phaseStart = now;
    screen.dataset.phase = next;
    if (next !== 'hatch') screen.dataset.hatched = '';
    if (next === 'return') {
      screen.dataset.returning = '';
      repeat = true;
      status.textContent = 'Preparing the forecast';
    }
    if (next === 'land' || next === 'shortLand') {
      status.textContent = 'Dashboard ready';
    }
  }

  function draw(route, progress, now) {
    const landing = phase === 'land' || phase === 'shortLand';
    const distance = route.length * (landing ? 1 - (1 - progress) ** 1.6 : progress);
    const point = route.path.getPointAtLength(distance);
    const before = route.path.getPointAtLength(Math.max(0, distance - 4));
    const after = route.path.getPointAtLength(Math.min(route.length, distance + 4));
    const bank = Math.atan2(after.y - before.y, Math.abs(after.x - before.x) + 2) * 25;
    const drift = Math.sin(now / 112) * 4 * Math.sin(Math.PI * progress);
    const scale = phase === 'emerge' ? .34 + .64 * progress
      : landing ? .98 - .24 * progress
      : route.layer === 'rear' ? .98 - .22 * Math.sin(Math.PI * progress) : .98;

    if (flyer.parentNode !== layers[route.layer]) layers[route.layer].append(flyer);
    moth.setAttribute('transform', `translate(${point.x} ${point.y + drift}) rotate(${landing ? bank * (1 - progress) : bank}) scale(${scale})`);
    particles.forEach((particle, index) => {
      const offset = (index + 1) * 15;
      const tail = route.path.getPointAtLength(Math.max(0, distance - offset));
      particle.setAttribute('cx', tail.x);
      particle.setAttribute('cy', tail.y);
      particle.style.opacity = distance > offset ? (.69 - index * .16) * (landing ? 1 - progress : 1) : 0;
    });
  }

  function animate(now) {
    if (finished) return;
    if (reducedMotion.matches) {
      if (flyer.parentNode !== layers.front) layers.front.append(flyer);
      moth.removeAttribute('visibility');
      const perch = flight.land.path.getPointAtLength(flight.land.length);
      moth.setAttribute('transform', `translate(${perch.x} ${perch.y}) scale(.74)`);
      if (ready) finish(true);
      return;
    }

    if (phase === 'settled') {
      if (now - phaseStart >= 230) {
        finish();
        return;
      }
    } else if (phase === 'hatch') {
      moth.setAttribute('visibility', 'hidden');
      if (now - phaseStart >= 450) {
        changePhase('emerge', now);
        moth.removeAttribute('visibility');
        draw(flight.emerge, 0, now);
      }
    } else {
      const route = flight[phase];
      const progress = Math.min(1, (now - phaseStart) / route.duration);
      draw(route, progress, now);
      if (progress === 1) {
        const next = {
          emerge: repeat && ready ? 'shortLand' : 'outer',
          outer: 'rear',
          rear: 'inner',
          inner: ready ? 'land' : 'return',
          return: 'emerge',
          land: 'settled',
          shortLand: 'settled',
        }[phase];
        changePhase(next, now);
      }
    }
    frame = requestAnimationFrame(animate);
  }

  function motionChanged() {
    if (finished) return;
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(animate);
  }

  reducedMotion.addEventListener('change', motionChanged);
  checkReadiness();
  if (!finished) frame = requestAnimationFrame(animate);
})();
