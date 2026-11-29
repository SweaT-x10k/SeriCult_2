// Each section owns a stretch of the same flight. Coordinates are fractions of
// the viewport, so the route follows the actual layout as its content reflows.
(() => {
  const route = [
    // [section progress, screen x, screen y, scale, heading in degrees, opacity]
    ["top", [
      [0, .51, .41, 1, 42, 1],
      [.45, .58, .40, .93, 74, 1],
      [.72, .46, .48, .73, 12, .99]
    ]],
    ["introduction", [
      [0, .18, .66, .56, -65, .96],
      [.54, .11, .55, .46, -28, .83]
    ]],
    ["demo", [
      [0, .27, .72, .55, 62, .9],
      [.50, .73, .66, .59, 105, .91],
      [.82, .91, .51, .48, 47, .91]
    ]],
    ["heritage", [
      [0, .78, .73, .56, -36, .9],
      [.36, .48, .70, .63, -77, .98],
      [.77, .14, .53, .46, -45, .93]
    ]],
    ["science", [
      [0, .17, .50, .43, 31, .84],
      [.60, .66, .81, .48, 102, .65]
    ]],
    ["project", [
      [0, .91, .62, .51, 34, .84],
      [.48, .47, .75, .49, -68, .71],
      [.80, .12, .67, .50, -83, .80]
    ]],
    ["results", [
      [0, .07, .45, .42, -22, .69],
      [.45, .36, .73, .53, 79, .68],
      [.78, .83, .72, .55, 93, .77]
    ]],
    ["roadmap", [
      [0, .76, .39, .64, -39, .93],
      [.64, .24, .39, .71, -72, 1],
      [1, .14, .34, .61, -43, .97]
    ]]
  ];
  const point = document.querySelector(".flight-point");
  const pose = document.querySelector(".flight-pose");
  const leftWing = document.querySelector(".wing-left");
  const rightWing = document.querySelector(".wing-right");
  const hero = document.querySelector(".hero");
  const toggle = document.querySelector(".motion-toggle");
  const motionPreference = matchMedia("(prefers-reduced-motion: reduce)");
  const sections = route.map(([id]) => document.getElementById(id));
  let stops = [];
  let width, height, compact;
  let follow = scrollY;
  let lastScroll = scrollY;
  let lastTime = 0;
  let time = 0;
  let turn = 0;
  let turnTarget = 0;
  let frameId = 0;
  let override = null;
  let running = false;

  function measure() {
    width = document.documentElement.clientWidth;
    height = window.innerHeight;
    compact = width <= 700;
    const end = Math.max(0, document.documentElement.scrollHeight - height);
    const starts = sections.map((section, i) => i === 0 ? 0 :
      Math.min(end, Math.max(0, section.getBoundingClientRect().top + scrollY - height * .21)));
    stops = [];
    route.forEach(([, poses], i) => {
      const length = (starts[i + 1] ?? end) - starts[i];
      for (const [at, x, y, scale, angle, alpha] of poses) {
        const scroll = starts[i] + at * length;
        if (stops.length && scroll <= stops[stops.length - 1].scroll) continue;
        stops.push({scroll, x, y, scale, angle, alpha});
      }
    });
  }

  function mix(a, b, t) { return a + (b - a) * t; }

  // A cubic spline gives the flight a curved tangent through each waypoint.
  function spline(a, b, c, d, t) {
    return b + .5 * t * (c - a + t * (2*a - 5*b + 4*c - d + t * (3*(b-c) + d-a)));
  }

  function render(now) {
    const dt = lastTime ? Math.min((now - lastTime) / 1000, .08) : 0;
    lastTime = now;
    time += dt;
    const actual = Math.max(0, scrollY);
    const travelled = actual - lastScroll;
    if (actual < 4 || travelled > 1) turnTarget = 0;
    else if (travelled < -1) turnTarget = -155;
    lastScroll = actual;
    turn = mix(turn, turnTarget, 1 - Math.exp(-dt * 5.8));
    if (Math.abs(actual - follow) > 2.5 * height) follow = actual;
    follow = mix(follow, actual, 1 - Math.exp(-dt * 9));

    let i = 0;
    while (i < stops.length - 2 && follow >= stops[i+1].scroll) i++;
    const b = stops[i];
    const c = stops[i+1] ?? b;
    const a = stops[Math.max(0, i-1)];
    const d = stops[Math.min(stops.length - 1, i+2)];
    const t = Math.max(0, Math.min(1, (follow-b.scroll) / Math.max(1, c.scroll-b.scroll)));
    const smooth = t * t * (3 - 2*t);
    const heroAmount = Math.max(0, 1 - follow / height);
    const x = spline(a.x, b.x, c.x, d.x, t) * width + Math.sin(time * .66) * Math.min(14, width * .012);
    const y = (spline(a.y, b.y, c.y, d.y, t) - (compact ? .065 * heroAmount : 0)) * height
      + Math.sin(time * .94) * Math.min(10, height * .012);
    const scale = mix(b.scale, c.scale, smooth) * (compact ? mix(.84, 1, heroAmount) : 1);
    const heading = mix(b.angle, c.angle, smooth) + turn + 3.2 * Math.sin(time * .65);
    const bank = 7 * Math.sin(time * .83) + Math.min(12, Math.max(-12, (actual - follow) * .055));
    point.style.transform = `translate3d(${x.toFixed(2)}px, ${y.toFixed(2)}px, 0)`;
    pose.style.transform = `translate(-50%, -50%) perspective(900px) rotate(${heading.toFixed(2)}deg) rotateY(${bank.toFixed(2)}deg) rotateX(9deg) scale(${scale.toFixed(4)})`;
    point.style.opacity = mix(b.alpha, c.alpha, smooth) * (compact ? mix(.50, 1, heroAmount) : 1);

    const phase = time * 5.1 + .24 * Math.sin(time * 1.4);
    const fold = 9 + 42 * (.5 - .5 * Math.cos(phase));
    const sweep = 2.7 * Math.sin(phase);
    leftWing.style.transform = `rotateY(${-fold}deg) rotateZ(${-sweep}deg)`;
    rightWing.style.transform = `rotateY(${fold}deg) rotateZ(${sweep}deg)`;
    if (actual < height * 1.15) {
      hero.style.setProperty("--scenery-drift", Math.min(height * .13, actual * .17).toFixed(1) + "px");
    }
    frameId = requestAnimationFrame(render);
  }

  function syncFrames() {
    cancelAnimationFrame(frameId);
    lastTime = 0;
    if (running && !document.hidden) {
      follow = lastScroll = scrollY;
      render(performance.now());
    }
  }

  function setMotion() {
    running = override ?? !motionPreference.matches;
    document.body.dataset.flight = running ? "on" : "off";
    toggle.dataset.paused = String(!running);
    const label = running ? "Pause animation" : "Play animation";
    toggle.setAttribute("aria-label", label);
    toggle.title = label;
    if (!running) {
      point.removeAttribute("style");
      pose.removeAttribute("style");
      hero.style.removeProperty("--scenery-drift");
      turn = turnTarget = 0;
    }
    syncFrames();
  }

  toggle.hidden = false;
  toggle.addEventListener("click", () => {
    override = !running;
    setMotion();
  });
  motionPreference.addEventListener("change", () => { override = null; setMotion(); });
  document.addEventListener("visibilitychange", syncFrames);
  window.addEventListener("resize", measure, {passive: true});
  if ("ResizeObserver" in window) new ResizeObserver(measure).observe(document.querySelector("main"));
  measure();
  setMotion();
})();
