// Draw the forecast-panel vapor in a small canvas, scaled by the browser.
(() => {
  const canvas = document.getElementById('gas');
  const panel = canvas.closest('.hero');
  const ctx = canvas.getContext('2d', {alpha: false});
  if (!ctx) return;

  // Tileable, multi-scale noise gives the cloud both soft mass and fine edges.
  const size = 256, mask = size - 1;
  const seeds = new Float32Array(size * size);
  let seed = 71;
  for (let i = 0; i < seeds.length; i++) {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    seeds[i] = seed / 4294967296;
  }
  function sample(map, x, y) {
    const ix = Math.floor(x), iy = Math.floor(y);
    const fx = x - ix, fy = y - iy;
    const a = (iy & mask) * size, b = ((iy + 1) & mask) * size;
    const l = ix & mask, r = (ix + 1) & mask;
    return (map[a+l] * (1-fx) + map[a+r] * fx) * (1-fy)
         + (map[b+l] * (1-fx) + map[b+r] * fx) * fy;
  }
  const texture = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let sum = 0, weight = 0.5;
      for (let cell = 32; cell >= 1; cell /= 2, weight /= 2) {
        const ix = Math.floor(x / cell), iy = Math.floor(y / cell);
        const fx = (x % cell) / cell, fy = (y % cell) / cell;
        const period = size / cell;
        const at = (i,j) => seeds[(((j % period) + cell) & mask) * size + (((i % period) + cell) & mask)];
        const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
        sum += weight * ((at(ix,iy) * (1-sx) + at(ix+1,iy) * sx) * (1-sy)
                     + (at(ix,iy+1) * (1-sx) + at(ix+1,iy+1) * sx) * sy);
      }
      texture[y * size + x] = sum;
    }
  }

  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  // Blue-gray fog deepens across the denser folds.
  const tones = [
    [0, 0xf3f5f8], [.22, 0xe9edf1], [.46, 0xd8e0e7], [.67, 0xb7c6d4],
    [.86, 0x9aafc2], [1, 0x7d9ab3],
  ];
  const palette = new Uint8ClampedArray(256 * 3);
  let stop = 1;
  for (let shade = 0; shade < 256; shade++) {
    const level = shade / 255;
    while (level > tones[stop][0]) stop++;
    const [low, dark] = tones[stop - 1], [high, light] = tones[stop];
    const fraction = (level - low) / (high - low);
    for (let channel = 0; channel < 3; channel++) {
      const bits = 16 - channel * 8;
      const a = (dark >> bits) & 255, b = (light >> bits) & 255;
      palette[shade * 3 + channel] = a + (b - a) * fraction;
    }
  }
  let width, height, pixels, pressure, shiftX, shiftY, velocityX, velocityY, aspect;
  let pointer = null, time = 0, last = 0, frame = 0, visible = true;
  // Brush the whole segment so even a quick flick stirs the space between events.
  function stir(from, to, rect) {
    const dx = (to.x - from.x) * rect.width, dy = (to.y - from.y) * rect.height;
    const length = Math.hypot(dx, dy);
    if (!length) return;
    const radius = Math.min(126, rect.width * .25, rect.height * .38);
    const rx = radius / rect.width, ry = radius / rect.height;
    const left = Math.max(0, Math.floor((Math.min(from.x, to.x) - rx) * width));
    const right = Math.min(width, Math.ceil((Math.max(from.x, to.x) + rx) * width));
    const top = Math.max(0, Math.floor((Math.min(from.y, to.y) - ry) * height));
    const bottom = Math.min(height, Math.ceil((Math.max(from.y, to.y) + ry) * height));
    const vx = dx / length * rx * 4, vy = dy / length * ry * 4;
    for (let y = top; y < bottom; y++) {
      const py = ((y + .5) / height - from.y) * rect.height;
      for (let x = left; x < right; x++) {
        const px = ((x + .5) / width - from.x) * rect.width;
        const along = Math.max(0, Math.min(1, (px * dx + py * dy) / (length * length)));
        const sx = px - along * dx, sy = py - along * dy;
        const falloff = 1 - (sx * sx + sy * sy) / (radius * radius);
        if (falloff <= 0) continue;
        // Weight by distance travelled so the response is similar at different mouse polling rates.
        const mix = 1 - Math.exp(-Math.min(length / radius, 1) * 4 * falloff * falloff);
        const i = y * width + x;
        velocityX[i] += (vx - velocityX[i]) * mix;
        velocityY[i] += (vy - velocityY[i]) * mix;
      }
    }
  }
  function paint(dt) {
    const data = pixels.data;
    const response = 1 - Math.exp(-dt * 14), release = Math.exp(-dt * 2.4);
    const radius = Math.min(112, panel.clientWidth * .22) / panel.clientHeight;
    // These offsets steer the two layers independently. The nearer bank
    // travels faster, and gusts occasionally turn it across the slower haze.
    const windX = time * 14 + 54 * Math.sin(time * .43);
    const windY = -time * 9 + 33 * Math.sin(time * .61 + 1.2);
    const crossX = -time * 8 + 21 * Math.sin(time * .34);
    const crossY = time * 6 + 18 * Math.cos(time * .53);
    for (let y = 0, i = 0; y < height; y++) {
      for (let x = 0; x < width; x++, i++) {
        let u = (x + .5) / width, v = (y + .5) / height;
        // Trace the smoke back toward its source. This pushes its visible
        // contours outward and leaves a short-lived gap along the mouse path.
        let push = 0, offsetX = 0, offsetY = 0;
        if (pointer) {
          const dx = (u - pointer.x) * aspect;
          const dy = v - pointer.y;
          const distance = Math.hypot(dx, dy);
          push = Math.max(0, 1 - distance / radius);
          if (distance > .0001) {
            const offset = radius * .85 * push * (1 - push * push);
            offsetX = dx / distance * offset / aspect;
            offsetY = dy / distance * offset;
          }
        }
        pressure[i] = Math.max(pressure[i] * release, pressure[i] + (push - pressure[i]) * response);
        // The displaced texture coasts in the stroke direction as the impulse dies away.
        shiftX[i] += (offsetX - shiftX[i]) * (1 - release) + velocityX[i] * dt;
        shiftY[i] += (offsetY - shiftY[i]) * (1 - release) + velocityY[i] * dt;
        velocityX[i] *= release;
        velocityY[i] *= release;
        u -= shiftX[i];
        v -= shiftY[i];

        const tx = u * aspect * 80, ty = v * 80;
        const haze = sample(texture, tx * .52 + crossX, ty * .63 + crossY);
        const roll = sample(texture, tx * .68 - windX * .42, ty * .68 - windY * .42 + 91);
        const px = tx - windX + (roll - .5) * 72;
        const py = ty - windY + (haze - .5) * 83;
        const bank = sample(texture, px, py);
        const grain = sample(texture, px * 1.72 + bank * 59, py * 1.49 + roll * 42);
        // Soft banks overlap, with thinner folds visible along their edges.
        const bankDensity = Math.max(0, Math.min(1, (bank + grain * .32 - .43) * 2.15));
        const folds = Math.exp(-Math.abs(bank - .54 + (grain - .5) * .36) * 14);
        const light = .28 * haze + .52 * bankDensity + .18 * folds;
        const density = light * (.75 + .19 * v + .06 * u)
                      * (1 - .58 * pressure[i] * pressure[i]);
        const k = i * 4;
        const shade = Math.round(Math.min(1, density * 1.15) * 255) * 3;
        data[k]   = palette[shade];
        data[k+1] = palette[shade + 1];
        data[k+2] = palette[shade + 2];
        data[k+3] = 255;
      }
    }
    ctx.putImageData(pixels, 0, 0);
  }
  function animate(now) {
    frame = 0;
    if (!visible || document.hidden || motion.matches) return;
    if (now - last >= 1000 / 30) {
      const dt = last ? Math.min((now - last) / 1000, .1) : 1 / 30;
      time += dt;
      paint(dt);
      last = now;
    }
    frame = requestAnimationFrame(animate);
  }
  function refresh() {
    cancelAnimationFrame(frame);
    last = 0;
    if (!visible || document.hidden || !width || !height) return;
    if (motion.matches) {
      pointer = null;
      pressure.fill(0);
      shiftX.fill(0);
      shiftY.fill(0);
      velocityX.fill(0);
      velocityY.fill(0);
      paint(0);
    } else {
      frame = requestAnimationFrame(animate);
    }
  }
  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const scale = Math.min(.65, 420 / w, 165 / h);
    width = canvas.width = Math.max(1, Math.round(w * scale));
    height = canvas.height = Math.max(1, Math.round(h * scale));
    aspect = w / h;
    pixels = ctx.createImageData(width, height);
    pressure = new Float32Array(width * height);
    shiftX = new Float32Array(width * height);
    shiftY = new Float32Array(width * height);
    velocityX = new Float32Array(width * height);
    velocityY = new Float32Array(width * height);
    pointer = null;
    paint(0);
    refresh();
  }
  panel.addEventListener('pointermove', event => {
    if (!width || !visible || motion.matches || event.pointerType === 'touch') return;
    const rect = canvas.getBoundingClientRect();
    const next = {x: (event.clientX - rect.left) / rect.width, y: (event.clientY - rect.top) / rect.height};
    if (pointer) stir(pointer, next, rect);
    pointer = next;
  });
  for (const event of ['pointerleave', 'pointercancel']) {
    panel.addEventListener(event, () => { pointer = null; });
  }
  new ResizeObserver(resize).observe(panel);
  new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; refresh(); }).observe(panel);
  document.addEventListener('visibilitychange', refresh);
  motion.addEventListener('change', refresh);
  resize();
})();
