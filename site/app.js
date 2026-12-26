'use strict';

const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const release = 'https://github.com/charleypepito1/opendive/releases/latest/download/';
const shell = $('#cli').textContent;
const checkHelp = $('#verify-help').textContent;
const platforms = {
  mac: {
    name: 'macOS', build: 'macos-arm64', suffix: '.dmg', archive: '.app.tar.gz',
    arch: 'Apple Silicon', install: $('#install').textContent, permissions: $('#permissions').textContent,
    verify: $('#verify').textContent
  },
  windows: {
    name: 'Windows', build: 'windows-x64', suffix: '-setup.exe', archive: '.zip',
    arch: '64-bit', install: 'Check the download, launch the EXE and follow the setup wizard.',
    permissions: 'Allow desktop apps to use your microphone in Privacy & security. Run OpenDive as a standard user. Elevated windows stay out of reach.',
    cli: 'irm https://raw.githubusercontent.com/charleypepito1/opendive/main/scripts/install.ps1 | iex',
    verify: 'Get-FileHash .\\OpenDive-windows-x64-setup.exe -Algorithm SHA256'
  },
  linux: {
    name: 'Linux', build: 'linux-x64', suffix: '.deb', archive: '.tar.gz',
    arch: 'x64', install: 'Check the download, then open the DEB in your package manager on Debian or Ubuntu. For other distributions, extract the tar.gz archive.',
    permissions: 'Enable microphone input and desktop accessibility. Approve screen sharing when your desktop prompts for vision. Pointer control may depend on your display server.',
    verify: 'sha256sum -c SHA256SUMS.txt'
  }
};

$('#setup .platforms').innerHTML = $('#download .platforms').innerHTML;
function selectPlatform(os) {
  const system = platforms[os];
  const base = release + 'OpenDive-' + system.build;
  all('[data-os]').forEach(button => button.setAttribute('aria-pressed', button.dataset.os === os));
  $('#get use').setAttribute('href', '#' + os);
  $('#get span').textContent = 'Download for ' + system.name;
  $('#get').href = $('#installer').href = $('#package').href = base + system.suffix;
  $('#installer').textContent = $('#package').textContent = system.arch + ' ' + system.suffix.replace('-setup', '');
  $('#archive').href = base + system.archive;
  $('#archive').textContent = system.archive;
  $('#cli').textContent = system.cli || shell;
  $('.files button').title = system.cli || shell;
  $('#install').textContent = system.install;
  $('#permissions').textContent = system.permissions;
  $('#verify').textContent = system.verify;
  $('#verify-help').textContent = os === 'windows'
    ? 'In PowerShell, run this in the download folder. Compare the hash with the installer entry in SHA256SUMS.txt.'
    : checkHelp;
  $('#gatekeeper').hidden = os !== 'mac';
  $('#smartscreen').hidden = os !== 'windows';
}
for (const button of all('[data-os]')) {
  button.onclick = () => selectPlatform(button.dataset.os);
}
const platform = [navigator.userAgentData?.platform, navigator.platform, navigator.userAgent]
  .find(value => /mac|win|linux/i.test(value)) || '';
selectPlatform(/Win/i.test(platform) ? 'windows' : /Linux/i.test(platform) && !/Android/i.test(navigator.userAgent) ? 'linux' : 'mac');

let toastTimer;
function notify(message) {
  clearTimeout(toastTimer);
  $('#notice').textContent = message;
  toastTimer = setTimeout(() => $('#notice').textContent = '', 2800);
}
for (const button of all('[data-copy]')) {
  const icon = button.querySelector('use');
  const original = icon.getAttribute('href');
  button.onclick = async () => {
    const source = document.getElementById(button.dataset.copy);
    let ok = false;
    try {
      await navigator.clipboard.writeText(source.textContent);
      ok = true;
    } catch {
      const selection = getSelection();
      selection.selectAllChildren(source);
      try { ok = document.execCommand('copy'); } catch { /* Keep the command selected. */ }
      if (ok) selection.removeAllRanges();
      else source.scrollIntoView({ block: 'center' });
    }
    if (!ok) return notify('Command selected. Use your device’s Copy action.');
    notify('Command copied');
    icon.setAttribute('href', '#check');
    button.classList.add('copied');
    setTimeout(() => {
      icon.setAttribute('href', original);
      button.classList.remove('copied');
    }, 1700);
  };
}

function toggleMenu(open) {
  $('.menu').setAttribute('aria-expanded', open);
  $('#nav').classList.toggle('open', open);
}
$('.menu').onclick = () => toggleMenu(!$('#nav').classList.contains('open'));
document.addEventListener('click', event => {
  if (!event.target.closest('.menu')) toggleMenu(false);
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && $('#nav').classList.contains('open')) {
    toggleMenu(false);
    $('.menu').focus();
  }
});

const chapters = all('.chapters button');
const video = $('#promo-video');
let chapter = 0;
function showChapter(index) {
  chapter = (index + chapters.length) % chapters.length;
  video.pause();
  video.hidden = true;
  $('#slides').hidden = false;
  chapters.forEach((button, i) => button.setAttribute('aria-pressed', i === chapter));
  all('#slides img').forEach((image, i) => image.hidden = i !== chapter);
  $('#counter').textContent = '0' + (chapter + 1) + ' / 04';
}
chapters.forEach((button, i) => button.onclick = () => showChapter(i));
all('.paging button').forEach((button, i) => button.onclick = () => showChapter(chapter + (i ? 1 : -1)));

function loadFilm() {
  const play = document.createElement('button');
  play.setAttribute('aria-label', 'Show product film');
  play.innerHTML = '<svg><use href="#play"/></svg>';
  const showFilm = () => {
    video.hidden = false;
    $('#slides').hidden = true;
    chapters.forEach(button => button.setAttribute('aria-pressed', false));
    $('#counter').textContent = 'FILM';
  };
  video.onloadedmetadata = () => {
    $('.paging').prepend(play);
    play.onclick = () => { showFilm(); video.play().catch(() => {}); };
    if (!$('#film').contains(document.activeElement)) showFilm();
  };
  video.onerror = () => { play.remove(); showChapter(chapter); };
  video.src = video.dataset.src;
}
// Static hosts sometimes return an HTML fallback with status 200 for missing media.
if (location.protocol === 'file:') loadFilm();
else fetch(video.dataset.src, { method: 'HEAD' }).then(response => {
  if (response.ok && !response.headers.get('content-type')?.includes('text/html')) loadFilm();
  else if ([405, 501].includes(response.status)) loadFilm();
}).catch(() => {});

const examples = [
  [1, 'The browser bridge matches tab titles and keeps YouTube open.'],
  [0, 'The offline app index finds Discord and asks the operating system to launch it.'],
  [2, 'The local router recognizes a reply. Precision Rail asks for RED approval before sending.'],
  [3, 'Vision locates the thumbnail in one frame. Precision Rail pauses for RED approval before the click.']
];
const tiers = all('.trace li');
const commands = all('.commands button');
function runExample(index) {
  const [route, detail] = examples[index];
  commands.forEach((button, i) => button.setAttribute('aria-pressed', i === index));
  tiers.forEach((tier, i) => {
    tier.removeAttribute('aria-current');
    if (i === route) tier.setAttribute('aria-current', 'step');
    tier.getAnimations().forEach(animation => animation.cancel());
    if (!reducedMotion.matches && i <= route) {
      tier.animate([{ color: '#ffb134', transform: 'translateX(5px)' }, {}], { duration: 430, delay: i * 130 });
    }
  });
  $('#resolution').textContent = detail;
  const results = [tiers[route].querySelector('code').textContent, route === 3 ? '1 RAM frame' : '0', route === 3 ? '1 call' : '$0'];
  all('.trace dd').forEach((value, i) => value.textContent = results[i]);
}
commands.forEach((button, i) => button.onclick = () => runExample(i));
$('.hud').onclick = () => runExample(0);

if ('IntersectionObserver' in window && !reducedMotion.matches) {
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.isIntersecting) {
        entry.target.classList.add('visible');
        observer.unobserve(entry.target);
      }
    }
  }, { rootMargin: '100px 0px' });
  all('.section').forEach(section => {
    section.classList.add('reveal');
    observer.observe(section);
  });
}

for (let i = 0; i < 47; i++) {
  const bar = document.createElement('i');
  const pulse = Math.sin(i * .31) ** 2 * Math.cos(i * .11) ** 2;
  bar.style.height = 3 + 18 * pulse * (.45 + .55 * Math.sin(i * 4) ** 2) + 'px';
  bar.style.animationDelay = -(i * .17 % 1.7) + 's';
  $('.meter').append(bar);
}

function drawEmber() {
  const canvas = $('.art canvas');
  const ctx = canvas.getContext('2d');
  const tau = 2 * Math.PI;
  const { sin, cos, exp, abs, pow } = Math;
  let seed = 83;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  const scatter = () => random() + random() + random() - 1.5;
  ctx.translate(900, 650);

  function halo(x, y, size, color) {
    const glow = ctx.createRadialGradient(x, y, 0, x, y, size);
    glow.addColorStop(0, color);
    glow.addColorStop(1, 'transparent');
    ctx.fillStyle = glow;
    ctx.fillRect(x - size, y - size, size * 2, size * 2);
  }

  ctx.globalCompositeOperation = 'lighter';
  halo(0, 0, 630, '#a7440075');
  halo(0, 0, 486, '#ff760049');
  for (let side of [-1, 1]) {
    ctx.save();
    ctx.scale(side, side);
    const gold = ctx.createLinearGradient(210, 0, 900, 0);
    gold.addColorStop(0, '#ffa61c22');
    gold.addColorStop(.35, '#ff9e1999');
    gold.addColorStop(1, '#e0790a33');
    ctx.strokeStyle = gold;
    for (let k = 0; k < 90; k++) {
      const phase = k / 90;
      ctx.beginPath();
      ctx.lineWidth = k % 13 ? .7 : 1.6;
      ctx.globalAlpha = k % 13 ? .28 : .6;
      for (let x = 150; x <= 920; x += 3) {
        const y = 88 * sin(x * .011 + phase * 3 + side) * cos(x * .005 + phase * 2)
          + (phase - .5) * 140 * sin(x * .008 + side) + 22 * cos(x * .013 + side);
        ctx.lineTo(x, y);
        if (random() < .024) {
          ctx.fillStyle = '#ffad3a';
          const size = random() * 3;
          ctx.fillRect(x, y + scatter() * 16, size, size);
        }
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  // The seeded field keeps the corona and its fine grain stable between paints.
  const field = Float32Array.from({ length: 65536 }, random);
  const mix = (a, b, t) => a + (b - a) * t * t * (3 - 2 * t);
  function noise(x, y) {
    const ix = Math.floor(x), iy = Math.floor(y);
    const at = (u,v) => field[((iy + v) & 255) * 256 + ((ix + u) & 255)];
    return mix(mix(at(0,0), at(1,0), x - ix), mix(at(0,1), at(1,1), x - ix), y - iy) - .5;
  }
  const sun = document.createElement('canvas');
  sun.width = sun.height = 900;
  const surface = sun.getContext('2d', { willReadFrequently: true });
  // Same silhouette as the mark, independent of cross-origin canvas image access.
  const star = new Path2D('M225.73 120.14C235.05 117.28 245.89 121.75 254.77 129.93C263.65 138.11 270.46 149.11 275.96 157.36C281.46 165.62 285.95 171.17 291.72 173.61C297.49 176.06 304.68 175.53 314.16 174.28C323.64 173.03 335.6 171.23 346.76 172.66C357.92 174.09 367.66 179.17 371.74 187.66C375.82 196.15 374.06 207.55 369.41 217.92C364.75 228.3 357.93 237.4 353.27 244.82C348.6 252.23 345.98 258.24 345.82 264.55C345.67 270.87 347.98 277.54 351.84 286.11C355.7 294.67 361.17 305.42 363.96 316.93C366.75 328.44 366.16 340.32 360.14 347.94C354.12 355.56 342.93 358.46 331.04 357.19C319.15 355.92 307.12 351.04 297.63 347.11C288.15 343.18 281.02 340.36 274.92 340.93C268.82 341.49 263.6 345.55 256.94 352.37C250.28 359.19 241.86 368.74 231.84 375.4C221.81 382.05 210.46 384.98 201.74 381.14C193.03 377.31 187.46 367 185.17 355.52C182.87 344.04 183.36 332.11 182.9 323.12C182.45 314.13 180.91 307.78 176.96 302.67C173.01 297.56 166.69 293.56 158.52 288.73C150.35 283.9 140.21 278.07 132.27 270.23C124.33 262.39 119.3 252.52 120.64 243.11C121.99 233.7 129.66 225.24 139.61 219.44C149.57 213.64 161.13 210.35 170.23 207.59C179.34 204.84 186.15 202.46 190.58 198.24C195 194.02 197.05 187.81 198.53 178.51C200.02 169.2 201.16 156.54 205.17 144.78C209.19 133.02 216.42 123.01 225.73 120.14Z');
  surface.translate(450,450);
  surface.scale(1.82,1.82);
  surface.translate(-256,-256);
  surface.fill(star);
  surface.filter = 'blur(6px)';
  surface.strokeStyle = 'white';
  surface.lineWidth = 3;
  surface.stroke(star);
  const texture = surface.getImageData(0,0,900,900);
  const pixels = texture.data;
  for (let y = -450, i = 0; y < 450; y++) {
    for (let x = -450; x < 450; x++, i += 4) {
      const r = Math.sqrt(x*x + y*y);
      if (r > 450) continue;
      const depth = pixels[i + 3] / 255;
      const lip = pixels[i] / 255;
      const eddy = noise(x/50, y/50) + noise(x/24, y/24) * .55;
      const fire = eddy + noise(x/9 + eddy, y/9) * .53 + noise(x/4,y/4) * .39 + scatter() * .48;
      const d = r - 305 + fire * 5;
      const rim = exp(-abs(d) / 6);
      const light = 1 + .3 * sin(x/96 + y/63) - y/950;
      const grain = pow(random(), 7);
      let heat = (.78 + fire * .39 + grain * .55 + .2 * light + lip * .66) * (1 - depth);
      heat += depth * (.045 + fire * .065 + grain * .064 + lip * (.35 + fire * .26));
      if (d > 0) heat = (.21 + fire * .33 + grain * .4) * exp(-d / 31) * light;
      heat = Math.max(0, heat + rim * 1.3);
      pixels[i] = 340 * heat;
      pixels[i+1] = 139 * heat ** 1.6;
      pixels[i+2] = 42 * heat ** 2.6;
      pixels[i+3] = d <= 0 ? 255 : 255 * Math.min(1,heat * 3);
    }
  }
  surface.putImageData(texture,0,0);
  ctx.globalCompositeOperation = 'source-over';
  ctx.drawImage(sun,-450,-450);
  ctx.globalCompositeOperation = 'lighter';
  for (let i = 0; i < 25000; i++) {
    const angle = random() * tau;
    const r = i < 22000 ? 306 + (random() ** 3) * 250 + scatter() * 18 : random() * 825;
    const x = r * cos(angle), y = r * sin(angle);
    const size = .7 + random() ** 5 * 3.8;
    if (abs(y) > 620) continue;
    ctx.globalAlpha = (.12 + random() ** 3 * .8) * Math.min(1, (620 - abs(y)) / 180);
    ctx.fillStyle = i % 4 ? '#ff8516' : '#ffd173';
    if (i % 40 === 0) halo(x,y,4 * size,'#ff7800aa');
    ctx.beginPath();
    ctx.ellipse(x, y, size * (.48 + random() ** 6 * 2), size * .43, angle, 0, tau);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  for (let a of [.3, 1.9, 3.6, 4.25, 5.5]) {
    halo(305 * cos(a),305 * sin(a),72,'#ff8c004d');
  }
}
drawEmber();
