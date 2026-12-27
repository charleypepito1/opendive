'use strict';

const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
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
}
for (const button of all('[data-os]')) {
  button.onclick = () => selectPlatform(button.dataset.os);
}
const platform = [navigator.userAgentData?.platform, navigator.platform, navigator.userAgent]
  .find(value => /mac|win|linux/i.test(value)) || '';
const mobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) ||
  (/Mac/i.test(platform) && navigator.maxTouchPoints > 1);
if (mobile || !platform) {
  $('#get use').setAttribute('href', '#down');
  $('#get span').textContent = 'Desktop downloads';
  $('#get').href = '#setup';
} else {
  selectPlatform(/Win/i.test(platform) ? 'windows' : /Linux/i.test(platform) ? 'linux' : 'mac');
}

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

const options = all('.choices button');
const scenes = [$('#reply'), $('#search'), $('#tabs')];
const result = $('#result');
const draft = $('#draft');
function showScene(index) {
  options.forEach((button, i) => button.setAttribute('aria-pressed', i === index));
  scenes.forEach((scene, i) => scene.hidden = i !== index);
  result.hidden = true;
  $('#tabs').classList.remove('closed');
  $('#close-tabs').textContent = 'Close other tabs';
}
options.forEach((button, i) => button.onclick = () => showScene(i));
$('.pill').onclick = () => showScene(0);
function finish(approved) {
  $('#reply').hidden = true;
  result.hidden = false;
  $('#result h3').textContent = approved ? 'Approved in this demo' : 'Draft cancelled';
  $('#result p').textContent = approved ? draft.value : 'Nothing was sent.';
  $('#result button').focus();
}
$('#approve').onclick = () => finish(true);
draft.oninput = () => $('#approve').disabled = !draft.value.trim();
$('#cancel').onclick = () => finish(false);
$('#result button').onclick = () => {
  draft.value = draft.defaultValue;
  $('#approve').disabled = false;
  showScene(0);
  draft.focus();
};
$('#close-tabs').onclick = () => {
  const closed = $('#tabs').classList.toggle('closed');
  $('#close-tabs').textContent = closed ? 'Restore tabs' : 'Close other tabs';
};
const canvas = $('.signal canvas');
const ctx = canvas.getContext('2d');
const meter = $('.meter');
for (let i = 0; i < 64; i++) {
  const bar = document.createElement('i');
  bar.style.height = 2 + Math.abs(Math.sin(i * 2.3) * Math.cos(i / 5)) * 14 + 'px';
  bar.style.animationDelay = -i * .13 + 's';
  meter.append(bar);
}

// Sample the wave on resize only so the idle page doesn't run a render loop.
function drawSignal() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const ratio = Math.min(2, window.devicePixelRatio);
  canvas.width = w * ratio;
  canvas.height = h * ratio;
  ctx.scale(ratio, ratio);
  ctx.globalCompositeOperation = 'lighter';
  const points = Math.min(1000, w);
  for (let n = 0; n < 136; n++) {
    const t = n / 135;
    ctx.beginPath();
    for (let i = 0; i <= points; i++) {
      const x = i / points, u = x - .5;
      const amplitude = .17 + .83 * Math.pow(Math.sin(Math.PI * u * 1.65), 2);
      const y = Math.sin(15*u + 2.8*t) * .26 + .14*Math.sin(25*u - t*3) + .22*(t-.5);
      ctx.lineTo(x*w, h * (.52 + amplitude*y));
    }
    ctx.strokeStyle = 'rgba(255,132,39,' + (.07 + .27*Math.pow(Math.cos(t*6.28), 8)) + ')';
    ctx.lineWidth = .8;
    ctx.stroke();
  }
}
new ResizeObserver(drawSignal).observe(canvas);

const proofViews = {
  product: {
    src: './assets/proof_real_product.png',
    alt: 'Real OpenDive desktop UI screenshots: floating voice orb, Precision Rail RED approval gate, and local Writing Voice settings',
    cap: 'Real Tauri v2 desktop screenshots from OpenDive v1.1.1: non-focus-stealing voice orb, Precision Rail RED approval card, and local Writing Voice workbench.'
  },
  benchmark: {
    src: './assets/proof_sse_benchmark.png',
    alt: 'Live Gemini Helium 4-step benchmark on Apple M1 8 GB showing 2,193 ms SSE TTFA vs 3,247 ms full batch wait and 0.39 ms Learn-Once replay',
    cap: 'Live Gemini Helium 4-step benchmark on a base 2020 Mac M1 (8 GB, 0 GPUs): Step 1 fires 1,054 ms (32.5%) sooner over SSE, and repeat runs replay in 0.39 ms for $0.'
  },
  architecture: {
    src: './assets/proof_architecture_m1.png',
    alt: 'OpenDive 4-tier direct-first execution cascade and hardware comparison showing 8 GB M1 0-GPU footprint vs multi-H200 clusters',
    cap: '4-tier direct-first execution: OS accessibility trees and browser DOM first, streaming single-frame vision only when needed. Built for an old 8 GB M1 Mac; faster hardware scales even further.'
  }
};
for (const button of all('[data-proof]')) {
  button.onclick = () => {
    const view = proofViews[button.dataset.proof];
    if (!view) return;
    all('[data-proof]').forEach(b => b.setAttribute('aria-pressed', b === button));
    $('#proof-img').src = view.src;
    $('#proof-img').alt = view.alt;
    $('#proof-cap').textContent = view.cap;
  };
}

if (location.protocol !== 'file:') {
  fetch('./assets/promo.mp4', {method: 'HEAD'}).then(response => {
    if (!response.ok || !response.headers.get('content-type')?.startsWith('video/')) return;
    const film = $('#promo-video');
    film.onerror = () => film.hidden = true;
    film.src = response.url;
    film.hidden = false;
  }).catch(() => {});
}
