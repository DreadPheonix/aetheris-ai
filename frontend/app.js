const $ = (id) => document.getElementById(id);
const USER = 'default_user'; // matches the backend default, so curl uploads and the UI share memory
const log = $('log'), input = $('input'), foot = document.querySelector('footer'), empty = $('empty');
const LABEL = { listening: 'Listening…', transcribing: 'Transcribing…', thinking: 'Thinking…', speaking: 'Speaking…' };
let ws, online = false, state = '', busy = false, cur = null, held = false, rec = null, audio;

/* ---------- helpers ---------- */
function toast(msg) {
  const t = $('toast');
  t.textContent = msg; t.hidden = false;
  clearTimeout(toast.id); toast.id = setTimeout(() => (t.hidden = true), 4500);
}
function setState(s) {
  state = s;
  $('state').textContent = LABEL[s] || (online ? '' : 'Reconnecting…');
}
function pin(fn) { // only follow the stream if the reader is already at the bottom
  const stick = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
  fn();
  if (stick) log.scrollTop = log.scrollHeight;
}
function add(cls, text = '') {
  const el = Object.assign(document.createElement('div'), { className: `m ${cls}`, textContent: text });
  el.title = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  empty.remove();
  pin(() => log.append(el));
  return el;
}
const setBusy = (b) => { busy = b; $('send').disabled = b; };

/* ---------- chat ---------- */
function done(full) {
  if (!cur) return; // the server also sends "done" after an error
  cur.classList.remove('live');
  if (full !== undefined) cur.textContent = full;
  const reply = cur.textContent;
  cur = null; setBusy(false); setState('');
  if ($('speak').checked && reply) speakText(reply);
}
function fail(msg) {
  if (cur && !cur.textContent) cur.remove(); else cur?.classList.remove('live');
  cur = null; setBusy(false); setState('');
  add('sys err', msg);
}
async function send(text) {
  text = text.trim();
  if (!text || busy) return;
  setBusy(true);
  add('you', text);
  log.scrollTop = log.scrollHeight;
  cur = add('nova live');
  setState('thinking');
  if (ws?.readyState === WebSocket.OPEN) return ws.send(JSON.stringify({ type: 'text', content: text, user_id: USER }));
  try { // no socket: fall back to a plain request
    const r = await fetch('/chat/sync', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ message: text, user_id: USER }) });
    if (!r.ok) throw new Error(r.status);
    done((await r.json()).response);
  } catch { fail('Could not reach Aetheris. Check that the server and Ollama are running.'); }
}
function connect() {
  ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/chat`);
  ws.onopen = () => { online = true; setState(state); health(); };
  ws.onclose = () => {
    online = false;
    if (cur) fail('Connection lost before the reply finished.');
    setState(state); setTimeout(connect, 3000);
  };
  ws.onmessage = ({ data }) => {
    const m = JSON.parse(data);
    if (m.type === 'chunk' && cur) {
      if (state === 'thinking') setState('');
      pin(() => (cur.textContent += m.content ?? m.text ?? ''));
    } else if (m.type === 'done') done();
    else if (m.type === 'error') fail(m.content);
  };
}
async function health() {
  const dot = $('dot');
  let cls = 'bad', label = 'Server not reachable';
  try {
    const h = await (await fetch('/health')).json();
    cls = h.ollama_reachable ? 'ok' : 'bad';
    label = `${h.ollama_reachable ? 'Ollama connected' : 'Ollama not reachable'}, audio ${h.audio_enabled ? 'ready' : 'off'}`;
  } catch {}
  dot.className = `dot ${cls}`; dot.title = label; dot.setAttribute('aria-label', label);
}

/* ---------- voice ---------- */
async function speakText(text) {
  setState('speaking');
  try {
    const r = await fetch('/audio/synthesize', { method: 'POST', body: new URLSearchParams({ text }) });
    if (!r.ok) throw new Error(r.status);
    audio?.pause();
    audio = new Audio(URL.createObjectURL(await r.blob()));
    audio.onended = audio.onerror = () => { URL.revokeObjectURL(audio.src); setState(''); };
    await audio.play();
  } catch { setState(''); toast('Could not play the reply.'); }
}
function wav(pcm, rate) { // 16-bit mono PCM with a 44-byte header
  const v = new DataView(new ArrayBuffer(44 + pcm.length * 2));
  const s = (o, t) => [...t].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  s(0, 'RIFF'); v.setUint32(4, 36 + pcm.length * 2, true); s(8, 'WAVEfmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  s(36, 'data'); v.setUint32(40, pcm.length * 2, true);
  pcm.forEach((x, i) => v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x)) * 0x7fff, true));
  return v.buffer;
}
async function transcribe(blob) {
  try {
    const ctx = new AudioContext({ sampleRate: 16000 });
    const pcm = (await ctx.decodeAudioData(await blob.arrayBuffer())).getChannelData(0);
    ctx.close();
    const f = new FormData();
    f.append('file', new Blob([wav(pcm, 16000)], { type: 'audio/wav' }), 'recording.wav');
    const { text = '' } = await (await fetch('/audio/transcribe', { method: 'POST', body: f })).json();
    if (!text.trim()) { setState(''); return toast("Didn't catch that. Try again closer to the mic."); }
    send(text);
  } catch { setState(''); toast('Transcription failed. Is audio enabled on the server?'); }
}
async function startRec() {
  if (rec || busy) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (!held) return stream.getTracks().forEach((t) => t.stop()); // released before the mic opened
    const ctx = new AudioContext(), an = ctx.createAnalyser(), buf = new Uint8Array(an.fftSize);
    ctx.createMediaStreamSource(stream).connect(an);
    const bar = $('meter').firstElementChild, chunks = [], mr = new MediaRecorder(stream);
    let raf;
    (function tick() {
      an.getByteTimeDomainData(buf);
      let sum = 0; for (const v of buf) sum += (v - 128) ** 2;
      bar.style.transform = `scaleX(${Math.min(1, Math.sqrt(sum / buf.length) / 40)})`;
      raf = requestAnimationFrame(tick);
    })();
    mr.ondataavailable = (e) => chunks.push(e.data);
    mr.onstop = () => {
      cancelAnimationFrame(raf); stream.getTracks().forEach((t) => t.stop()); ctx.close();
      foot.classList.remove('rec');
      transcribe(new Blob(chunks));
    };
    mr.start(); rec = mr;
    foot.classList.add('rec'); setState('listening');
  } catch { toast('Microphone unavailable. Allow access in the browser.'); }
}
function stopRec() {
  if (!rec) return;
  const mr = rec; rec = null;
  setState('transcribing');
  setTimeout(() => mr.state !== 'inactive' && mr.stop(), 400); // keep trailing syllables
}
const press = () => { held = true; startRec(); };
const release = () => { held = false; stopRec(); };

/* ---------- documents and memory ---------- */
async function upload(file) {
  if (!/\.(txt|pdf)$/i.test(file.name)) return toast('Only .txt and .pdf files can be added.');
  const el = add('sys', `Adding ${file.name}…`);
  const f = new FormData();
  f.append('file', file); f.append('user_id', USER);
  try {
    const r = await fetch('/upload', { method: 'POST', body: f });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail);
    el.textContent = `${file.name} added to memory (${j.chunks} chunks).`;
  } catch (e) { el.textContent = `Could not add ${file.name}: ${e.message}`; el.classList.add('err'); }
}
async function openMem() {
  $('drawer').classList.add('open');
  const list = $('mem');
  list.replaceChildren();
  try {
    const { memories } = await (await fetch(`/memories/${USER}`)).json();
    if (!memories.length) list.append(Object.assign(document.createElement('li'), { textContent: 'Nothing yet.' }));
    for (const m of memories) {
      const [, when, text] = m.match(/^\[(\d{4}-\d\d-\d\d[^\]]*)\]\s*([\s\S]*)$/) || [, '', m];
      const li = document.createElement('li');
      if (when) li.append(Object.assign(document.createElement('time'), { textContent: when }));
      li.append(text);
      list.append(li);
    }
  } catch { toast('Could not load memories.'); }
}
const forget = $('forget');
const disarm = () => { forget.classList.remove('arm'); forget.textContent = 'Forget everything'; };
forget.onclick = async () => {
  if (!forget.classList.contains('arm')) {
    forget.classList.add('arm'); forget.textContent = 'Press again to confirm';
    return setTimeout(disarm, 4000);
  }
  disarm();
  await fetch(`/memories/${USER}`, { method: 'DELETE' });
  openMem();
};

/* ---------- wiring ---------- */
const grow = () => { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 160) + 'px'; };
const submit = () => { if (busy || !input.value.trim()) return; send(input.value); input.value = ''; grow(); };
$('send').onclick = submit;
input.oninput = grow;
input.onkeydown = (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit(); } };

const mic = $('mic');
if (!navigator.mediaDevices) {
  mic.disabled = true;
  mic.title = 'The microphone needs localhost or HTTPS';
  toast('Voice is off: browsers only allow the microphone on localhost or HTTPS.');
}
mic.onpointerdown = (e) => { e.preventDefault(); press(); };
['pointerup', 'pointerleave', 'pointercancel'].forEach((t) => mic.addEventListener(t, release));
mic.oncontextmenu = (e) => e.preventDefault();
mic.onkeydown = (e) => { if ((e.code === 'Space' || e.code === 'Enter') && !e.repeat) { e.preventDefault(); press(); } };
mic.onkeyup = release;
addEventListener('keydown', (e) => {
  if (e.code === 'Space' && !e.repeat && !mic.disabled && !/^(TEXTAREA|INPUT|BUTTON)$/.test(e.target.tagName)) { e.preventDefault(); press(); }
  if (e.key === 'Escape') { $('menu').hidden = true; $('drawer').classList.remove('open'); disarm(); }
});
addEventListener('keyup', (e) => { if (e.code === 'Space' && held) release(); });

const menu = $('menu');
$('menu-btn').onclick = (e) => { e.stopPropagation(); menu.hidden = !menu.hidden; e.currentTarget.setAttribute('aria-expanded', !menu.hidden); };
document.addEventListener('click', (e) => { if (!menu.contains(e.target)) menu.hidden = true; });
$('open-mem').onclick = () => { menu.hidden = true; openMem(); };
$('close-mem').onclick = () => { $('drawer').classList.remove('open'); disarm(); };
$('clear').onclick = () => { menu.hidden = true; log.replaceChildren(empty); };
$('speak').checked = localStorage.getItem('nova_speak') === '1';
$('speak').onchange = (e) => localStorage.setItem('nova_speak', e.target.checked ? '1' : '0');

$('clip').onclick = () => $('file').click();
$('file').onchange = (e) => { [...e.target.files].forEach(upload); e.target.value = ''; };
addEventListener('dragover', (e) => { e.preventDefault(); document.body.classList.add('drag'); });
addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('drag'); });
addEventListener('drop', (e) => { e.preventDefault(); document.body.classList.remove('drag'); [...e.dataTransfer.files].forEach(upload); });

setState('');
connect();
health();
setInterval(health, 20000);
