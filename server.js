import express from 'express';
import multer from 'multer';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawn } from 'node:child_process';

const E = process.env;
const PORT = E.PORT || 3000;
const SHOT = +(E.SHOT_SECONDS || 5);
const MAX_SEC = +(E.MAX_MINUTES || 30) * 60;
const PROVIDER = E.PROVIDER || 'fal';
const ROOT = path.resolve(E.DATA_DIR || 'data'), VID = path.join(ROOT, 'videos'), DBF = path.join(ROOT, 'db.json');
fs.mkdirSync(VID, { recursive: true });
let db = fs.existsSync(DBF) ? JSON.parse(fs.readFileSync(DBF, 'utf8')) : [];
const save = () => fs.writeFileSync(DBF, JSON.stringify(db, null, 1));
for (const v of db) if (!['done', 'failed'].includes(v.status)) { v.status = 'failed'; v.error = 'Server restarted. Press Resume to continue from the last finished shot.'; }
save();

const sleep = ms => new Promise(r => setTimeout(r, ms));
const dir = id => path.join(VID, id);
const missing = () => {
  const m = [];
  if (!E.ANTHROPIC_API_KEY && !E.PLANNER_URL) m.push('ANTHROPIC_API_KEY or PLANNER_URL (shot planner)');
  if (PROVIDER === 'fal' ? !E.FAL_KEY : !E.LOCAL_URL) m.push(PROVIDER === 'fal' ? 'FAL_KEY (video model)' : 'LOCAL_URL (video model worker)');
  return m;
};

function run(cmd, args) {
  return new Promise((res, rej) => {
    const p = spawn(cmd, args); let err = '';
    p.stderr.on('data', d => (err += d));
    p.on('error', () => rej(new Error('ffmpeg is not installed or not on PATH')));
    p.on('close', c => (c ? rej(new Error('ffmpeg failed: ' + err.slice(-400))) : res()));
  });
}

async function llm(system, user) {
  if (E.PLANNER_URL) {
    const r = await fetch(E.PLANNER_URL.replace(/\/$/, '') + '/chat/completions', {
      method: 'POST', headers: { 'content-type': 'application/json', authorization: 'Bearer ' + (E.PLANNER_KEY || 'x') },
      body: JSON.stringify({ model: E.PLANNER_MODEL, messages: [{ role: 'system', content: system }, { role: 'user', content: user }] })
    });
    if (!r.ok) throw new Error('Planner error ' + r.status + ': ' + (await r.text()).slice(0, 300));
    return (await r.json()).choices[0].message.content;
  }
  const r = await fetch('https://api.anthropic.com/v1/messages', {
    method: 'POST', headers: { 'content-type': 'application/json', 'x-api-key': E.ANTHROPIC_API_KEY, 'anthropic-version': '2023-06-01' },
    body: JSON.stringify({ model: E.PLANNER_MODEL || 'claude-sonnet-5-5', max_tokens: 16000, system, messages: [{ role: 'user', content: user }] })
  });
  if (!r.ok) throw new Error('Planner error ' + r.status + ': ' + (await r.text()).slice(0, 300));
  return (await r.json()).content.map(b => b.text || '').join('');
}

async function plan(v, hasImage) {
  const n = Math.ceil(v.duration / SHOT);
  const sys = `You plan videos for an AI video model that renders ${SHOT}-second shots. Reply with ONLY JSON: {"title": string, "bible": string, "shots": [${n} strings]}.
"bible" is repeated before every shot, so it must fix: each character's exact face, hair, clothing, age and build; the location and its key objects; palette, lighting, lens and visual style. Never contradict it.
"shots" has exactly ${n} items in chronological order. Each describes only what happens in those ${SHOT} seconds: action, camera movement, lighting, sounds or dialogue. For processes such as cooking, give the exact next step and ingredient in the correct order. Each shot continues directly from the previous one; no new places or characters unless the user asked for a scene change.${hasImage ? ' The first shot starts from the user\'s uploaded image.' : ''}`;
  const raw = await llm(sys, v.prompt);
  const p = JSON.parse(raw.slice(raw.indexOf('{'), raw.lastIndexOf('}') + 1));
  if (!Array.isArray(p.shots) || !p.shots.length || !p.bible) throw new Error('Planner returned an invalid plan');
  while (p.shots.length < n) p.shots.push('Continue the previous action smoothly: ' + p.shots.at(-1));
  p.shots.length = n;
  return p;
}

const dataUri = f => 'data:image/png;base64,' + fs.readFileSync(f).toString('base64');

async function fal(model, body) {
  const H = { authorization: 'Key ' + E.FAL_KEY, 'content-type': 'application/json' };
  const r = await fetch('https://queue.fal.run/' + model, { method: 'POST', headers: H, body: JSON.stringify(body) });
  if (!r.ok) throw new Error('fal ' + r.status + ': ' + (await r.text()).slice(0, 300));
  const j = await r.json();
  for (;;) {
    await sleep(4000);
    const s = await (await fetch(j.status_url, { headers: H })).json();
    if (s.status === 'COMPLETED') break;
    if (s.status !== 'IN_QUEUE' && s.status !== 'IN_PROGRESS') throw new Error('fal job failed: ' + JSON.stringify(s).slice(0, 300));
  }
  const out = await (await fetch(j.response_url, { headers: H })).json();
  if (!out.video?.url) throw new Error('fal returned no video: ' + JSON.stringify(out).slice(0, 300));
  return Buffer.from(await (await fetch(out.video.url)).arrayBuffer());
}

async function genClip(prompt, img, v) {
  if (PROVIDER === 'local') {
    const r = await fetch(E.LOCAL_URL.replace(/\/$/, '') + '/generate', {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ prompt, image: img ? fs.readFileSync(img).toString('base64') : null, seconds: SHOT, aspect: v.aspect })
    });
    if (!r.ok) throw new Error('Local worker ' + r.status + ': ' + (await r.text()).slice(0, 300));
    return Buffer.from(await r.arrayBuffer());
  }
  const model = img ? (E.FAL_I2V_MODEL || 'fal-ai/wan/v2.2-a14b/image-to-video') : (E.FAL_T2V_MODEL || 'fal-ai/wan/v2.2-a14b/text-to-video');
  return fal(model, { prompt, aspect_ratio: v.aspect, ...(img && { image_url: dataUri(img) }) });
}

function dims(v) {
  const s = { '720p': 720, '1080p': 1080, '4K': 2160 }[v.quality], [a, b] = v.aspect.split(':').map(Number);
  const f = x => Math.round(x / 2) * 2;
  return a > b ? [f(s * a / b), s] : a < b ? [s, f(s * b / a)] : [s, s];
}

async function process_(v) {
  const d = dir(v.id), upd = (o) => { Object.assign(v, o); save(); };
  try {
    if (!v.plan) { upd({ status: 'planning', error: null }); const p = await plan(v, fs.existsSync(path.join(d, 'input.png'))); upd({ plan: p, title: v.titleSet ? v.title : p.title || v.title }); }
    const N = v.plan.shots.length;
    upd({ status: 'generating', error: null, progress: { done: 0, total: N } });
    for (let i = 0; i < N; i++) {
      const clip = path.join(d, `shot${i}.mp4`), frame = path.join(d, `frame${i}.png`);
      if (!fs.existsSync(clip)) {
        const img = i === 0 ? (fs.existsSync(path.join(d, 'input.png')) ? path.join(d, 'input.png') : null) : path.join(d, `frame${i - 1}.png`);
        fs.writeFileSync(clip, await genClip(`${v.plan.bible}\n\nShot ${i + 1} of ${N}: ${v.plan.shots[i]}`, img, v));
      }
      if (!fs.existsSync(frame) && i < N - 1) await run('ffmpeg', ['-y', '-sseof', '-0.2', '-i', clip, '-frames:v', '1', '-update', '1', frame]);
      upd({ progress: { done: i + 1, total: N } });
    }
    upd({ status: 'stitching' });
    const [w, h] = dims(v);
    fs.writeFileSync(path.join(d, 'list.txt'), v.plan.shots.map((_, i) => `file '${path.join(d, `shot${i}.mp4`)}'`).join('\n'));
    await run('ffmpeg', ['-y', '-f', 'concat', '-safe', '0', '-i', path.join(d, 'list.txt'), '-vf', `scale=${w}:${h}:force_original_aspect_ratio=increase:flags=lanczos,crop=${w}:${h},setsar=1`, '-r', '24', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-c:a', 'aac', path.join(d, 'final.mp4')]);
    upd({ status: 'done' });
  } catch (e) { console.error(e); upd({ status: 'failed', error: e.message }); }
}

const app = express();
if (!E.APP_PASSWORD) console.warn('WARNING: APP_PASSWORD is not set. Anyone with the link can use this app and your API keys.');
app.use((req, res, next) => {
  if (!E.APP_PASSWORD) return next();
  const [u, ...pw] = Buffer.from((req.headers.authorization || '').slice(6), 'base64').toString().split(':');
  const ok = pw.join(':').length === E.APP_PASSWORD.length && crypto.timingSafeEqual(Buffer.from(pw.join(':')), Buffer.from(E.APP_PASSWORD));
  if (ok) return next();
  res.set('WWW-Authenticate', 'Basic realm="Lumen"').status(401).send('Password required');
});
const up = multer({ dest: path.join(ROOT, 'tmp'), limits: { fileSize: 15e6 } });
app.use(express.json());
app.use(express.static('public'));
app.use('/files', express.static(VID));

app.get('/api/config', (_, res) => res.json({ missing: missing(), provider: PROVIDER, maxMinutes: MAX_SEC / 60, shotSeconds: SHOT }));
app.get('/api/videos', (_, res) => res.json([...db].reverse().map(({ plan, ...v }) => v)));

app.post('/api/videos', up.single('image'), async (req, res) => {
  const m = missing();
  if (m.length) return res.status(503).json({ error: 'Not configured. Missing: ' + m.join(', ') });
  const { prompt = '', quality = '720p', aspect = '16:9' } = req.body, duration = Math.round(+req.body.duration);
  if (prompt.trim().length < 10) return res.status(400).json({ error: 'Describe your video in at least a sentence.' });
  if (!(duration >= 30 && duration <= MAX_SEC)) return res.status(400).json({ error: `Duration must be 30 seconds to ${MAX_SEC / 60} minutes.` });
  if (!['720p', '1080p', '4K'].includes(quality) || !['16:9', '9:16', '1:1'].includes(aspect)) return res.status(400).json({ error: 'Invalid quality or format.' });
  const id = crypto.randomUUID(); fs.mkdirSync(dir(id), { recursive: true });
  try { if (req.file) await run('ffmpeg', ['-y', '-i', req.file.path, '-frames:v', '1', path.join(dir(id), 'input.png')]); }
  catch (e) { return res.status(400).json({ error: 'Could not read that image. ' + e.message }); }
  finally { if (req.file) fs.rm(req.file.path, () => {}); }
  const v = { id, title: prompt.trim().slice(0, 48), titleSet: false, prompt: prompt.trim(), duration, quality, aspect, status: 'queued', progress: { done: 0, total: Math.ceil(duration / SHOT) }, error: null, createdAt: Date.now(), plan: null };
  db.push(v); save(); process_(v);
  res.status(201).json(v);
});

const find = (req, res) => db.find(v => v.id === req.params.id) || (res.status(404).json({ error: 'Not found' }), null);
app.patch('/api/videos/:id', (req, res) => { const v = find(req, res); if (!v) return; const t = String(req.body.title || '').trim().slice(0, 100); if (!t) return res.status(400).json({ error: 'Title required' }); v.title = t; v.titleSet = true; save(); res.json({ ok: true }); });
app.delete('/api/videos/:id', (req, res) => { const v = find(req, res); if (!v) return; db = db.filter(x => x !== v); save(); fs.rmSync(dir(v.id), { recursive: true, force: true }); res.json({ ok: true }); });
app.post('/api/videos/:id/resume', (req, res) => {
  const v = find(req, res); if (!v) return;
  if (v.status !== 'failed') return res.status(400).json({ error: 'Only failed videos can be resumed.' });
  const m = missing(); if (m.length) return res.status(503).json({ error: 'Not configured. Missing: ' + m.join(', ') });
  v.status = 'queued'; save(); process_(v); res.json({ ok: true });
});

app.listen(PORT, () => console.log(`Lumen running at http://localhost:${PORT}`));
