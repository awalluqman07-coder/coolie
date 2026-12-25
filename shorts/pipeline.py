#!/usr/bin/env python3
"""Reusable vertical-short pipeline: story.json + footage -> output/final.mp4

  python shorts/pipeline.py shorts/stories/<name> [voice|align|edit|check|all]

story.json: voice, rate, lines[], shots[], optional music_file, max_words
  lines   spoken text; {spoken words|shown on screen} swaps caption text, e.g. {fifty-two|52}
  shots   at: first words the shot starts on | src: file in footage/ | in: seconds (video)
          mode: crop (default) or blur | x,y: crop focus 0-1 | zoom: [start,end]
          crop: [x,y,w,h] source pixels, applied first (removes borders) | label: on-screen note
Every src needs a row in the story's sources.csv, or the edit refuses to run.
"""
import os; os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
import asyncio, csv, difflib, json, os, re, subprocess as sp, sys
from pathlib import Path
import numpy as np, soundfile as sf
from PIL import Image, ImageFont

W, H, FPS, SR = 1080, 1920, 30, 48000
ROOT = Path(__file__).resolve().parent.parent
FOOT = ROOT / 'footage'
SAFE_L, SAFE_R, CAP_Y = 60, 170, 1290          # right edge and bottom 20% (y>1536) stay clear
FIELDS = ['file', 'URL', 'creator', 'license', 'credit required', 'real event or illustrative']
norm = lambda s: re.sub(r"[^a-z0-9]", '', s.lower())
def run(*a):
    r = sp.run([str(x) for x in a], capture_output=True, text=True)
    if r.returncode: sys.exit(f'{a[0]} failed:\n{r.stderr[-1500:]}')
    return r
def probe(p): return float(run('ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', p).stdout)

class Story:
    def __init__(s, d):
        s.dir = Path(d).resolve(); s.j = json.loads((s.dir / 'story.json').read_text())
        s.work = s.dir / 'work'; s.work.mkdir(exist_ok=True)
        s.out = ROOT / 'output'; s.out.mkdir(exist_ok=True)
    def tokens(s):
        """[(display, [spoken words], ends_phrase)]"""
        t = []
        for line in s.j['lines']:
            for m in re.finditer(r'\{([^|}]+)\|([^}]+)\}(\S*)|(\S+)', line):
                if m[1]: t.append([m[2] + m[3], re.split(r'[\s-]+', m[1]), False])
                else: t.append([m[4], [w for w in m[4].split('-') if norm(w)], False])
                t[-1][2] = t[-1][0].rstrip('"\'')[-1] in '.,?!'
            t[-1][2] = True
        return t
    def spoken(s): return re.sub(r'\{([^|}]+)\|[^}]+\}', r'\1', ' '.join(s.j['lines']))

def env_key(name):
    if os.environ.get(name): return os.environ[name]
    p = ROOT / '.env'
    if p.exists():
        for l in p.read_text().splitlines():
            if l.startswith(name + '='): return l.split('=', 1)[1].strip().strip('"\'')

def kokoro(st, out):
    """Kokoro-82M (Apache 2.0), runs offline. Reads line by line with a short pause between lines."""
    from kokoro_onnx import Kokoro
    m = ROOT / 'shorts' / 'models'
    if not (m / 'kokoro-v1.0.onnx').exists(): sys.exit('STOP: Kokoro model files missing, see shorts/README.md')
    k = Kokoro(str(m / 'kokoro-v1.0.onnx'), str(m / 'voices-v1.0.bin')); v = st.j['voice'].split(':', 1)[1]; o = []
    for l in st.j['lines']:
        a, sr = k.create(re.sub(r'\{([^|}]*)\|[^}]*\}', r'\1', l), voice=v, speed=st.j.get('speed', 1.0), lang='en-gb' if v[0] == 'b' else 'en-us')
        i = np.where(np.abs(a) > .01)[0]; o += [a[max(0, i[0] - 600):i[-1] + 1800], np.zeros(int(sr * st.j.get('gap', .3)), a.dtype)]
    sf.write(out, np.concatenate(o[:-1]), sr)

def voice(st):
    mp3, key = st.work / 'voice.mp3', env_key('ELEVENLABS_API_KEY')
    if st.j.get('voice', '').startswith('kokoro:'):
        mp3 = st.work / 'voice_raw.wav'; kokoro(st, mp3)
    elif key:
        import urllib.request
        vid = st.j.get('elevenlabs_voice', 'pNInz6obpgDQGcFmaJgB')
        r = urllib.request.Request(f'https://api.elevenlabs.io/v1/text-to-speech/{vid}',
            json.dumps({'text': st.spoken(), 'model_id': 'eleven_multilingual_v2'}).encode(),
            {'xi-api-key': key, 'Content-Type': 'application/json'})
        mp3.write_bytes(urllib.request.urlopen(r, timeout=120).read())
    else:
        import edge_tts
        asyncio.run(edge_tts.Communicate(st.spoken(), st.j.get('voice', 'en-US-ChristopherNeural'), rate=st.j.get('rate', '+0%'), proxy=os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')).save(str(mp3)))
    run('ffmpeg', '-y', '-i', mp3, '-af', 'silenceremove=start_periods=1:start_threshold=-45dB', '-ar', SR, '-ac', 1, st.work / 'voice.wav')
    print('voice', round(probe(st.work / 'voice.wav'), 2), 's')

def align(st, words=None):
    """Whisper word times mapped onto the approved script, so captions keep the script's spelling."""
    if words is None:
        from faster_whisper import WhisperModel
        w16 = st.work / 'voice16.wav'; run('ffmpeg', '-y', '-i', st.work / 'voice.wav', '-ar', 16000, '-ac', 1, w16)
        segs, _ = WhisperModel(st.j.get('whisper', 'base.en'), device='cpu', compute_type='int8').transcribe(
            sf.read(w16, dtype='float32')[0], word_timestamps=True, initial_prompt=st.spoken())
        words = [(w.word, w.start, w.end) for s in segs for w in s.words]
    heard = [(norm(p), a + (b - a) * i / len(ps), a + (b - a) * (i + 1) / len(ps))
             for w, a, b in words for ps in [[p for p in re.split(r'[\s-]+', w) if norm(p)]] for i, p in enumerate(ps)]
    tk = st.tokens(); flat = [(norm(w), i) for i, t in enumerate(tk) for w in t[1]]
    T = [None] * len(flat); hit = 0
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, [f[0] for f in flat], [h[0] for h in heard], autojunk=False).get_opcodes():
        if op == 'equal':
            for k in range(a1 - a0): T[a0 + k] = heard[b0 + k][1:]; hit += 1
        elif op == 'replace':   # e.g. Whisper wrote "120": share its span across the script words
            s, e = heard[b0][1], heard[b1 - 1][2]
            for k in range(a1 - a0): T[a0 + k] = (s + (e - s) * k / (a1 - a0), s + (e - s) * (k + 1) / (a1 - a0))
    for i, t in enumerate(T):
        if t is None:
            p = T[i - 1][1] if i else 0.; n = next((x[0] for x in T[i + 1:] if x), p + .2); T[i] = (p, max(n, p + .05))
    out = []
    for i, t in enumerate(tk):
        ix = [k for k, f in enumerate(flat) if f[1] == i]
        out.append(dict(w=t[0], a=round(T[ix[0]][0], 3), b=round(T[ix[-1]][1], 3), end=t[2], spoken=[norm(x) for x in t[1]]))
    (st.work / 'words.json').write_text(json.dumps(out, indent=0))
    print(f'align: {hit}/{len(flat)} script words matched exactly by Whisper')

def captions(st, ws, dur):
    fp = run('fc-match', '-f', '%{file}', st.j.get('font', 'Inter Display:weight=210')).stdout
    fam = run('fc-match', '-f', '%{family[0]}', st.j.get('font', 'Inter Display:weight=210')).stdout
    base = 96; box = W - SAFE_L - SAFE_R; cx = SAFE_L + box // 2
    groups, g = [], []
    for w in ws:
        g.append(w)
        if w['end'] or len(g) >= st.j.get('max_words', 3): groups.append(g); g = []
    if g: groups.append(g)
    i = 1                                          # avoid lonely one-word captions
    while i < len(groups):
        if len(groups[i]) == 1 and len(groups[i - 1]) <= 3 and not groups[i - 1][-1]['end']: groups[i - 1] += groups.pop(i)
        else: i += 1
    ts = lambda t: f'{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}'
    L = [f'[Script Info]\nPlayResX: {W}\nPlayResY: {H}\nWrapStyle: 2\nScaledBorderAndShadow: yes\n\n[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,OutlineColour,BackColour,Bold,BorderStyle,Outline,Shadow,Alignment\n'
         f'Style: C,{fam},{base},&H00FFFFFF,&H00101010,&H80000000,-1,1,7,3,5\nStyle: L,{fam},54,&H00FFFFFF,&H00101010,&H80000000,-1,1,5,0,7\n\n[Events]\nFormat: Layer,Start,End,Style,Text']
    for gi, g in enumerate(groups):
        txt = [w['w'].upper() for w in g]; size = base
        def width(s, z): return ImageFont.truetype(fp, z).getlength(s)
        lines = [txt]
        if width(' '.join(txt), size) > box and len(txt) > 1:
            k = min(range(1, len(txt)), key=lambda k: max(width(' '.join(txt[:k]), size), width(' '.join(txt[k:]), size))); lines = [txt[:k], txt[k:]]
        while max(width(' '.join(l), size) for l in lines) > box: size -= 2
        stop = groups[gi + 1][0]['a'] if gi + 1 < len(groups) else dur
        stop = min(stop, g[-1]['b'] + .6)
        for wi, w in enumerate(g):
            a = w['a']; b = g[wi + 1]['a'] if wi + 1 < len(g) else stop
            n = 0; o = []
            for l in lines:
                r = []
                for x in l: r.append((r'{\c&H2BD4FF&}' + x + r'{\c&HFFFFFF&}') if n == wi else x); n += 1
                o.append(' '.join(r))
            L.append(f'Dialogue: 1,{ts(a)},{ts(max(b, a + .04))},C,{{\\pos({cx},{CAP_Y})\\fs{size}}}' + r'\N'.join(o))
    return L, ts

def licensed(st):
    rows = {r['file']: r for r in csv.DictReader(open(st.dir / 'sources.csv'))}
    for s in st.j['shots']:
        r = rows.get(s['src'])
        if not r or not all((r.get(f) or '').strip() for f in FIELDS): sys.exit(f"STOP: {s['src']} has no complete sources.csv row")
        if 'illustrative' in r[FIELDS[5]].lower() and 'illustrative' not in s.get('label', '').lower(): sys.exit(f"STOP: {s['src']} is illustrative but the shot has no label")
        if re.search(r'\b(NC|ND)\b', r['license']): sys.exit(f"STOP: {s['src']} license forbids commercial use or edits")

def starts(st, ws, dur):
    flat = [(x, w['a']) for w in ws for x in w['spoken']]; pos, t = 0, []
    for s in st.j['shots']:
        q = [norm(x) for x in re.split(r'[\s-]+', s['at']) if norm(x)]
        k = next((i for i in range(pos, len(flat)) if [f[0] for f in flat[i:i + len(q)]] == q), None)
        if k is None: sys.exit(f"STOP: shot phrase not found in order: {s['at']}")
        t.append(flat[k][1]); pos = k + 1
    t[0] = 0.; return [round(x * FPS) for x in t] + [round(dur * FPS)]

def shot(st, i, s, n):
    src = FOOT / s['src']; o = st.work / f'shot{i:02d}.mp4'; z0, z1 = s.get('zoom', [1.0, 1.06]); still = src.suffix.lower() in ('.jpg', '.jpeg', '.png')
    key = json.dumps([{k: x for k, x in s.items() if k not in ('at', 'label')}, n, src.stat().st_size]); kf = o.with_suffix('.key')
    if o.exists() and kf.exists() and kf.read_text() == key: return o
    pre = ('crop={2}:{3}:{0}:{1},'.format(*s['crop']) if s.get('crop') else '') + s.get('filter', '') + (',' if s.get('filter') else '')
    inp = ['-loop', 1, '-framerate', FPS, '-i', src] if still else ['-ss', s.get('in', 0), '-i', src]
    z = f"zoompan=z='{z0}+({z1}-{z0})*on/{n}':x='(iw-iw/zoom)*{s.get('x', .5)}':y='(ih-ih/zoom)*{s.get('y', .5)}':d=1:s={W}x{H}:fps={FPS}"
    if s.get('mode') == 'blur':
        fc = f"[0:v]{pre}fps={FPS},split[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=28:2,eq=brightness=-0.12[bg];[b]scale={W}:-2:flags=lanczos[fg];[bg][fg]overlay=0:(H-h)*{s.get('fy', .38)},setsar=1,{z}[v]"
    else:
        fc = f"[0:v]{pre}fps={FPS},scale={W*1.5:.0f}:{H*1.5:.0f}:force_original_aspect_ratio=increase:flags=lanczos,crop={W*1.5:.0f}:{H*1.5:.0f}:(iw-ow)*{s.get('x', .5)}:(ih-oh)*{s.get('y', .5)},setsar=1,{z}[v]"
    run('ffmpeg', '-y', '-loglevel', 'error', *inp, '-filter_complex', fc, '-map', '[v]', '-frames:v', n, '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', 14, '-pix_fmt', 'yuv420p', o)
    got = int(run('ffprobe', '-v', 'error', '-count_packets', '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', o).stdout.strip().strip(','))
    if got < n: sys.exit(f"STOP: {s['src']} ran out of footage at shot {i} ({got}/{n} frames)")
    kf.write_text(key); return o

def score(dur, seed=3):
    """Original generated ambient bed (no third-party music, so nothing to license)."""
    from scipy.signal import butter, sosfilt
    rng = np.random.default_rng(seed); N = int(dur * SR); t = np.arange(N) / SR; o = np.zeros((N, 2)); L = 4.8
    ch = [(33, [57, 60, 64]), (29, [53, 57, 60]), (38, [57, 62, 65]), (28, [56, 59, 64])]
    for c in range(int(dur / L) + 1):
        b, ns = ch[c % 4]; a = c * L; e = np.clip((t - a + 1) / 1.6, 0, 1) * np.clip((a + L + 1.2 - t) / 1.6, 0, 1); ix = e > 0
        for m in ns:
            for k in range(4):
                f = 440 * 2 ** ((m - 69) / 12) * 2 ** ((k - 1.5) * 5 / 1200); x = sum(np.sin(6.283 * f * h * t[ix] + k * h) / h ** 1.2 for h in range(1, 8)) * e[ix] * .05
                o[ix, 0] += x * (1 - k * .2); o[ix, 1] += x * (.4 + k * .2)
        o[ix] += (np.sin(6.283 * 440 * 2 ** ((b - 69) / 12) * t[ix]) * e[ix] * .22)[:, None]
    beat = .8; p = t % beat; o += ((np.sin(6.283 * (52 * p + 1.4 * (1 - np.exp(-22 * p)))) * np.exp(-p * 9)) * .20 * np.clip(t / 12, .35, 1))[:, None]
    o = sosfilt(butter(2, 1500, fs=SR, output='sos'), o, axis=0) + sosfilt(butter(2, 500, fs=SR, output='sos'), rng.standard_normal((N, 2)), axis=0) * .02
    return o / np.abs(o).max() * .5

def edit(st):
    licensed(st); ws = json.loads((st.work / 'words.json').read_text()); vd = probe(st.work / 'voice.wav')
    dur = round((max(vd, ws[-1]['b']) + st.j.get('tail', .12)) * FPS) / FPS; fr = starts(st, ws, dur)
    print('duration', round(dur, 2), 'shot lengths', [round((b - a) / FPS, 1) for a, b in zip(fr, fr[1:])])
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as ex: parts = list(ex.map(lambda a: shot(st, a[0], a[1], fr[a[0] + 1] - fr[a[0]]), enumerate(st.j['shots'])))
    (st.work / 'list.txt').write_text(''.join(f"file '{p}'\n" for p in parts))
    L, ts = captions(st, ws, dur)
    for s, a, b in zip(st.j['shots'], fr, fr[1:]):
        if s.get('label'): L.append(f"Dialogue: 2,{ts(a / FPS)},{ts(b / FPS)},L,{{\\pos(60,250)}}{s['label']}")
    (st.work / 'cap.ass').write_text('\n'.join(L))
    if st.j.get('music_file'): mus = st.dir / st.j['music_file']
    else: mus = st.work / 'music.wav'; sf.write(mus, score(dur), SR)
    mix = st.work / 'mix.wav'
    run('ffmpeg', '-y', '-i', st.work / 'voice.wav', '-stream_loop', -1, '-i', mus, '-filter_complex',
        f"[0:a]highpass=f=75,acompressor=threshold=-20dB:ratio=2.5:attack=8:release=120,loudnorm=I=-16:TP=-2,aresample={SR},apad,atrim=0:{dur},aformat=channel_layouts=stereo,asplit[v][k];"
        f"[1:a]aresample={SR},atrim=0:{dur},loudnorm=I=-29:TP=-6,aresample={SR},afade=t=in:d=0.3[m];[m][k]sidechaincompress=threshold=0.03:ratio=4:attack=25:release=350[d];[v][d]amix=inputs=2:normalize=0[o]",
        '-map', '[o]', '-ar', SR, mix)
    lufs = lambda p: float(re.findall(r'I:\s+(-?[\d.]+) LUFS', sp.run(['ffmpeg', '-hide_banner', '-i', str(p), '-af', 'ebur128', '-f', 'null', '-'], capture_output=True, text=True).stderr)[-1])
    gain = -14 - lufs(mix)
    run('ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', 0, '-i', st.work / 'list.txt', '-i', mix, '-vf', f"ass={st.work / 'cap.ass'}",
        '-af', f'volume={gain}dB,aresample=192000,alimiter=limit=0.84:level=0,aresample={SR}', '-c:v', 'libx264', '-preset', 'medium', '-crf', 19, '-maxrate', '12M', '-bufsize', '24M', '-r', FPS,
        '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-t', dur, '-movflags', '+faststart', st.out / 'final.mp4')
    rows = list(csv.DictReader(open(st.dir / 'sources.csv')))
    with open(st.out / 'sources.csv', 'w', newline='') as f: w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows({k: r[k] for k in FIELDS} for r in rows)
    print('final loudness', lufs(st.out / 'final.mp4'), 'LUFS')

def check(st):
    f = st.out / 'final.mp4'; d = probe(f); o = st.work / 'check'; o.mkdir(exist_ok=True); [p.unlink() for p in o.glob('*.jpg')]
    run('ffmpeg', '-y', '-loglevel', 'error', '-i', f, '-vf', 'fps=1/2,scale=360:-2', o / 'f%03d.jpg')
    ims = [Image.open(p) for p in sorted(o.glob('f*.jpg'))]; c = 7; s = Image.new('RGB', (360 * c, 640 * -(-len(ims) // c)))
    for i, m in enumerate(ims): s.paste(m, (360 * (i % c), 640 * (i // c)))
    s.save(o / 'sheet.jpg')
    e = sp.run(['ffmpeg', '-hide_banner', '-i', str(f), '-vf', 'blackdetect=d=0.1:pix_th=0.08', '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr
    print('duration', round(d, 2), '| in 40-55s:', 40 <= d <= 55); print('black:', re.findall(r'black_start.*', e) or 'none'); print(re.findall(r'(?:I|Peak):\s+\S+ \S+', e)[-2:])
    print(run('ffprobe', '-v', 'error', '-show_entries', 'stream=codec_name,width,height,r_frame_rate', '-of', 'csv=p=0', f).stdout, 'sheet:', o / 'sheet.jpg')

if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    st = Story(sys.argv[1]); step = sys.argv[2] if len(sys.argv) > 2 else 'all'
    for n, fn in (('voice', voice), ('align', align), ('edit', edit), ('check', check)):
        if step in (n, 'all'): fn(st)
