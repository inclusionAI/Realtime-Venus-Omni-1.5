"""Capture a shard of Omni-Life r3.4 using a checkpoint's native MiniCPM Duplex."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import types
import wave
import zlib


SAMPLE_RATE = 16_000
SEED = 20261008
MAX_SPEAK_TOKENS = 20
PROTOCOL = 'omnilife_r34_zh_native_duplex_source_only'
TEMPLATE_SHA256 = '__VENUS_SHA256_084__'
CODE = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def atomic_write(path, content):
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.write_text(content, encoding='utf-8')
    temp.replace(path)


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def read_catalog(path):
    with path.open(encoding='utf-8') as file:
        rows = [json.loads(line) for line in file if line.strip()]
    ids = [row['case_id'] for row in rows]
    if not ids or len(set(ids)) != len(ids) or any(not re.fullmatch(r'[\w.-]+', x) for x in ids):
        raise ValueError('Catalog must contain nonempty, unique, filename-safe case IDs')
    for row in rows:
        if not row['task'].strip() or not Path(row['video_path']).is_absolute():
            raise ValueError(f"Invalid task or source path for {row['case_id']}")
        if not all(math.isfinite(row[k]) and row[k] > 0 for k in ('media_end_s', 'annotation_end_s')):
            raise ValueError(f"Invalid annotation clock for {row['case_id']}")
    return rows


def load_audio(path, expected_hash, expected_samples):
    path = Path(path)
    if sha(path) != expected_hash:
        raise ValueError(f'Task WAV identity mismatch: {path}')
    with wave.open(str(path), 'rb') as file:
        if (file.getframerate(), file.getnchannels(), file.getsampwidth(), file.getnframes()) != (
            SAMPLE_RATE, 1, 2, expected_samples
        ):
            raise ValueError(f'Unexpected task WAV format or length: {path}')
        pcm = file.readframes(expected_samples)
    if len(pcm) != 2 * expected_samples or not pcm:
        raise ValueError(f'Incomplete task WAV: {path}')
    return pcm


def decode_media(row, folder, ffmpeg, ffprobe):
    path = Path(row['video_path'])
    if 'video_size' in row and path.stat().st_size != row['video_size']:
        raise ValueError(f'Source media size mismatch: {path}')
    hasher = hashlib.sha256()
    crc = 0
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            hasher.update(block)
            crc = zlib.crc32(block, crc)
    media_sha = hasher.hexdigest()
    if ((row.get('media_sha256') and media_sha != row['media_sha256'])
            or (row.get('video_crc32') and f'{crc:08x}' != row['video_crc32'])):
        raise ValueError(f'Source media identity mismatch: {path}')
    streams = json.loads(subprocess.check_output([
        ffprobe, '-v', 'error', '-show_entries', 'stream=codec_type,start_time:format=duration,start_time',
        '-of', 'json', str(path),
    ]))
    # Keep the first decoded image in each source-time bucket and retain its PTS.
    selector = r'select=isnan(prev_selected_t)+gt(floor(2*t)\,floor(2*prev_selected_t)),showinfo'
    scan = subprocess.run([
        ffmpeg, '-nostdin', '-y', '-v', 'info', '-threads', '2', '-i', str(path), '-an',
        '-vf', selector, '-fps_mode', 'passthrough', '-threads', '2', '-q:v', '2',
        str(folder / 'frame-%05d.jpg'),
    ], check=True, capture_output=True, text=True)
    times = [float(value) for value in re.findall(r'\bpts_time:([0-9.e+-]+)', scan.stderr)]
    if not times or times != sorted(set(times)) or times[0] < 0:
        raise ValueError(f'Invalid source frame timestamps: {path}')
    frames = [{'file': p.name, 'pts_sec': t}
              for p, t in zip(sorted(folder.glob('frame-*.jpg')), times, strict=True)]
    audio_path = folder / 'audio.s16le'
    samples = 0
    if any(stream['codec_type'] == 'audio' for stream in streams['streams']):
        subprocess.run([
            ffmpeg, '-nostdin', '-y', '-v', 'error', '-threads', '2', '-i', str(path), '-map', '0:a:0',
            '-ac', '1', '-af', f'aresample={SAMPLE_RATE}:first_pts=0', '-f', 's16le', str(audio_path),
        ], check=True, capture_output=True)
        size = audio_path.stat().st_size
        if size % 2:
            raise ValueError(f'Unaligned PCM16 bytes in {path}')
        samples = size // 2
    manifest = {
        'source_sha256': media_sha, 'frames': frames,
        'audio_file': audio_path.name if samples else None,
        'audio_present': bool(samples), 'audio_samples': samples,
        'audio_sha256': sha(audio_path) if samples else None,
        'duration_sec': max(float(streams['format']['duration']), samples / SAMPLE_RATE, times[-1]),
    }
    (folder / 'manifest.json').write_text(encode(manifest), encoding='utf-8')
    return manifest


class EmptySystem(str):
    """Supply an explicit empty native system body without invoking its default filler."""

    def __bool__(self):
        return True


class ReplyCapture:
    def __init__(self):
        self.replies = []
        self.task_replies = []
        self.current = None
        self.before_zero = None

    def flush(self):
        if self.current is not None and self.current['text'].strip():
            records = self.task_replies if self.before_zero else self.replies
            records.append(self.current)
        self.current = None

    def add(self, result, received):
        before_zero = received < 0
        if before_zero != self.before_zero:
            self.flush()
            self.before_zero = before_zero
        if result is None:
            return
        text = result.get('text', '')
        if text:
            if self.current is None and text.strip():
                self.current = {'text': '', 'start_s': received}
            if self.current is not None:
                self.current['text'] += text
                self.current['end_s'] = received
        if result['end_of_turn'] or result['is_listen']:
            self.flush()


def scoring_capture(row, replies):
    # Mirror the team reference make_capture() classification, including its
    # annotation rounding cap, and preserve all chronological post-video turns.
    video_end = min(row['media_end_s'], row['annotation_end_s'] + .25)
    records = []
    post = 0
    for reply in replies:
        record = {'text': reply['text'], 'end_s': reply['end_s'], 'start_s': reply['start_s']}
        if reply['start_s'] > video_end:
            post += 1
            record.update(phase='post_video', turn=post)
        else:
            record.update(phase='video', video_s=reply['start_s'])
        records.append(record)
    return dict(case_id=row['case_id'], capture_complete=True,
                eof_opportunity=bool(post), replies=records, capture_protocol=PROTOCOL)


def load_team_tail(benchmark):
    folder = benchmark / 'omnilife_protocol/adapters'
    package_name = '_omnilife_official_native_adapters'
    package = types.ModuleType(package_name)
    package.__path__ = [str(folder)]
    sys.modules[package_name] = package
    return importlib.import_module(f'{package_name}.venus_tail')


def replay(native, row, folder, media, args, system, task_pcm, team, reset, torch, np):
    from PIL import Image

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    reset(native)
    prepared_system = native.prepare(prefix_system_prompt=system)
    if prepared_system != '<|im_start|>system\n' + system + '<|im_end|>':
        raise RuntimeError('Native initialization changed the supplied system text')
    torch.cuda.synchronize()
    replies = ReplyCapture()
    clock = -len(task_pcm) / (2 * SAMPLE_RATE)
    steps = []
    pending_task_tail = b''
    source_frames = source_samples = task_samples = 0

    def audio_shortfall(reason):
        return 'audio not enough' in reason or '音频不足' in reason

    def step(phase, release, frames=(), pcm=None, task_count=0, source_count=0,
             observe=False, may_buffer_tail=False):
        nonlocal clock, source_frames, source_samples, task_samples
        if not frames and not pcm:
            raise ValueError('An Omni-Life generation step requires source media or task audio')
        started = time.monotonic()
        images = []
        for frame in frames:
            if frame['pts_sec'] > release:
                raise ValueError('Video frame was released before its source PTS')
            with Image.open(folder / frame['file']) as image:
                images.append(image.convert('RGB'))
        audio = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0 if pcm else None
        if len(pcm or b'') != 2 * (task_count + source_count):
            raise RuntimeError('Task/source audio accounting mismatch')
        observer = team.TerminalPrefillObservation(native, len(images)) if observe else None
        audio_index_before = native.audio_chunk_idx
        with observer if observer is not None else nullcontext():
            try:
                prefill = native.streaming_prefill(audio, images, None, 1, False)
            except RuntimeError as error:
                if not audio_shortfall(str(error)):
                    raise
                prefill = {'success': False, 'reason': str(error)}
        ok = prefill.get('success') is True
        if not ok:
            buffer = native.audio_buffer
            if (not may_buffer_tail or audio is None or not audio_shortfall(prefill.get('reason', ''))
                    or len(buffer) < audio.size or not np.array_equal(buffer[-audio.size:], audio)):
                raise RuntimeError(f'Native media prefill did not complete: {prefill}')
            result = None
        else:
            if native.pending_logits is None:
                raise RuntimeError('A successful native prefill did not produce decision logits')
            result = native.streaming_generate(prompt_wav_path=None, decode_mode='greedy',
                                              max_new_speak_tokens_per_chunk=MAX_SPEAK_TOKENS)
            if type(result['is_listen']) is not bool or (result['is_listen'] and result.get('text', '').strip()):
                raise RuntimeError('Native listen/speak receipt and returned text disagree')
            if result.get('audio_waveform') is not None and np.any(result['audio_waveform']):
                raise RuntimeError('Native text-only generation unexpectedly returned audible output')
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        clock = max(clock, release) + elapsed
        observation = observer.record if observer is not None else None
        if observation and not observation['terminal_frames_prefilled_to_kv']:
            raise RuntimeError('Terminal real frames were not observed in the native visual KV')
        audio_encoded = bool(audio is not None and native.audio_chunk_idx > audio_index_before)
        if task_count and phase == 'source' and not audio_encoded:
            raise RuntimeError('Buffered task-tail audio did not reach the native audio encoder')
        source_frames += len(images)
        source_samples += source_count
        task_samples += task_count
        steps.append(dict(
            phase=phase, release_s=release, receipt_s=clock, service_s=elapsed,
            frame_pts=[f['pts_sec'] for f in frames], source_samples=source_count, task_samples=task_count,
            native_audio_buffered_samples=len(native.audio_buffer), terminal_av_observation=observation,
            native_audio_encoded=audio_encoded,
            native_is_listen=result['is_listen'] if result is not None else None,
            native_end_of_turn=result['end_of_turn'] if result is not None else None,
            text=result.get('text', '') if result is not None else '', prefill=prefill,
        ))
        replies.add(result, clock)

    width = 2 * SAMPLE_RATE // args.fps
    for offset in range(0, len(task_pcm), width):
        clip = task_pcm[offset:offset + width]
        release = (offset + len(clip) - len(task_pcm)) / (2 * SAMPLE_RATE)
        needs_samples = native.processor.get_streaming_chunk_size()
        if (media['audio_present'] and native.audio_chunk_idx > 0
                and len(native.audio_buffer) + len(clip) // 2 < needs_samples):
            if offset + len(clip) != len(task_pcm):
                raise RuntimeError('Speech packet shortage occurred before the final packet')
            pending_task_tail = clip
        else:
            step('task', release, pcm=clip, task_count=len(clip) // 2, may_buffer_tail=len(clip) < width)

    for packet in team.terminal_av_packets(folder, chunk_s=1 / args.fps):
        original_pcm = packet['audio'] or b''
        task_tail = pending_task_tail if original_pcm else b''
        if task_tail:
            pending_task_tail = b''
        step('source', packet['send_at_s'], packet['frames'], task_tail + original_pcm or None,
             task_count=len(task_tail) // 2, source_count=len(original_pcm) // 2,
             observe=bool(packet.get('terminal_av_coalescing')), may_buffer_tail=0 < len(original_pcm) < width)
    replies.flush()
    if (pending_task_tail or task_samples != len(task_pcm) // 2 or source_frames != len(media['frames'])
            or source_samples != media['audio_samples']):
        raise RuntimeError('Incomplete source AV or task WAV packet delivery')
    if task_pcm and not any(s['task_samples'] and s['native_audio_encoded'] for s in steps):
        raise RuntimeError('Task WAV never reached a successful native prefill')

    result = scoring_capture(row, replies.replies)
    return dict(result, task_replies=replies.task_replies, steps=steps,
                source_frames=source_frames, source_pcm_samples=source_samples, task_pcm_samples=task_samples,
                native_pcm_samples_buffered_at_eof=len(native.audio_buffer),
                media_duration_s=media['duration_sec'], official_media_end_s=row['media_end_s'],
                source_sha256=media['source_sha256'], source_pcm_sha256=media['audio_sha256'],
                task_wav_sha256=row['task_wav_sha256'] if task_pcm else None,
                system_prompt_sha256=hashlib.sha256(system.encode()).hexdigest())


def run_worker(bind_model):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog', required=True, type=Path)
    p.add_argument('--ready', required=True, type=Path)
    p.add_argument('--run-name', required=True)
    p.add_argument('--mode', required=True, choices=('text', 'speech'))
    p.add_argument('--fps', required=True, type=int, choices=(2,))
    p.add_argument('--shards', required=True, type=int)
    p.add_argument('--shard-index', required=True, type=int)
    p.add_argument('--out-dir', required=True, type=Path)
    p.add_argument('--benchmark', default=CODE, type=Path)
    p.add_argument('--ffmpeg', default=os.getenv('VENUS_FFMPEG', 'ffmpeg'))
    p.add_argument('--ffprobe', default=os.getenv('VENUS_FFPROBE', 'ffprobe'))
    p.add_argument('--audio-device', default='native', choices=('native', 'cpu'))
    args = p.parse_args()
    if not 0 <= args.shard_index < args.shards:
        p.error('--shard-index must be between 0 and shards - 1')
    gate = json.loads(args.ready.read_text(encoding='utf-8'))
    rows = read_catalog(args.catalog)[args.shard_index::args.shards]
    if not rows:
        p.error('The assigned shard has no cases')
    template = b''
    team = load_team_tail(args.benchmark)
    if args.mode == 'text':
        path = args.benchmark / 'streaming-system-cf65a7b1.txt'
        if sha(path) != TEMPLATE_SHA256:
            raise ValueError('The team streaming template does not match its frozen digest')
        template = path.read_bytes()
        if template.count(b'{{USER_REQUEST}}') != 1:
            raise ValueError('The team streaming template must contain one user request placeholder')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases_dir = args.out_dir / 'cases'
    cases_dir.mkdir(exist_ok=True)
    with (args.out_dir / '.worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(
            role=gate['role'], checkpoint_sha256=gate['checkpoint_sha256'], run_name=args.run_name,
            catalog_sha256=sha(args.catalog), fps=args.fps, mode=args.mode, protocol=PROTOCOL,
            template_sha256=TEMPLATE_SHA256 if template else None, audio_device=args.audio_device,
            worker_sha256=sha(__file__), sources=str(args.benchmark.resolve()),
            ffmpeg=args.ffmpeg, ffprobe=args.ffprobe,
            shard=args.shard_index, shards=args.shards, cases=[row['case_id'] for row in rows],
        )
        binding = args.out_dir / 'binding.json'
        if binding.exists() and json.loads(binding.read_text()) != identity:
            raise RuntimeError('Existing shard artifacts have a different execution identity')
        if not binding.exists():
            atomic_write(binding, encode(identity) + '\n')

        targets = [cases_dir / f"{r['case_id']}.json" for r in rows]
        if not all(path.is_file() for path in targets):
            native, runtime, duration, reset, provenance, torch, np = bind_model(args, gate)
            atomic_write(args.out_dir / 'runtime.json', encode(runtime) + '\n')
            for number, (row, path) in enumerate(zip(rows, targets, strict=True), 1):
                if path.is_file():
                    continue
                task_pcm = b''
                if args.mode == 'speech':
                    task_pcm = load_audio(row['task_wav_path'], row['task_wav_sha256'], row['task_wav_samples'])
                    system = EmptySystem()
                else:
                    task_template = template.replace(b'{{USER_REQUEST}}', row['task'].encode()).decode()
                    system = duration + '\n\n' + task_template
                with tempfile.TemporaryDirectory(prefix='omnilife-source-') as local:
                    folder = Path(local)
                    media = decode_media(row, folder, args.ffmpeg, args.ffprobe)
                    capture = replay(native, row, folder, media, args, system, task_pcm, team, reset, torch, np)
                capture.update(role=gate['role'], input_mode=args.mode, fps=args.fps, run_name=args.run_name)
                atomic_write(path, encode(provenance.stamp_prediction(capture)) + '\n')
                print('OMNILIFE_CASE_DONE', row['case_id'], number, len(rows), flush=True)
        captures = []
        for row, path in zip(rows, targets, strict=True):
            capture = json.loads(path.read_text())
            if (capture['case_id'] != row['case_id'] or not capture['capture_complete'] or capture['fps'] != args.fps
                    or capture['role'] != gate['role'] or capture['input_mode'] != args.mode
                    or capture['run_name'] != args.run_name or capture.get('capture_protocol') != PROTOCOL):
                raise ValueError(f'Invalid existing capture receipt: {path}')
            captures.append(encode(capture))
        output = args.out_dir / 'captures.jsonl'
        atomic_write(output, '\n'.join(captures) + '\n')
        atomic_write(args.out_dir / 'COMPLETE.json', encode(dict(
            capture_count=len(captures), capture_sha256=sha(output), binding_sha256=sha(binding),
        )) + '\n')
