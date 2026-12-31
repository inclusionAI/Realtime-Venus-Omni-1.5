"""Run each item as a fresh native stream, keeping one model per device."""
import argparse
import os, sys, time, json, subprocess, fcntl, hashlib
from pathlib import Path as P
from venus_merged import merged_manifest
B,T,A,V,Z = [P(os.environ[x]) for x in "B T A V Z".split()]
import run_native as rn
from smoke_sample import SAMPLE, prediction
def read(f):return json.loads(f.read_bytes())
def save(f,value):
    tmp=f.with_suffix('.%d.tmp'%os.getpid())
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False))
    tmp.replace(f)
LABEL = '__VENUS_RUN_NAME_039__2fps'
PREDICTIONS = T/'full'/LABEL
ann={task:read(rn.VIS/'data/annotations'/(task+'.json')) for task in rn.ACTIVE_TASKS}
assert len(ann)==6 and sum(map(len,ann.values()))==800
def worker(card, smoke=False):
    engine, system = rn.load_native()
    assert f'Streaming unit duration: {1000//rn.FPS} ms.' in system
    save(T/f'engine_{rn.FPS}_{card}.json',dict(card=card,fps=rn.FPS,source=engine.source,tokenizer=engine.tokenizer_receipt,system=system))
    print('LOADED',rn.FPS,card,time.ctime(),flush=True)
    assignments = [SAMPLE] if smoke else read(T/'order.json')
    for task,i in assignments:
        target = V/'smoke'/LABEL if smoke else PREDICTIONS
        f=target/task/f'{i:04d}.json'
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists(): continue
        with f.with_suffix('.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if f.exists(): continue
            row=ann[task][i]
            pred=rn.predict(engine,system,task,row)
            assert pred['sample_id']==row['video'] and pred['dialog_history']
            assert all(u['time']==row.get('video_start_time',0)+(j+1)/rn.FPS for j,u in enumerate(pred['dialog_history']))
            pred.update(index=i,model=LABEL)
            save(f,pred)
            if not smoke:
                save(V/'full'/LABEL/task/f.name,pred)
            print('SAVED',time.ctime(),task,i,len(pred['dialog_history']),flush=True)
def active_cards():
    tool = os.getenv('VENUS_DEVICE_SMI', 'nvidia-smi')
    output = subprocess.check_output(
        [tool, '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader,nounits'],
        text=True, timeout=15,
    )
    (T/'devices_before.csv').write_text(output)
    selection = os.getenv('VISPEAK_DEVICES', os.getenv('CUDA_VISIBLE_DEVICES'))
    selected = None if selection is None else {int(card) for card in selection.split(',') if card.strip()}
    cards = [i for i, used, total in (map(int, row.split(',')) for row in output.splitlines())
             if (selected is None or i in selected) and used < 512 and total > 46000]
    if not cards:
        raise RuntimeError('ViSpeak requires an available device with at least 46,000 MiB of memory')
    return sorted(cards)

def main():
    proof = read(T/'CHECKPOINT_VERIFIED.json')
    if proof != merged_manifest(os.environ['W']):
        raise ValueError("The ViSpeak run is bound to a different checkpoint")
    cards = active_cards()
    for task,rows in ann.items():
        copy = rn.DATA / 'annotations' / (task + '.json')
        if copy.exists() and rows != read(copy):
            raise ValueError(f'Media annotations do not match ViSpeak for {task}')
        assert len(set(v['video'] for v in rows))==len(rows)
        for directory in (PREDICTIONS, V/'full'/LABEL):
            (directory/task).mkdir(parents=True, exist_ok=True)
    order=[(t,i) for t in ann for i in range(len(ann[t]))]
    order.sort(key=lambda a:ann[a[0]][a[1]].get('video_start_time',0)-ann[a[0]][a[1]]['conversations'][-1]['timespan'][1])
    order.remove(('Gesture_Understanding',0))
    order.insert(0,('Gesture_Understanding',0))
    save(T/'order.json',order)
    save(Z/'INPUTS.json',dict(tasks={t:len(r) for t,r in ann.items()},videos=len({x['video'] for rows in ann.values() for x in rows}),annotation_hashes={t:hashlib.sha256((rn.VIS/'data/annotations'/(t+'.json')).read_bytes()).hexdigest() for t in ann},fps=[rn.FPS]))
    def count_predictions():
        return sum(1 for _ in PREDICTIONS.glob('*/????.json'))

    processes = {}

    def start_worker(card):
        with (T/f'w{card}.log').open('a') as logfile:
            process = subprocess.Popen(
                [sys.executable, '-Bu', __file__, '--worker', str(card)],
                env=worker_environment(card),
                stdout=logfile, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            )
        processes[card] = process
        print(time.ctime(), 'START', rn.FPS, card, process.pid, flush=True)
        return process

    if count_predictions() < len(order):
        pilot = start_worker(cards[0])
        while count_predictions() == 0:
            if pilot.poll() is not None:
                raise RuntimeError('The ViSpeak pilot exited before saving results')
            time.sleep(2)
        for card in cards[1:]:
            if count_predictions() >= len(order):
                break
            start_worker(card)
            time.sleep(.55)

    while True:
        running = [card for card, process in processes.items() if process.poll() is None]
        failed = [card for card, process in processes.items() if process.poll() not in (0, None)]
        state = dict(fps2=count_predictions(), active=running, failed=failed, ts=time.time())
        save(Z/'progress.json', state)
        print(time.ctime(), state, flush=True)
        if not running:
            break
        time.sleep(10)

    if failed or state['fps2'] != len(order):
        raise RuntimeError(f'Incomplete ViSpeak inference: {state}')
    for prediction in PREDICTIONS.glob('*/????.json'):
        other = V/'full'/LABEL/prediction.parent.name/prediction.name
        if not other.exists():
            save(other, read(prediction))
        assert other.read_bytes() == prediction.read_bytes()
    engines = [read(path) for path in sorted(T.glob(f'engine_{rn.FPS}_*.json'))]
    save(V/'INFERENCE_COMPLETE.json', dict(state, engines=engines))
    print('INFERENCE_COMPLETE', flush=True)


def worker_environment(card):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), HF_HOME=str(T/f'hf{card}'))


def smoke():
    if read(T / 'CHECKPOINT_VERIFIED.json') != merged_manifest(os.environ['W']):
        raise ValueError("The ViSpeak smoke run is bound to a different checkpoint")
    card = active_cards()[0]
    subprocess.run([sys.executable, '-Bu', __file__, '--smoke-worker', str(card)],
                   env=worker_environment(card), check=True)
    prediction(V / 'smoke', LABEL)
    print('SMOKE_COMPLETE ViSpeak 2 FPS / 500 ms', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run ViSpeak at 2 FPS with 500 ms units.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--worker', type=int, metavar='DEVICE', help=argparse.SUPPRESS)
    mode.add_argument('--smoke-worker', type=int, metavar='DEVICE', help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.smoke:
        smoke()
    elif options.smoke_worker is not None:
        worker(options.smoke_worker, smoke=True)
    elif options.worker is not None:
        worker(options.worker)
    else:
        main()
