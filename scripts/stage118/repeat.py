"""New calibration and deployment IDs, same frozen policies and fixed arms."""
from evaluate import Trial,br,torch,gym,Path,json,sys,gzip,BASE,TASKS

@torch.inference_mode()
def main(i):
    torch.set_num_threads(1)
    assert 0<=i<256
    task=TASKS[(i//64)%2]
    seed=52+(i//8)%8
    group=('cal','deploy')[i//128]
    start=560000+10000*(i//64)+16*(i%8)
    cap=json.loads(Path('predictions.json').read_text())[f'{task}_{seed}']['cap']
    obj=br.load(task,seed)
    env=gym.make(br.TASKS[task][0])
    dest=Path('repeat/raw')/f'{group}_{i%128:03d}.jsonl.gz'
    assert not dest.exists()
    with gzip.open(dest.with_suffix('.part'),'wt') as g:
        for reset in range(start,start+16):
            tr=Trial(obj,env,reset,seed,task,cap)
            for mode in BASE:
                tr.run(mode)
            z=tr.data['arms']
            assert len({r['prefix'] for r in z.values()})==1
            g.write(json.dumps(tr.data,allow_nan=False,separators=(',',':'))+'\n')
    env.close()
    dest.with_suffix('.part').rename(dest)
    print(group,i,task,seed,start,16)

if __name__=='__main__':
    main(int(sys.argv[1]))
