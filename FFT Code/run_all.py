"""Run the complete calibrated experiment; supports this active run's handoff."""
import argparse
import subprocess
import sys
import time
from calibrated_common import HERE,atomic_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train-workers',type=int,default=8)
    p.add_argument('--test-workers',type=int,default=6)
    p.add_argument('--wait-for-development',action='store_true',
                   help='Wait for an already-running train_calibrated.py instead of launching a duplicate.')
    args=p.parse_args();status=HERE/'results/pipeline_status.json'
    def mark(phase):atomic_json(status,dict(phase=phase,train_workers=args.train_workers,test_workers=args.test_workers))
    def run(script,*extra):
        print(f'STAGE {script}',flush=True)
        subprocess.run([sys.executable,str(HERE/script),*extra],cwd=HERE,check=True)
    if args.wait_for_development:
        mark('development_running_in_existing_process')
        while not (HERE/'results/development_completion.json').exists():time.sleep(5)
    else:
        mark('development');run('train_calibrated.py','--workers',str(args.train_workers))
    mark('test');run('test_calibrated.py','--workers',str(args.test_workers))
    mark('videos');run('make_calibrated_videos.py')
    mark('finalization');run('finalize_calibrated.py')
    mark('complete');print('COMPLETE: all development, validation, test, video and report outputs finished.',flush=True)


if __name__=='__main__':main()
