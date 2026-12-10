"""Portable launchers around the project's preserved experiment scripts."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def launch(folder,script,*args):
 return subprocess.call([sys.executable,str(ROOT/folder/script),*map(str,args)],cwd=ROOT/folder)

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
 a=sub.add_parser('prepare',help='Generate four training-noise groups and the video-level split')
 a.add_argument('--clean',required=True,type=Path);a.add_argument('--noisy',type=Path,default=ROOT/'data/noisy');a.add_argument('--reuse-noisy',action='store_true')
 a=sub.add_parser('train-deepcad');a.add_argument('--device',choices=['cpu','cuda'],default='cuda');a.add_argument('--smoke-test',action='store_true');a.add_argument('--no-amp',action='store_true')
 a=sub.add_parser('train-niddl');a.add_argument('--device',choices=['cpu','cuda'],default='cuda');a.add_argument('--preflight',action='store_true');a.add_argument('--time-budget-seconds',type=float,default=12600)
 a=sub.add_parser('evaluate-niddl')
 a=sub.add_parser('benchmark-noise');a.add_argument('--clean',required=True,type=Path);a.add_argument('--output',required=True,type=Path);a.add_argument('--task-id',type=int)
 a=sub.add_parser('predict-deepcad');a.add_argument('--checkpoint',required=True,type=Path);a.add_argument('--input',required=True,type=Path);a.add_argument('--output',required=True,type=Path);a.add_argument('--device',choices=['cpu','cuda'],default='cuda');a.add_argument('--no-amp',action='store_true')
 a=sub.add_parser('predict-niddl');a.add_argument('--input',required=True,type=Path);a.add_argument('--output',required=True,type=Path)
 a=sub.add_parser('metrics');a.add_argument('--clean',required=True,type=Path);a.add_argument('--prediction',required=True,type=Path);a.add_argument('--output',required=True,type=Path)
 args=p.parse_args();cmd=args.command
 if cmd=='prepare':
  clean=args.clean.resolve();noisy=args.noisy.resolve()
  if not args.reuse_noisy:
   result=launch('experiment_fixed_split_v1','add_fixed_noise.py','--original',clean,'--output',noisy,'--seed',42)
   if result:return result
  return launch('experiment_fixed_split_v1','prepare_supervised_mixed.py','--original',clean,'--noisy',noisy,'--noise-layout','per_split_25','--output',ROOT/'experiment_fixed_split_v1/training','--seed',42)
 if cmd=='train-deepcad':
  extra=['--smoke-test'] if args.smoke_test else ['--resume']
  if args.no_amp:extra.append('--no-amp')
  return launch('experiment_deepcad_selfsupervised_v1','train_selfsupervised.py','--device',args.device,*extra)
 if cmd=='train-niddl':
  extra=['--preflight'] if args.preflight else []
  result=launch('experiment_niddl_paper_training_v1','train.py','--device',args.device,'--time-budget-seconds',args.time_budget_seconds,*extra)
  if result==75:print('Time budget reached. Run the same command again to resume from the last complete epoch.',file=sys.stderr)
  return result
 if cmd=='evaluate-niddl':return launch('experiment_niddl_paper_training_v1','evaluate.py')
 if cmd=='benchmark-noise':
  extra=[] if args.task_id is None else ['--task-id',args.task_id]
  return launch('noise_snr80_stronger_v1','add_noise.py','--input',args.clean.resolve(),'--output',args.output.resolve(),*extra)
 if cmd=='predict-deepcad':
  extra=['--no-amp'] if args.no_amp else []
  return launch('inference','predict_deepcad.py','--checkpoint',args.checkpoint.resolve(),'--input',args.input.resolve(),'--output',args.output.resolve(),'--device',args.device,*extra)
 if cmd=='predict-niddl':return launch('experiment_niddl_paper_training_v1','predict.py','--input',args.input.resolve(),'--output',args.output.resolve())
 if cmd=='metrics':return launch('metrics','evaluate.py','--clean',args.clean.resolve(),'--prediction',args.prediction.resolve(),'--output',args.output.resolve())
if __name__=='__main__':raise SystemExit(main())
