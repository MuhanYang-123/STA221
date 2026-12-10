"""Paper Fig.1 training protocol, with user-approved native 250x250 data."""
import argparse,gc,inspect,json,random,time
from pathlib import Path
from contextlib import contextmanager
import fcntl
import numpy as np,torch
from torch.nn import functional as F
from data import ROOT,prepare,load_pairs,hash_file,stable_hash,atomic_json,write_csv
from paper_model import NIDDL2D

FILES=['data.py','paper_model.py','train.py','evaluate.py','predict.py','niddl_official_unet.py','paper_training_spec.json']


def code_hashes():return {n:hash_file(ROOT/n) for n in FILES}
def model_hash(state):
    import hashlib
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        a=value.detach().cpu().contiguous().numpy();h.update(name.encode());h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest()

def load_checkpoint(path):
    options=dict(map_location='cpu')
    if 'weights_only' in inspect.signature(torch.load).parameters:options['weights_only']=False
    return torch.load(path,**options)

def save_checkpoint(path,value):
    partial=path.with_name(path.name+'.partial');torch.save(value,partial);partial.replace(path)

@contextmanager
def lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);yield


def accumulated_update(model,optimizer,x,y,device,microbatch):
    """Exactly one optimizer update on mean L1 of the entire logical batch."""
    optimizer.zero_grad(set_to_none=True);n=len(x);total=0.
    for start in range(0,n,microbatch):
        end=min(start+microbatch,n)
        xx=torch.as_tensor(x[start:end],dtype=torch.float32,device=device)
        yy=torch.as_tensor(y[start:end],dtype=torch.float32,device=device)
        prediction=model(xx)
        loss=F.l1_loss(prediction,yy,reduction='mean')
        if not torch.isfinite(loss):raise ValueError('Nonfinite L1 loss')
        (loss*((end-start)/n)).backward();total+=float(loss.detach())*(end-start)/n
    for p in model.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():raise ValueError('Nonfinite gradient; no silent clipping or AMP fallback')
    optimizer.step();return total


def diagnostic(model,x,y,device,microbatch,seed):
    """Official 5 x random-10 image diagnostic pattern; validation, not test."""
    model.eval();rng=random.Random(seed);values=[]
    with torch.no_grad():
        for _ in range(5):
            indices=rng.sample(range(len(x)),min(10,len(x)));total=0.
            for start in range(0,len(indices),microbatch):
                batch=indices[start:start+microbatch]
                xx=torch.as_tensor(x[batch],dtype=torch.float32,device=device)
                yy=torch.as_tensor(y[batch],dtype=torch.float32,device=device)
                value=F.l1_loss(model(xx),yy)
                if not torch.isfinite(value):raise ValueError('Nonfinite validation loss')
                total+=float(value)*len(batch)
            values.append(total/len(indices))
    return float(np.mean(values))


def make_config(manifest,spec):
    return dict(protocol=spec,data_manifest_sha256=stable_hash(manifest),code_hashes=code_hashes(),
                runtime=dict(torch=str(torch.__version__),numpy=np.__version__),parameters=294433,
                source_data='existing train videos 1-100; validation 101-200; reserved test 201-300; external benchmark videos not read')


def preflight(device):
    spec=json.loads((ROOT/'paper_training_spec.json').read_text());manifest=prepare();config=make_config(manifest,spec)
    path=ROOT/'training/run_01';path.mkdir(parents=True,exist_ok=True)
    file=path/'config.json'
    if file.exists() and json.loads(file.read_text())!=config:raise ValueError('Preserve differing training configuration')
    torch.manual_seed(spec['seed']);model=NIDDL2D().to(device)
    count=sum(p.numel() for p in model.parameters())
    if count!=config['parameters']:raise ValueError('Official architecture parameter count differs')
    if any(isinstance(m,(torch.nn.modules.batchnorm._BatchNorm,torch.nn.Dropout)) for m in model.modules()):
        raise ValueError('Microbatch equivalence requires no batch-dependent/stochastic layers')
    first=manifest['pairs']['train'][0];source=manifest['sources'][str(first['video'])]
    import tifffile
    with tifffile.TiffFile(source['noisy']['path']) as f:x=f.pages[first['frame_0based']].asarray()
    with tifffile.TiffFile(source['original']['path']) as f:y=f.pages[first['frame_0based']].asarray()
    optimizer=torch.optim.Adam(model.parameters(),lr=spec['lr'],betas=tuple(spec['betas']),eps=spec['epsilon'],weight_decay=0)
    loss=accumulated_update(model,optimizer,x[None,None],y[None,None],device,1)
    with torch.no_grad():output=model(torch.tensor(x[None,None].astype(np.float32),device=device))
    if tuple(output.shape)!=(1,1,250,250) or not torch.isfinite(output).all():raise ValueError('Native-size model smoke test failed')
    atomic_json(file,config)
    atomic_json(path/'preflight.json',dict(smoke_only=True,discarded_model_and_optimizer=True,loss_native_l1=loss,parameters=count,
                original_shape=[250,250],network_padding=[256,256],logical_batch=50,microbatch=spec['physical_microbatch']))
    print('PREFLIGHT PASSED: official UNet_fixed; raw native intensity; L1; Adam 0.001; logical batch 50; 100 epochs x 1000 images',flush=True)
    print('Smoke-test model discarded. Actual training starts from a fresh seed-42 initialization.',flush=True)


def plot_losses(history,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5))
    ax.plot([r['epoch'] for r in history],[r['diagnostic_train_l1'] for r in history],label='Train: 5 x 10 sampled frames')
    ax.plot([r['epoch'] for r in history],[r['validation_l1'] for r in history],label='Validation: 5 x 10 sampled frames')
    ax.set(xlabel='Epoch',ylabel='L1 loss (native intensity)',title='NIDDL UNet_fixed: paper training protocol, native 250x250')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(path,dpi=200);plt.close(fig)


def run(device,time_budget):
    started=time.monotonic();spec=json.loads((ROOT/'paper_training_spec.json').read_text());manifest=prepare()
    folder=ROOT/'training/run_01';folder.mkdir(parents=True,exist_ok=True)
    config=make_config(manifest,spec)
    if json.loads((folder/'config.json').read_text())!=config:raise ValueError('Preflight config/runtime changed')
    with lock(folder/'.training.lock'):
        complete=folder/'training_complete.json'
        if complete.exists():
            done=json.loads(complete.read_text());saved=load_checkpoint(folder/'final_model.pt')
            if done['config_sha256']!=stable_hash(config) or model_hash(saved['model'])!=done['model_content_sha256']:raise ValueError('Completed model changed')
            print('Training already complete; final epoch 100 verified.',flush=True);return 0
        random.seed(spec['seed']);np.random.seed(spec['seed']);torch.manual_seed(spec['seed'])
        if device.type=='cuda':torch.cuda.manual_seed_all(spec['seed'])
        model=NIDDL2D().to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=spec['lr'],betas=tuple(spec['betas']),eps=spec['epsilon'],weight_decay=0)
        checkpoint=folder/'resume_checkpoint.pt';history=[];last_epoch=0
        if checkpoint.exists():
            saved=load_checkpoint(checkpoint)
            if saved['config']!=config:raise ValueError('Resume config differs')
            model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
            last_epoch=saved['epoch'];history=saved['history']
            torch.set_rng_state(saved['torch_rng'])
            if device.type=='cuda' and saved.get('cuda_rng') is not None:torch.cuda.set_rng_state_all(saved['cuda_rng'])
            print('Resuming after completed epoch %d'%last_epoch,flush=True)
        train_x,train_y=load_pairs(manifest,'train');val_x,val_y=load_pairs(manifest,'validation')
        micro=spec['physical_microbatch'];batch_size=spec['batch_size']
        print('Fresh/native full-frame training: %d images; 20 optimizer updates per epoch; effective batch 50; physical microbatch %d'% (len(train_x),micro),flush=True)
        for epoch in range(last_epoch+1,spec['epochs']+1):
            if time.monotonic()-started>=time_budget:
                print('TIME BUDGET: continuing from completed epoch %d in next Slurm job'%(epoch-1),flush=True);return 75
            rng=random.Random(spec['seed']+epoch);order=list(range(len(train_x)));rng.shuffle(order)
            model.train();losses=[];epoch_start=time.monotonic()
            for step,start in enumerate(range(0,len(order),batch_size),1):
                if time.monotonic()-started>=time_budget:
                    print('TIME BUDGET mid-epoch: discard current epoch updates; next job restores last complete epoch checkpoint.',flush=True);return 75
                indices=order[start:start+batch_size]
                losses.append(accumulated_update(model,optimizer,train_x[indices],train_y[indices],device,micro))
                if step==1 or step%5==0:print('Epoch %d/100 / batch %d/20 / native L1 %.6f'%(epoch,step,losses[-1]),flush=True)
            train_loss=diagnostic(model,train_x,train_y,device,micro,spec['seed']+10000+epoch)
            validation=diagnostic(model,val_x,val_y,device,micro,spec['seed']+20000+epoch)
            history.append(dict(epoch=epoch,optimization_mean_l1=float(np.mean(losses)),diagnostic_train_l1=train_loss,validation_l1=validation,
                                epoch_seconds=time.monotonic()-epoch_start,training_images=1000,optimizer_updates=20))
            cpu_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            epoch_saved=dict(epoch=epoch,model=cpu_state,config=config,model_content_sha256=model_hash(cpu_state))
            save_checkpoint(folder/('epoch_%03d.pt'%epoch),epoch_saved)
            save_checkpoint(checkpoint,dict(epoch_saved,optimizer=optimizer.state_dict(),history=history,
                            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None))
            write_csv(folder/'history.csv',history)
            print('Epoch %d COMPLETE: train L1 %.6f; validation L1 %.6f; %.1f sec'%(epoch,train_loss,validation,history[-1]['epoch_seconds']),flush=True)
        final=load_checkpoint(folder/'epoch_100.pt');save_checkpoint(folder/'final_model.pt',final)
        plot_losses(history,folder/'training_validation_loss.png')
        atomic_json(complete,dict(requested_epochs=100,completed_epochs=100,selected_epoch=100,selection=spec['selection'],
                    model_content_sha256=final['model_content_sha256'],config_sha256=stable_hash(config),training_method='paired supervised NIDDL paper protocol',
                    adaptations=spec['adaptations'],external_benchmark_not_used=True))
        print('NIDDL PAPER-PROTOCOL TRAINING COMPLETE: final epoch 100; no test-based model selection.',flush=True)
        return 0


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preflight',action='store_true');p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--time-budget-seconds',type=float,default=12600);a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Use an allocated GPU shell')
    torch.set_num_threads(2)
    if a.device=='cuda':torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    device=torch.device(a.device)
    if a.preflight:
        with lock(ROOT/'preflight.lock'):preflight(device)
        return 0
    return run(device,a.time_budget_seconds)

if __name__=='__main__':raise SystemExit(main())
