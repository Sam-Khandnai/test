import argparse, collections, hashlib, json, os, random, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, DataLoader
from model import UNet

ROOT=Path(__file__).resolve().parent
def save_json(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8'); tmp.replace(path)

def prepare(out):
    root=ROOT/'dataset/brisc2025/segmentation_task'
    rows=[]; seen={}; duplicates=[]; counts=collections.Counter(); values=set()
    # Test first: exclude exact duplicates from training, never tune on test.
    for split in ['test','train']:
        images=sorted((root/split/'images').glob('*'))
        masks={p.stem:p for p in (root/split/'masks').glob('*') if p.is_file()}
        assert images and len(images)==len(masks), (split,len(images),len(masks))
        for p in images:
            m=masks[p.stem]
            with Image.open(p) as im, Image.open(m) as mask:
                assert im.size==mask.size, p.name
                a=np.asarray(im.convert('L')); y=np.asarray(mask.convert('L'))
                values.update(int(v) for v in np.unique(y))
                assert y.max()>0, f'Empty tumor mask: {p.name}'
                y=(y > (0 if y.max()<=1 else 127)).astype(np.uint8)
                h=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
                mh=hashlib.sha256(y.tobytes()).hexdigest()
            counts[split+'_'+p.stem.split('_')[3]]+=1
            if h in seen:
                duplicates.append({'excluded':str(p),'kept':seen[h]['image'],'mask_equal':seen[h]['mask_hash']==mh}); continue
            row={'image':str(p),'mask':str(m),'class':p.stem.split('_')[3],'plane':p.stem.split('_')[4],'split':split,'hash':h,'mask_hash':mh}
            seen[h]=row; rows.append(row)
    groups=collections.defaultdict(list)
    for r in rows:
        if r['split']=='train': groups[r['class']+'_'+r['plane']].append(r)
    rng=random.Random(42)
    for rs in groups.values():
        rng.shuffle(rs)
        for r in rs[:max(1,round(len(rs)*.15))]: r['split']='val'
    save_json(out/'split.json',rows)
    save_json(out/'audit.json',{'raw_counts':dict(counts),'usable_counts':dict(collections.Counter(r['split'] for r in rows)),'mask_values':sorted(values),'duplicates':duplicates,'limitation':'No patient identifiers supplied: slice-level split; patient independence and near-duplicate leakage are not established.'})
    return rows

class MRIDataset(Dataset):
    def __init__(self,rows,size,augment=False): self.rows,self.size,self.augment=rows,size,augment
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(r['image']) as im: x=ImageOps.pad(im.convert('L'),(self.size,self.size),method=Image.Resampling.BILINEAR)
        with Image.open(r['mask']) as im: y=ImageOps.pad(im.convert('L'),(self.size,self.size),method=Image.Resampling.NEAREST)
        if self.augment:
            if random.random()<.5: x,y=ImageOps.mirror(x),ImageOps.mirror(y)
            angle=random.uniform(-15,15); x=x.rotate(angle,Image.Resampling.BILINEAR); y=y.rotate(angle,Image.Resampling.NEAREST)
        x=np.asarray(x,dtype=np.float32)/255.; y=np.asarray(y); y=(y>(0 if y.max()<=1 else 127)).astype(np.float32)
        if self.augment: x=np.clip(x*random.uniform(.9,1.1),0,1)
        return torch.from_numpy(x.copy())[None],torch.from_numpy(y.copy())[None],r['class']

def evaluate(model,loader,device):
    scores=collections.defaultdict(list)
    model.eval()
    with torch.inference_mode():
        for x,y,classes in loader:
            y=y.to(device); p=model(x.to(device)).sigmoid()>=.5
            inter=(p*y).sum((1,2,3)); ps=p.sum((1,2,3)); ys=y.sum((1,2,3))
            dice=(2*inter+1e-6)/(ps+ys+1e-6); iou=(inter+1e-6)/(ps+ys-inter+1e-6)
            for c,d,j in zip(classes,dice.tolist(),iou.tolist()):
                scores['dice'].append(d); scores['iou'].append(j); scores[c+'_dice'].append(d)
    return {k:float(np.mean(v)) for k,v in scores.items()}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=100); ap.add_argument('--size',type=int,default=256); ap.add_argument('--batch',type=int,default=4); ap.add_argument('--threads',type=int,default=4); ap.add_argument('--resume',action='store_true'); ap.add_argument('--audit-only',action='store_true'); args=ap.parse_args()
    torch.set_num_threads(args.threads); random.seed(42); np.random.seed(42); torch.manual_seed(42)
    out=ROOT/'runs/unet_v1'; out.mkdir(parents=True,exist_ok=True)
    rows=json.loads((out/'split.json').read_text()) if args.resume else prepare(out)
    if args.audit_only: print((out/'audit.json').read_text(),flush=True); return
    device='cuda' if torch.cuda.is_available() else 'cpu'
    loaders={s:DataLoader(MRIDataset([r for r in rows if r['split']==s],args.size,s=='train'),batch_size=args.batch,shuffle=s=='train',num_workers=0) for s in ['train','val','test']}
    model=UNet().to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4); scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',patience=5,factor=.5)
    best=-1.; start=0; stale=0
    if args.resume and (out/'last.pt').exists():
        c=torch.load(out/'last.pt',map_location=device,weights_only=False); assert c['size']==args.size; model.load_state_dict(c['model']); opt.load_state_dict(c['optimizer']); scheduler.load_state_dict(c['scheduler']); best=c['best']; start=c['epoch']; stale=c['stale']; random.setstate(c['random']); np.random.set_state(c['numpy']); torch.set_rng_state(c['torch_rng'].cpu())
    save_json(out/'config.json',dict(vars(args),device=device,torch=torch.__version__,base=16,threshold=.5,loss='BCE + soft Dice',normalization='grayscale / 255, aspect-preserving zero padding'))
    print(f'START device={device} train={len(loaders["train"].dataset)} val={len(loaders["val"].dataset)}',flush=True)
    for epoch in range(start,args.epochs):
        t=time.time(); model.train(); total=0.; n=0
        for step,(x,y,_) in enumerate(loaders['train'],1):
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True); z=model(x); p=z.sigmoid()
            loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y)+(1-(2*(p*y).sum((1,2,3))+1)/(p.sum((1,2,3))+y.sum((1,2,3))+1)).mean()
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); total+=loss.item()*len(x); n+=len(x)
            if step==1 or step%25==0:
                status={'state':'training','epoch':epoch+1,'step':step,'steps':len(loaders['train']),'loss':total/n,'elapsed_seconds':time.time()-t}; save_json(out/'status.json',status); print(json.dumps(status),flush=True)
        metrics=evaluate(model,loaders['val'],device); scheduler.step(metrics['dice']); improved=metrics['dice']>best; best=max(best,metrics['dice']); stale=0 if improved else stale+1
        state={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch+1,'best':best,'stale':stale,'size':args.size,'base':16,'random':random.getstate(),'numpy':np.random.get_state(),'torch_rng':torch.get_rng_state()}
        torch.save(state,out/'last.tmp'); (out/'last.tmp').replace(out/'last.pt')
        if improved: torch.save(state,out/'best.pt')
        result={'epoch':epoch+1,'train_loss':total/n,'val':metrics,'seconds':time.time()-t}
        with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(result)+'\n')
        print(json.dumps(result),flush=True)
        if stale>=20: break
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=False)['model'])
    result=evaluate(model,loaders['test'],device); save_json(out/'test_metrics.json',result); save_json(out/'status.json',{'state':'completed','test':result}); print('TEST '+json.dumps(result),flush=True)

if __name__=='__main__': main()
