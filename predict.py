import argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import torch
from model import UNet

def predict(image_path,checkpoint,output):
    c=torch.load(checkpoint,map_location='cpu',weights_only=False); model=UNet(c['base']); model.load_state_dict(c['model']); model.eval()
    with Image.open(image_path) as im: original=im.convert('L')
    s=c['size']; w,h=original.size
    fitted=ImageOps.contain(original,(s,s),Image.Resampling.BILINEAR); fw,fh=fitted.size; left,top=(s-fw)//2,(s-fh)//2
    padded=Image.new('L',(s,s)); padded.paste(fitted,(left,top))
    x=torch.from_numpy(np.asarray(padded,dtype=np.float32)/255.)[None,None]
    with torch.inference_mode(): prob=model(x).sigmoid()[0,0].numpy()
    prob=np.asarray(Image.fromarray(prob[top:top+fh,left:left+fw]).resize((w,h),Image.Resampling.BILINEAR))
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True); Image.fromarray((prob>=.5).astype('uint8')*255).save(output)
    np.save(output.with_suffix('.prob.npy'),prob)
    return prob

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('image'); p.add_argument('--checkpoint',default=str(Path(__file__).parent/'runs/unet_v1/best.pt')); p.add_argument('--output',default='prediction.png'); a=p.parse_args(); predict(a.image,a.checkpoint,a.output)
