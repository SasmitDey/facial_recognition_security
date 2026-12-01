import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from distortion_severity import metrics

PAIRS = [('low_light','noise'),('low_light','blur'),('overexposure','noise'),('blur','low_resolution'),('noise','low_resolution')]
LEVELS = (2,4,6,8,10)

def apply(a, name, level, noise):
    t=level/10
    clip=lambda z: np.clip(z,0,255).astype(np.uint8)
    if name=='low_light': return clip(a*(1-.8*t))
    if name=='overexposure': return clip(a*(1+t))
    if name=='blur': return cv2.GaussianBlur(a,(0,0),4*t)
    if name=='noise': return clip(a+40*t*noise)
    if name=='low_resolution':
        size=round(128*(1-.875*t))
        return cv2.resize(cv2.resize(a,(size,size),interpolation=cv2.INTER_AREA),(128,128),interpolation=cv2.INTER_LINEAR)
    raise ValueError(name)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--images',type=int,default=100); p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'results'/'combined_distortion.csv'); args=p.parse_args()
    if args.images<1: p.error('--images must be positive')
    rng=np.random.default_rng(42); args.output.parent.mkdir(parents=True,exist_ok=True)
    rows=0
    with args.output.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['image_id','distortion_a','distortion_b','level_a','level_b','mse','psnr_db','ssim','ssim_a','ssim_b','ssim_interaction'])
        for i in range(args.images):
            a=cv2.resize(rng.integers(30,220,(16,16),dtype=np.uint8),(128,128),interpolation=cv2.INTER_CUBIC)
            for _ in range(8):
                x,y=map(int,rng.integers(0,128,2)); cv2.circle(a,(x,y),int(rng.integers(4,25)),int(rng.integers(0,256)),-1)
            noise=rng.standard_normal(a.shape)
            singles={(name,l):apply(a,name,l,noise) for name in sorted({n for pair in PAIRS for n in pair}) for l in LEVELS}
            scores={k:metrics(a,b)[2] for k,b in singles.items()}
            for first,second in PAIRS:
                for l1 in LEVELS:
                    for l2 in LEVELS:
                        b=apply(singles[first,l1],second,l2,noise)
                        mse,psnr,s=metrics(a,b); sa,sb=scores[first,l1],scores[second,l2]
                        w.writerow([i+1,first,second,l1,l2,mse,psnr,s,sa,sb,s-sa-sb+1]); rows+=1
            if (i+1)%10==0: print(f'Processed {i+1}/{args.images} images',flush=True)
    print(f'Saved: {args.output} | Rows: {rows}')
if __name__=='__main__': main()
