"""Repeat the synthetic geometric-image experiment across five RNG seeds."""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from distortion_severity import metrics

SEEDS = [42, 123, 2026, 3407, 9999]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=int, default=100)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/'results'/'reproducibility_analysis.csv')
    args = parser.parse_args()
    if args.images < 1:
        parser.error('--images must be positive')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with args.output.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed','image_id','distortion','level','parameter','mse','psnr_db','ssim'])
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            for i in range(args.images):
                a = cv2.resize(rng.integers(30,220,(16,16),dtype=np.uint8),(128,128),interpolation=cv2.INTER_CUBIC)
                for _ in range(8):
                    x,y=map(int,rng.integers(0,128,2))
                    cv2.circle(a,(x,y),int(rng.integers(4,25)),int(rng.integers(0,256)),-1)
                noise=rng.standard_normal(a.shape)
                for level in range(1,11):
                    t=level/10
                    clip=lambda z: np.clip(z,0,255).astype(np.uint8)
                    size=round(128*(1-.875*t))
                    cases=[('low_light',1-.8*t,clip(a*(1-.8*t))),('overexposure',1+t,clip(a*(1+t))),('blur',4*t,cv2.GaussianBlur(a,(0,0),4*t)),('noise',40*t,clip(a+40*t*noise)),('low_resolution',size,cv2.resize(cv2.resize(a,(size,size),interpolation=cv2.INTER_AREA),(128,128),interpolation=cv2.INTER_LINEAR))]
                    for name,p,b in cases:
                        w.writerow([seed,i+1,name,level,p,*metrics(a,b)])
                        rows += 1
                if (i+1)%10==0 or i+1==args.images:
                    print(f'Seed {seed}: processed {i+1}/{args.images} images', flush=True)
    print(f'Saved: {args.output} | Rows: {rows}')

if __name__=='__main__':
    main()
