"""Compare full-reference metrics on the original synthetic severity protocol."""
import csv
from pathlib import Path
import cv2
import numpy as np
from distortion_severity import metrics


def main():
    rng = np.random.default_rng(42)
    out = Path(__file__).resolve().parents[1] / 'results' / 'metric_comparison.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with out.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id','distortion','level','parameter','mse','psnr_db','ssim','nrmse','pearson_r'])
        for i in range(100):
            a = cv2.resize(rng.integers(30,220,(16,16),dtype=np.uint8),(128,128),interpolation=cv2.INTER_CUBIC)
            for _ in range(8):
                x,y = map(int,rng.integers(0,128,2))
                cv2.circle(a,(x,y),int(rng.integers(4,25)),int(rng.integers(0,256)),-1)
            noise = rng.standard_normal(a.shape)
            x = a.astype(np.float64).ravel()
            for level in range(1,11):
                t = level/10
                clip = lambda z: np.clip(z,0,255).astype(np.uint8)
                size = round(128*(1-.875*t))
                cases = [('low_light',1-.8*t,clip(a*(1-.8*t))),('overexposure',1+t,clip(a*(1+t))),('blur',4*t,cv2.GaussianBlur(a,(0,0),4*t)),('noise',40*t,clip(a+40*t*noise)),('low_resolution',size,cv2.resize(cv2.resize(a,(size,size),interpolation=cv2.INTER_AREA),(128,128),interpolation=cv2.INTER_LINEAR))]
                for name,p,b in cases:
                    mse,psnr,ssim = metrics(a,b)
                    y = b.astype(np.float64).ravel()
                    denom = np.linalg.norm(x)
                    nrmse = np.linalg.norm(x-y)/denom if denom else float('nan')
                    r = np.corrcoef(x,y)[0,1] if x.std()>0 and y.std()>0 else float('nan')
                    w.writerow([i+1,name,level,p,mse,psnr,ssim,nrmse,r])
                    rows += 1
            if (i+1)%10 == 0: print(f'Processed {i+1}/100 images')
    print(f'Saved: {out} | Rows: {rows}')

if __name__ == '__main__': main()
