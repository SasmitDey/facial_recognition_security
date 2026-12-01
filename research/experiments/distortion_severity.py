import csv
from pathlib import Path
import cv2
import numpy as np


def metrics(a,b):
    x,y=a.astype(np.float64),b.astype(np.float64)
    mse=float(np.mean((x-y)**2))
    psnr=float('inf') if mse==0 else 10*np.log10(255**2/mse)
    g=lambda z: cv2.GaussianBlur(z,(11,11),1.5)
    u,v=g(x),g(y)
    vx,vy=g(x*x)-u*u,g(y*y)-v*v
    cov=g(x*y)-u*v
    s=((2*u*v+6.5025)*(2*cov+58.5225))/((u*u+v*v+6.5025)*(vx+vy+58.5225))
    return mse,psnr,float(s[5:-5,5:-5].mean())

def main():
    rng=np.random.default_rng(42)
    out=Path(__file__).resolve().parents[1]/'results'/'distortion_severity.csv'
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['image_id','distortion','level','parameter','mse','psnr_db','ssim'])
        for i in range(100):
            a=cv2.resize(rng.integers(30,220,(16,16),dtype=np.uint8),(128,128),interpolation=cv2.INTER_CUBIC)
            for _ in range(8):
                x,y=map(int,rng.integers(0,128,2)); cv2.circle(a,(x,y),int(rng.integers(4,25)),int(rng.integers(0,256)),-1)
            noise=rng.standard_normal(a.shape)
            for level in range(1,11):
                t=level/10
                clip=lambda z: np.clip(z,0,255).astype(np.uint8)
                size=round(128*(1-.875*t))
                cases=[('low_light',1-.8*t,clip(a*(1-.8*t))),('overexposure',1+t,clip(a*(1+t))),('blur',4*t,cv2.GaussianBlur(a,(0,0),4*t)),('noise',40*t,clip(a+40*t*noise)),('low_resolution',size,cv2.resize(cv2.resize(a,(size,size),interpolation=cv2.INTER_AREA),(128,128),interpolation=cv2.INTER_LINEAR))]
                for name,p,b in cases: w.writerow([i+1,name,level,p,*metrics(a,b)])
            if (i+1)%10==0: print(f'Processed {i+1}/100 images')
    print(f'Saved: {out} | Rows: 5000')
if __name__=='__main__': main()
