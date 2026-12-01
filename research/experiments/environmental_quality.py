from pathlib import Path
import csv
import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / 'results' / 'environmental_quality.csv'
OUT.parent.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

def ssim(a,b):
    a,b=a.astype(np.float64),b.astype(np.float64)
    g=lambda x: cv2.GaussianBlur(x,(11,11),1.5)
    u,v=g(a),g(b)
    va,vb=g(a*a)-u*u,g(b*b)-v*v
    cov=g(a*b)-u*v
    return float(np.mean(((2*u*v+6.5025)*(2*cov+58.5225))/((u*u+v*v+6.5025)*(va+vb+58.5225))))

rows=[]
for i in range(30):
    a=np.full((256,256),100,dtype=np.uint8)
    for j in range(20):
        x,y=map(int,rng.integers(15,240,2))
        cv2.circle(a,(x,y),int(rng.integers(5,20)),int(rng.integers(20,240)),-1)
    variants={'normal':a.copy(),'low_light':(a*.4).astype(np.uint8),'overexposure':np.clip(a.astype(float)*1.8,0,255).astype(np.uint8),'blur':cv2.GaussianBlur(a,(15,15),3),'noise':np.clip(a+rng.normal(0,20,a.shape),0,255).astype(np.uint8),'low_resolution':cv2.resize(cv2.resize(a,(64,64),interpolation=cv2.INTER_AREA),(256,256),interpolation=cv2.INTER_LINEAR)}
    for name,b in variants.items():
        mse=float(np.mean((a.astype(float)-b.astype(float))**2))
        rows.append(dict(image_id=i+1,condition=name,mse=mse,psnr_db=10*np.log10(255**2/mse) if mse else 'inf',ssim=ssim(a,b)))
with OUT.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for name in variants:
    r=[x for x in rows if x['condition']==name]
    print(name, 'MSE:',round(np.mean([x['mse'] for x in r]),3),'SSIM:',round(np.mean([x['ssim'] for x in r]),4))
print('Saved:',OUT,'Rows:',len(rows))
