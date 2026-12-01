"""Standalone non-biometric research dashboard."""
from pathlib import Path
import sys
import io
import zipfile
from PIL import Image
import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments"))
from distortion_severity import metrics

st.set_page_config(page_title="Image Quality Research Lab", layout="wide")
st.title("Image Quality Research Lab")
st.markdown("**Explore · Compare · Measure · Reproduce**")
st.caption("Synthetic, non-biometric images | Full-reference quality metrics | Research demonstration")

def sample(seed, index):
    rng = np.random.default_rng(seed)
    for _ in range(index):
        a = cv2.resize(rng.integers(30,220,(16,16),dtype=np.uint8),(128,128),interpolation=cv2.INTER_CUBIC)
        for _ in range(8):
            x,y = map(int,rng.integers(0,128,2))
            cv2.circle(a,(x,y),int(rng.integers(4,25)),int(rng.integers(0,256)),-1)
        noise = rng.standard_normal(a.shape)
    return a, noise

def distort(a, noise, name, level):
    if level == 0 or name == "None":
        return a.copy()
    t = level / 10
    clip = lambda z: np.clip(z,0,255).astype(np.uint8)
    if name == "low_light": return clip(a*(1-.8*t))
    if name == "overexposure": return clip(a*(1+t))
    if name == "blur": return cv2.GaussianBlur(a,(0,0),4*t)
    if name == "noise": return clip(a+40*t*noise)
    size = round(128*(1-.875*t))
    return cv2.resize(cv2.resize(a,(size,size),interpolation=cv2.INTER_AREA),(128,128),interpolation=cv2.INTER_LINEAR)

def show_csv(name):
    p = ROOT / "results" / name
    if not p.exists():
        st.warning(f"Missing result: {name}")
        return
    df = pd.read_csv(p)
    st.caption(f"{len(df):,} recorded rows")
    st.dataframe(df.head(500), use_container_width=True)
    st.download_button("Download full CSV", p.read_bytes(), file_name=name, mime="text/csv", key=name)

live, results, resources, findings = st.tabs(["Interactive image lab","Recorded experiments","Resource benchmark","Research findings"])
with live:
    with st.sidebar:
        st.header("Experiment controls")
        seed = st.number_input("Random seed", min_value=0,max_value=2147483647,value=42)
        index = st.slider("Synthetic image number",1,100,1)
        source = st.radio("Reference source",["Synthetic","Non-person object / landscape"])
        upload = None
        if source != "Synthetic":
            st.caption("Only non-person images. Do not upload faces, people or surveillance imagery.")
            confirmed = st.checkbox("I confirm this image contains no people or biometric content")
            if confirmed:
                upload = st.file_uploader("Object or landscape image",type=["png","jpg","jpeg"])
        options = ["None","low_light","overexposure","blur","noise","low_resolution"]
        first = st.selectbox("First distortion",options,index=1)
        l1 = st.slider("First severity",0,10,5)
        second = st.selectbox("Second distortion",options)
        l2 = st.slider("Second severity",0,10,0)
    a,n = sample(int(seed),index)
    source_label = "Synthetic"
    if upload is not None:
        try:
            with Image.open(upload) as im:
                a = np.asarray(im.convert("L").resize((128,128)))
            n = np.random.default_rng(int(seed)).standard_normal(a.shape)
            source_label = "Uploaded non-person image (exploratory)"
        except Exception:
            st.warning("Unable to decode image; showing synthetic reference.")
    st.caption(source_label + " | 128 × 128 grayscale | fixed distortion order")
    def evaluate(a,b):
        mse,psnr,ssim = metrics(a,b)
        x,y = a.astype(float).ravel(),b.astype(float).ravel()
        norm = np.linalg.norm(x)
        nrmse = np.linalg.norm(x-y)/norm if norm else float("nan")
        pearson = np.corrcoef(x,y)[0,1] if x.std()>0 and y.std()>0 else float("nan")
        return dict(MSE=mse,PSNR_dB=psnr,SSIM=ssim,NRMSE=nrmse,Pearson_r=pearson)
    b = distort(distort(a,n,first,l1),n,second,l2)
    diff = cv2.absdiff(a,b)
    heat = cv2.cvtColor(cv2.applyColorMap(diff,cv2.COLORMAP_INFERNO),cv2.COLOR_BGR2RGB)
    for col,img,caption in zip(st.columns(3),[a,b,heat],["Reference","Distorted","Absolute pixel error (0–255)"]):
        col.image(img,caption=caption,use_container_width=True)
    st.caption("Error heatmap: dark = small difference; bright = large difference. Fixed scale across settings.")
    scores = evaluate(a,b)
    for col,(label,value) in zip(st.columns(5),scores.items()):
        col.metric(label,f"{value:.4f}")
    with st.expander("Interpret these scores",expanded=True):
        st.write(f"Mean squared pixel error is {scores['MSE']:.2f}. SSIM is {scores['SSIM']:.4f} (identical images score 1). PSNR measures error on a logarithmic scale; NRMSE normalizes error by reference magnitude. Pearson measures linear intensity association, not visual fidelity.")
        st.caption("No universal good/bad threshold or biometric performance inference is implied.")
    st.subheader("Live severity response")
    rows = []
    for level in range(11):
        candidate = distort(distort(a,n,first,level),n,second,l2)
        rows.append(dict(severity=level,**evaluate(a,candidate)))
    sweep = pd.DataFrame(rows).set_index("severity")
    st.caption("First distortion varies from 0 to 10; second distortion stays fixed.")
    c1,c2 = st.columns(2)
    c1.line_chart(sweep[["SSIM","Pearson_r"]].replace([np.inf,-np.inf],np.nan))
    c2.line_chart(sweep[["MSE"]])
    c3,c4 = st.columns(2)
    c3.line_chart(sweep[["PSNR_dB"]].replace([np.inf,-np.inf],np.nan))
    c4.line_chart(sweep[["NRMSE"]])
    st.caption("Infinite PSNR and undefined correlations are omitted from plots. Sequential combinations and uploaded images are exploratory, not additional paper results.")
    report = pd.DataFrame([dict(source=source_label,seed=seed,image_number=index,first=first,first_severity=l1,second=second,second_severity=l2,**scores)])
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("metrics.csv",report.to_csv(index=False))
        z.writestr("severity_response.csv",sweep.to_csv())
        for name,img in [("reference",a),("distorted",b),("absolute_error",diff)]:
            ok, encoded = cv2.imencode(".png",img)
            if ok: z.writestr(name+".png",encoded.tobytes())
        z.writestr("README.txt","Exploratory dashboard run. Not a published experiment. Grayscale 128x128. First distortion varies in severity sweep; second remains fixed.")
    st.download_button("Export experiment report (ZIP)",buffer.getvalue(),"image_quality_report.zip","application/zip")
with results:
    groups = {
        "Environmental quality": ["environmental_quality.csv","environmental_statistical_summary.csv"],
        "Distortion severity": ["distortion_severity.csv","severity_summary.csv"],
        "Combined distortions": ["combined_distortion.csv","combined_cell_summary.csv","combined_pair_summary.csv"],
        "Metric comparison": ["metric_comparison.csv","metric_summary.csv","metric_sensitivity.csv","metric_correlation.csv"],
        "Reproducibility": ["reproducibility_analysis.csv","seed_level_summary.csv","seed_stability.csv","image_rank_consistency.csv"],
    }
    group = st.selectbox("Experiment",list(groups))
    for name in groups[group]:
        with st.expander(name):
            show_csv(name)
    graphs = sorted((ROOT / "graphs").glob("*.png"))
    if graphs:
        selected = st.selectbox("Recorded research figure",graphs,format_func=lambda p:p.stem.replace("_"," "))
        st.image(str(selected))
with resources:
    st.info("Recorded generic matrix multiplication benchmark; not facial recognition inference or a live hardware measurement.")
    show_csv("statistical_summary.csv")
    show_csv("synthetic_resource_metrics.csv")
    for name in ["latency","throughput","cpu","memory"]:
        p = ROOT / "graphs" / (name+".png")
        if p.exists(): st.image(str(p))

with findings:
    st.header("Recorded research findings")
    st.caption("These tables are loaded from the committed experimental summaries, not the live demo.")
    for title,name in [
        ("Environmental effects","environmental_statistical_summary.csv"),
        ("Severity response","severity_summary.csv"),
        ("Combined distortion interactions","combined_pair_summary.csv"),
        ("Metric sensitivity","metric_sensitivity.csv"),
        ("Metric correlation","metric_correlation.csv"),
        ("Random seed stability","seed_stability.csv")]:
        st.subheader(title)
        p = ROOT / "results" / name
        if p.exists():
            st.dataframe(pd.read_csv(p),use_container_width=True)
        else:
            st.warning("Summary unavailable")
    st.info("The research evaluates synthetic image distortions and generic matrix computation. It does not establish human perceptual validity, biometric accuracy or operational performance.")
