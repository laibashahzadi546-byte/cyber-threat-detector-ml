"""Dashboard.  streamlit run app.py"""
import os, re, joblib, pandas as pd, streamlit as st
from urllib.parse import urlparse
from features import url_features

st.set_page_config(page_title="Unified Threat Detector", page_icon="🛡️", layout="wide")
st.title("🛡️ Unified Intrusion · URL · Phishing-Email Detector")

@st.cache_resource
def load(name):
    path = f"models/{name}_model.joblib"
    return joblib.load(path) if os.path.exists(path) else None

TRUSTED = {"google.com", "youtube.com", "facebook.com", "wikipedia.org", "microsoft.com", "apple.com",
           "amazon.com", "github.com", "linkedin.com", "twitter.com", "x.com", "instagram.com", "yahoo.com",
           "bing.com", "reddit.com", "netflix.com", "paypal.com", "whatsapp.com", "zoom.us", "dropbox.com",
           "stackoverflow.com", "kaggle.com", "huggingface.co", "python.org", "anthropic.com", "claude.ai"}

def is_trusted(url):
    """Knowledge-based rule: exact trusted domain or a real subdomain of it (google.com.evil.xyz does NOT match)."""
    try:
        h = urlparse(url if "://" in url else "http://" + url).netloc.lower().split(":")[0]
    except ValueError:
        return False
    return any(h == d or h.endswith("." + d) for d in TRUSTED)

def url_prob(bundle, url, raw=False):
    """Hybrid: ML score, capped by the trusted-domain rule unless raw=True."""
    X = pd.DataFrame([url_features(url)])[bundle["columns"]]
    p = float(bundle["model"].predict_proba(X)[0, 1])
    return p if (raw or not is_trusted(url)) else min(p, 0.05)

def email_prob(bundle, text):
    return float(bundle["model"].predict_proba([text])[0, 1])

def verdict(p):
    (st.error if p >= 0.5 else st.success)(f"{'⚠️ MALICIOUS / PHISHING' if p >= 0.5 else '✅ Looks SAFE'}  —  risk score {p:.1%}")
    st.progress(min(max(p, 0.0), 1.0))

url_m, mail_m = load("url"), load("email")
t1, t2, t3, t4, t5, t6 = st.tabs(["🔗 URL", "✉️ Email", "🧪 Scan email + links", "📂 Intrusion (CSV)", "📊 Model comparison", "🖼️ Image scan"])

with t1:
    if not url_m: st.warning("Train first: python train_url.py --csv data/<file>.csv")
    else:
        u = st.text_input("Enter a URL", placeholder="http://secure-paypal.verify-account.xyz/login")
        if st.button("Check URL") and u:
            verdict(url_prob(url_m, u)); st.caption(f"Model: {url_m['name']}")
            if is_trusted(u):
                st.info(f"Rule applied: domain is on the trusted list. Raw ML score was {url_prob(url_m, u, raw=True):.1%}.")
            with st.expander("Extracted features"): st.json(url_features(u))

with t2:
    if not mail_m: st.warning("Train first: python train_email.py --csv data/<file>.csv")
    else:
        e = st.text_area("Paste email text", height=220)
        if st.button("Check email") and e.strip():
            verdict(email_prob(mail_m, e)); st.caption(f"Model: {mail_m['name']}")

with t3:
    e = st.text_area("Paste a full email (links inside are extracted and scanned too)", height=220, key="full")
    if st.button("Scan everything") and e.strip():
        scores = []
        if mail_m:
            pe = email_prob(mail_m, e); scores.append(pe); st.write(f"**Email text risk:** {pe:.1%}")
        links = re.findall(r"https?://[^\s<>\"')]+|www\.[^\s<>\"')]+", e)
        if url_m and links:
            df = pd.DataFrame({"url": links, "risk": [url_prob(url_m, l) for l in links]})
            scores.append(df.risk.max()); st.dataframe(df.style.format({"risk": "{:.1%}"}), use_container_width=True)
        if scores: st.subheader("Overall"); verdict(max(scores))

with t4:
    kind = "intrusion"
    m = load(kind)
    f = st.file_uploader("Upload CSV with the same feature columns used in training", type="csv")
    if not m: st.warning(f"Train first: python train_tabular.py --name {kind} ...")
    elif f:
        d = pd.read_csv(f)
        miss = [c for c in m["columns"] if c not in d.columns]
        if miss: st.error(f"Missing columns: {miss[:10]}")
        else:
            d["prediction"] = m["model"].predict(d[m["columns"]]).astype(int)
            d["prediction"] = d["prediction"].map({0: "benign", 1: "ATTACK"})
            st.write(d["prediction"].value_counts()); st.dataframe(d.head(200))

with t5:
    for n in ["intrusion", "url", "email"]:
        p = f"models/metrics_{n}.csv"
        if os.path.exists(p): st.subheader(n.capitalize()); st.dataframe(pd.read_csv(p), use_container_width=True)

with t6:
    st.write("Upload a **screenshot of an email/message** or a **QR-code image** (from your gallery).")
    img_file = st.file_uploader("Upload image", type=["png", "jpg", "jpeg", "webp"], key="img")
    if img_file:
        import numpy as np
        from PIL import Image
        img = Image.open(img_file).convert("RGB")
        st.image(img, width=450)
        scores, found = [], False

        # 1) QR code -> URL -> URL model
        qr = ""
        try:
            import cv2
            qr, _, _ = cv2.QRCodeDetector().detectAndDecode(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        except ImportError:
            st.warning("QR scanning needs: pip install opencv-python-headless")
        if qr:
            found = True
            st.subheader("QR code found"); st.code(qr)
            if url_m:
                p = url_prob(url_m, qr); scores.append(p); verdict(p)

        # 2) OCR text -> email model + links -> URL model
        text = ""
        try:
            import pytesseract
            exe = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            if os.path.exists(exe): pytesseract.pytesseract.tesseract_cmd = exe
            text = pytesseract.image_to_string(img).strip()
        except Exception:
            st.info("Text reading (OCR) is not set up. Install Tesseract (see instructions) and run: pip install pytesseract")
        if len(text) > 20:
            found = True
            st.subheader("Text read from image")
            with st.expander("Show extracted text"): st.text(text)
            if mail_m:
                pe = email_prob(mail_m, text); scores.append(pe); st.write(f"**Email text risk:** {pe:.1%}")
            links = re.findall(r"https?://[^\s<>\"')]+|www\.[^\s<>\"')]+", text)
            if url_m and links:
                d = pd.DataFrame({"url": links, "risk": [url_prob(url_m, l) for l in links]})
                scores.append(d.risk.max()); st.dataframe(d.style.format({"risk": "{:.1%}"}), use_container_width=True)
        if scores:
            st.subheader("Overall"); verdict(max(scores))
        elif not found:
            st.warning("No QR code or readable text found in this image.")
