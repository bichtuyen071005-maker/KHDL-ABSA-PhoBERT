"""Ứng dụng web phân tích cảm xúc đa khía cạnh bình luận điện thoại tiếng Việt bằng PhoBERT.

Chạy:  streamlit run app.py
Biến môi trường (không bắt buộc):
  MODEL_DIR  thư mục chứa model.pt, config.json và tokenizer của PhoBERT đã tinh chỉnh
  VN_DIR     thư mục lưu VnCoreNLP (tự tải ở lần chạy đầu)
"""
import os, re, json, time, unicodedata
import numpy as np, pandas as pd
import streamlit as st
import torch, torch.nn as nn
import matplotlib.pyplot as plt, seaborn as sns
from transformers import AutoTokenizer, AutoModel, AutoConfig

# Thư mục mô hình: trên Colab dùng Google Drive; trên máy chủ (Streamlit Cloud) tự tải từ link Drive công khai.
COLAB_DIR = "/content/drive/MyDrive/DoAn_KHDL/phobert_absa"
MODEL_DIR = os.environ.get("MODEL_DIR", COLAB_DIR if os.path.isdir(COLAB_DIR) else os.path.abspath("phobert_absa"))
MODEL_URL = os.environ.get("MODEL_URL", "https://drive.google.com/drive/folders/1iIkRUMTNhzcMtZViIzJVrzWmnoxlxS_4")
VN_DIR    = os.environ.get("VN_DIR", os.path.abspath("vncorenlp"))
torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))

st.set_page_config(page_title="Phân tích cảm xúc đa khía cạnh", page_icon="📱", layout="wide")

ASPECT_VI = {"SCREEN":"Màn hình","CAMERA":"Camera","FEATURES":"Tính năng","BATTERY":"Pin","PERFORMANCE":"Hiệu năng",
             "STORAGE":"Bộ nhớ","DESIGN":"Thiết kế","PRICE":"Giá","GENERAL":"Chung","SER&ACC":"Dịch vụ & phụ kiện"}
LABEL_VI  = {0: "Không nhắc", 1: "Khen", 2: "Trung tính", 3: "Chê"}
COLOR     = {"Khen": "#2e7d32", "Trung tính": "#f9a825", "Chê": "#c62828"}

# ---------- Tiền xử lý: giống hệt lúc huấn luyện (Chương 2) ----------
URL_RE    = re.compile(r"https?://\S+|www\.\S+")
EMOJI_RE  = re.compile("[\U0001F000-\U0001FAFF☀-➿←-⇿⬀-⯿️]+")
KEEP_RE   = re.compile(r"[^0-9a-zA-ZÀ-ỹà-ỹĐđ\s,.!?%/]")
REPEAT_RE = re.compile(r"([a-zà-ỹđ])\1{2,}")
TEENCODE = {
 "ko":"không","k":"không","kh":"không","khg":"không","hok":"không","hông":"không","kg":"không",
 "đc":"được","dc":"được","dk":"được","đk":"được","đx":"được",
 "sp":"sản phẩm","đt":"điện thoại","dt":"điện thoại","mn":"mọi người","vs":"với","r":"rồi",
 "j":"gì","nv":"nhân viên","mk":"mình","mik":"mình","bt":"bình thường","cx":"cũng","ng":"người",
 "trc":"trước","bh":"bao giờ","h":"giờ","ntn":"như thế nào","z":"vậy","fai":"phải","nhìu":"nhiều",
 "thik":"thích","lm":"làm","bin":"pin","wf":"wifi","fb":"facebook","oke":"ok","okie":"ok","okela":"ok",
 "tgdd":"thế giới di động","tgdđ":"thế giới di động","ss":"samsung","ip":"iphone","sd":"sử dụng",
}
def clean(s):
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = URL_RE.sub(" ", s)
    s = KEEP_RE.sub(" ", EMOJI_RE.sub(" ", s))
    s = REPEAT_RE.sub(r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return " ".join(TEENCODE.get(w, w) for w in s.split())

def phobert_config(name):
    # Cấu hình cố định của vinai/phobert-base. Ghi sẵn ở đây vì mô hình gốc trên Hugging Face hiện yêu cầu đăng nhập;
    # toàn bộ trọng số đã tinh chỉnh nằm trong model.pt nên không cần tải gì thêm.
    if "phobert-base" in str(name):
        from transformers import RobertaConfig
        return RobertaConfig(vocab_size=64001, hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
                             intermediate_size=3072, hidden_act="gelu", hidden_dropout_prob=0.1,
                             attention_probs_dropout_prob=0.1, max_position_embeddings=258, type_vocab_size=1,
                             initializer_range=0.02, layer_norm_eps=1e-05, pad_token_id=1, bos_token_id=0, eos_token_id=2)
    return AutoConfig.from_pretrained(name)

class PhoBERTABSA(nn.Module):
    def __init__(self, name, dropout=0.1):
        super().__init__()
        # Chỉ dựng khung PhoBERT từ cấu hình, không tải trọng số gốc (trọng số đã tinh chỉnh nằm trong model.pt):
        # tiết kiệm khoảng 500 MB bộ nhớ và thời gian tải.
        self.bert = AutoModel.from_config(phobert_config(name))
        self.drop = nn.Dropout(dropout)
        self.heads = nn.Linear(self.bert.config.hidden_size, 10 * 4)
    def forward(self, input_ids, attention_mask):
        cls = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.heads(self.drop(cls)).view(-1, 10, 4)

@st.cache_resource(show_spinner="Đang khởi động công cụ tách từ VnCoreNLP (chỉ lần đầu)…")
def load_segmenter():
    # Java (VnCoreNLP) chỉ khởi động được một lần trong mỗi tiến trình, nên tách riêng và lưu bộ nhớ đệm.
    import shutil, urllib.request
    # pyjnius cần JAVA_HOME; máy chủ chỉ có JRE (không có javac) nên tự xác định từ vị trí lệnh java.
    if not os.environ.get("JAVA_HOME") and shutil.which("java"):
        os.environ["JAVA_HOME"] = os.path.dirname(os.path.dirname(os.path.realpath(shutil.which("java"))))
    import py_vncorenlp
    home = os.getcwd()
    # Tự tải 3 tệp cần cho tách từ (không dùng wget, vì máy chủ có thể không có wget).
    base = "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master/"
    for rel in ["VnCoreNLP-1.2.jar", "models/wordsegmenter/vi-vocab", "models/wordsegmenter/wordsegmenter.rdr"]:
        dst = os.path.join(VN_DIR, rel)
        if not os.path.exists(dst) or os.path.getsize(dst) == 0:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            urllib.request.urlretrieve(base + rel, dst + ".part")
            os.replace(dst + ".part", dst)
    try:
        return py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=VN_DIR, max_heap_size="-Xmx512m")
    finally:
        os.chdir(home)

@st.cache_resource(show_spinner="Đang nạp mô hình PhoBERT (lần đầu có thể mất vài phút)…")
def load_model():
    model_dir = MODEL_DIR
    if not os.path.exists(os.path.join(model_dir, "model.pt")):
        import gdown
        gdown.download_folder(MODEL_URL, output=model_dir, quiet=True)
        # Link có thể là thư mục mô hình hoặc thư mục cha: tìm thư mục chứa model.pt
        for root, _, fs in os.walk(model_dir):
            if "model.pt" in fs and "config.json" in fs:
                model_dir = root; break
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = PhoBERTABSA(cfg["MODEL_NAME"])
    state = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu", mmap=True, weights_only=True)
    res = model.load_state_dict(state, strict=False); del state
    bad = [k for k in res.missing_keys + res.unexpected_keys if "position_ids" not in k]
    if bad:
        raise RuntimeError(f"Trọng số không khớp với mô hình: {bad[:5]}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    return cfg, tok, model, dev

seg = load_segmenter()
cfg, tok, model, DEVICE = load_model()
ASPECTS, PB_LEN = cfg["ASPECTS"], cfg["PB_LEN"]

def segment(s):
    s = clean(s)
    return " ".join(seg.word_segment(s)) if s else ""

@torch.no_grad()
def predict(texts, bs=32):
    segs = [segment(t) for t in texts]
    labs, probs = [], []
    for i in range(0, len(segs), bs):
        enc = tok(segs[i:i+bs], padding=True, truncation=True, max_length=PB_LEN, return_tensors="pt").to(DEVICE)
        p = torch.softmax(model(enc["input_ids"], enc["attention_mask"]), -1).cpu()
        labs.append(p.argmax(-1)); probs.append(p.max(-1).values)
    return torch.cat(labs).numpy(), torch.cat(probs).numpy(), segs

def to_frame(df, labs):
    out = df.copy()
    for i, a in enumerate(ASPECTS):
        out[ASPECT_VI[a]] = [LABEL_VI[v] for v in labs[:, i]]
    def summary(r):
        parts = [f"{ASPECT_VI[a]}: {r[ASPECT_VI[a]].lower()}" for a in ASPECTS if r[ASPECT_VI[a]] != "Không nhắc"]
        return "; ".join(parts) if parts else "(không nhận ra khía cạnh nào)"
    out["Kết quả"] = out.apply(summary, axis=1)
    return out

# ---------- Giao diện ----------
with st.sidebar:
    st.header("📱 Về ứng dụng")
    st.write("Phân tích cảm xúc theo **10 khía cạnh** của bình luận điện thoại tiếng Việt bằng mô hình **PhoBERT** "
             "tinh chỉnh trên bộ dữ liệu UIT-ViSFD.")
    st.metric("F1 macro trên tập kiểm tra", "0,704")
    st.metric("Recall lớp Chê", "83,6%")
    st.caption(f"Thiết bị: {'GPU' if DEVICE.type == 'cuda' else 'CPU'}")
    st.caption("Đồ án môn Khoa học dữ liệu ứng dụng – Phạm Nguyễn Bích Tuyền – 2356210055")

st.title("Phân tích cảm xúc đa khía cạnh bình luận khách hàng")
tab1, tab2, tab3 = st.tabs(["✍️ Một bình luận", "📂 Phân tích file CSV", "ℹ️ Mô hình"])

with tab1:
    VD = ["Pin trâu, chụp ảnh đẹp nhưng giá hơi cao so với cấu hình",
          "Máy nóng quá, chơi game lag, nhân viên tư vấn thì nhiệt tình",
          "Màn hình đẹp, thiết kế sang, dùng 5G hao pin kinh khủng"]
    ex = st.selectbox("Chọn câu ví dụ hoặc tự nhập bên dưới", ["(tự nhập)"] + VD)
    txt = st.text_area("Nhập bình luận", value="" if ex == "(tự nhập)" else ex, height=110,
                       placeholder="Ví dụ: pin dùng được 2 ngày, camera hơi mờ, giao hàng nhanh")
    if st.button("Phân tích", type="primary") and txt.strip():
        t0 = time.time()
        labs, probs, segs = predict([txt])
        st.caption(f"Thời gian xử lý: {(time.time()-t0)*1000:.0f} ms · Câu sau khi tiền xử lý: *{segs[0]}*")
        found = [(ASPECT_VI[a], LABEL_VI[labs[0, i]], probs[0, i]) for i, a in enumerate(ASPECTS) if labs[0, i] != 0]
        if not found:
            st.info("Mô hình không nhận ra khía cạnh nào được nhắc đến trong bình luận này.")
        else:
            cols = st.columns(min(len(found), 5))
            for k, (asp, lab, p) in enumerate(found):
                with cols[k % len(cols)]:
                    st.markdown(f"<div style='border-left:6px solid {COLOR[lab]};padding:8px 12px;margin-bottom:8px;"
                                f"background:rgba(127,127,127,.08);border-radius:6px'><b>{asp}</b><br>"
                                f"<span style='color:{COLOR[lab]};font-size:1.2em'>{lab}</span><br>"
                                f"<small>độ tin cậy {p*100:.0f}%</small></div>", unsafe_allow_html=True)
        with st.expander("Xem đầy đủ 10 khía cạnh"):
            st.dataframe(pd.DataFrame({"Khía cạnh": [ASPECT_VI[a] for a in ASPECTS],
                                       "Dự đoán": [LABEL_VI[v] for v in labs[0]],
                                       "Độ tin cậy": [f"{p*100:.0f}%" for p in probs[0]]}),
                         hide_index=True, use_container_width=True)

with tab2:
    st.write("Tải lên file CSV có cột **comment** (bắt buộc) và cột **san_pham** (không bắt buộc, dùng để so sánh sản phẩm).")
    up = st.file_uploader("Chọn file CSV", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        df.columns = [c.strip().lower() for c in df.columns]
        if "comment" not in df.columns:
            st.error("File cần có cột 'comment'."); st.stop()
        df = df.dropna(subset=["comment"]).reset_index(drop=True)
        if "san_pham" not in df.columns:
            df["san_pham"] = "Tất cả"
        t0 = time.time()
        with st.spinner(f"Đang phân tích {len(df)} bình luận…"):
            labs, _, _ = predict(df["comment"].astype(str).tolist())
        res = to_frame(df[["san_pham", "comment"]], labs)
        st.success(f"Đã phân tích {len(df)} bình luận trong {time.time()-t0:.1f} giây.")

        aspv = [ASPECT_VI[a] for a in ASPECTS]
        neg = res[aspv].eq("Chê").any(axis=1)
        none = res[aspv].eq("Không nhắc").all(axis=1)
        c1, c2, c3 = st.columns(3)
        c1.metric("Số bình luận", len(res))
        c2.metric("Có ít nhất 1 khía cạnh bị chê", f"{neg.mean()*100:.1f}%")
        c3.metric("Không nhận ra khía cạnh", f"{none.mean()*100:.1f}%")

        long = res.melt(id_vars=["san_pham"], value_vars=aspv, var_name="Khía cạnh", value_name="Nhãn")
        long = long[long["Nhãn"] != "Không nhắc"]
        left, right = st.columns(2)
        with left:
            st.subheader("Số lượt khen / trung tính / chê")
            cnt = long.groupby(["Khía cạnh", "Nhãn"]).size().unstack(fill_value=0)
            cnt = cnt.reindex(columns=["Khen", "Trung tính", "Chê"], fill_value=0)
            cnt = cnt.loc[cnt.sum(axis=1).sort_values().index]
            fig, ax = plt.subplots(figsize=(6, 4.5))
            cnt.plot.barh(stacked=True, color=[COLOR[c] for c in cnt.columns], ax=ax, width=0.75)
            ax.set_xlabel("Số lượt nhắc"); ax.set_ylabel(""); ax.legend(title="", loc="lower right")
            st.pyplot(fig)
        with right:
            st.subheader("Tỷ lệ chê (%) theo sản phẩm")
            g = long.groupby(["Khía cạnh", "san_pham"])["Nhãn"]
            tab = (g.apply(lambda s: (s == "Chê").mean() * 100)).unstack()
            n = g.size().unstack()
            tab = tab.loc[n.sum(axis=1).sort_values(ascending=False).index]
            fig, ax = plt.subplots(figsize=(1.5 * tab.shape[1] + 3.5, 4.5))
            sns.heatmap(tab, annot=True, fmt=".0f", cmap="Reds", vmin=0, vmax=100, ax=ax,
                        mask=n.loc[tab.index].fillna(0) < 3, cbar_kws={"label": "% chê"})
            ax.set_xlabel(""); ax.set_ylabel("")
            st.pyplot(fig)
            st.caption("Ô trống: khía cạnh được nhắc dưới 3 lần.")

        st.subheader("Kết quả chi tiết")
        f_asp = st.multiselect("Lọc bình luận chê các khía cạnh", aspv)
        view = res if not f_asp else res[res[f_asp].eq("Chê").any(axis=1)]
        st.dataframe(view[["san_pham", "comment", "Kết quả"]], hide_index=True, use_container_width=True, height=320)
        st.download_button("⬇️ Tải kết quả (CSV)", res.to_csv(index=False).encode("utf-8-sig"),
                           "ket_qua_phan_tich.csv", "text/csv")

with tab3:
    st.subheader("So sánh năm mô hình trên tập kiểm tra UIT-ViSFD (2.224 bình luận)")
    st.dataframe(pd.DataFrame({
        "Mô hình": ["PhoBERT (huấn luyện sẵn)", "Logistic Regression", "SVM tuyến tính", "BiLSTM", "Random Forest"],
        "F1 macro": [0.704, 0.627, 0.609, 0.606, 0.465],
        "Recall lớp Chê": [0.836, 0.611, 0.526, 0.588, 0.262]}), hide_index=True, use_container_width=True)
    st.markdown("""
**Quy trình xử lý một bình luận**
1. Làm sạch: chuẩn hóa Unicode, chữ thường, bỏ đường link, emoji, ký tự lặp.
2. Chuẩn hóa teencode (ko → không, đc → được, …).
3. Tách từ tiếng Việt bằng VnCoreNLP.
4. PhoBERT đọc câu và dự đoán 1 trong 4 nhãn (Không nhắc / Khen / Trung tính / Chê) cho từng khía cạnh trong 10 khía cạnh.

**Lưu ý:** mô hình học từ bình luận năm 2018–2020 nên có thể bỏ sót các chủ đề mới (ví dụ chuyện mã hàng ZP/A năm 2026).
""")
