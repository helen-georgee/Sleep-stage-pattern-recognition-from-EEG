import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap
import streamlit as st
from scipy.signal import welch
from scipy.stats import kurtosis, skew

st.set_page_config(page_title="Sleep Stage Classifier", page_icon="🧠", layout="wide")

STAGES = ["W", "N1", "N2", "N3", "REM"]
STAGE_INFO = {
    "W": "Awake",
    "N1": "Drowsy, falling asleep",
    "N2": "Light sleep",
    "N3": "Deep sleep",
    "REM": "REM (dreaming) sleep",
}
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 16), "beta": (16, 30)}
FEATURE_NAMES = list(BANDS) + ["std", "peak_to_peak", "skew", "kurtosis", "jaggedness"]
FS = 100          # sampling rate (Hz)
N_SAMPLES = 3000  # 30 seconds at 100 Hz


@st.cache_resource
def load_model():
    model = joblib.load("sleep_rf_model.joblib")
    return model, shap.TreeExplainer(model)


@st.cache_data
def load_demo():
    d = np.load("demo_epochs.npz")
    return d["X"], d["y"]


def extract_features(epoch):
    """Same 10 features used for training. epoch: 3000 values in microvolts."""
    freqs, psd = welch(epoch, fs=FS, nperseg=400)
    total = psd[(freqs >= 0.5) & (freqs < 30)].sum()
    band_power = [psd[(freqs >= lo) & (freqs < hi)].sum() / total for lo, hi in BANDS.values()]
    shape = [
        epoch.std(),
        np.ptp(epoch),
        skew(epoch),
        kurtosis(epoch),
        np.mean(np.abs(np.diff(epoch))),
    ]
    return np.array(band_power + shape).reshape(1, -1)


def shap_values_for_class(explainer, x, k):
    sv = explainer.shap_values(x)
    vals = sv[k][0] if isinstance(sv, list) else sv[0, :, k]
    return vals, explainer.expected_value[k]


model, explainer = load_model()

st.title("🧠 Sleep Stage Classifier from EEG")
st.write(
    "Predicts the sleep stage of a **30-second EEG epoch** (Fpz-Cz channel, 100 Hz) using a Random "
    "Forest trained on the Sleep-EDF Expanded dataset, then explains the decision with SHAP."
)

# ---------- input ----------
st.sidebar.header("Input")
source = st.sidebar.radio("Choose input", ["Demo epoch", "Upload my own"])

epoch = None
true_stage = None

if source == "Demo epoch":
    demo_X, demo_y = load_demo()
    stage = st.sidebar.selectbox("Sleep stage of the example", STAGES, index=3)
    number = st.sidebar.slider("Example number", 1, 6, 1)
    pos = np.where(demo_y == STAGES.index(stage))[0][number - 1]
    epoch = demo_X[pos].astype(float)
    true_stage = stage
else:
    st.sidebar.caption("A text or CSV file with exactly 3000 numbers (microvolts), one per line or comma-separated.")
    up = st.sidebar.file_uploader("EEG epoch file", type=["txt", "csv"])
    if up is not None:
        try:
            values = np.loadtxt(up, delimiter="," if up.name.endswith(".csv") else None).ravel()
        except Exception:
            values = np.array([])
        if values.size != N_SAMPLES:
            st.error(f"Expected {N_SAMPLES} values (30 s at 100 Hz) but found {values.size}.")
        else:
            epoch = values.astype(float)

if epoch is None:
    st.info("Pick a demo epoch or upload a file to start.")
    st.stop()

# ---------- signal ----------
fig, ax = plt.subplots(figsize=(11, 2.6))
ax.plot(np.arange(N_SAMPLES) / FS, epoch, lw=0.8)
ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Microvolts")
ax.set_title("EEG epoch (Fpz-Cz)")
st.pyplot(fig)
plt.close(fig)

# ---------- prediction ----------
x = extract_features(epoch)
proba = model.predict_proba(x)[0]
k = int(np.argmax(proba))

col1, col2 = st.columns([1, 1.4])
with col1:
    st.subheader("Prediction")
    st.metric("Predicted stage", f"{STAGES[k]}  ({STAGE_INFO[STAGES[k]]})", f"{proba[k]:.0%} confidence")
    if true_stage is not None:
        st.write(f"Expert label for this example: **{true_stage}**")
        if true_stage == STAGES[k]:
            st.success("The model agrees with the expert.")
        else:
            st.warning("The model disagrees with the expert.")

with col2:
    st.subheader("Probability of each stage")
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.barh(STAGES[::-1], proba[::-1])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability")
    st.pyplot(fig)
    plt.close(fig)

# ---------- explanation ----------
st.subheader(f"Why did the model predict {STAGES[k]}?")
st.caption("Red bars push the prediction toward this stage; blue bars push away from it (SHAP).")
vals, base = shap_values_for_class(explainer, x, k)
exp = shap.Explanation(values=vals, base_values=base, data=x[0], feature_names=FEATURE_NAMES)
shap.plots.waterfall(exp, show=False)
fig = plt.gcf()
fig.set_size_inches(8, 4.5)
st.pyplot(fig, bbox_inches="tight")
plt.close(fig)

with st.expander("Feature values for this epoch"):
    st.table({name: [round(float(v), 4)] for name, v in zip(FEATURE_NAMES, x[0])})

st.caption(
    "Educational project. Test accuracy on unseen people: about 77% (leave-one-person-out). "
    "N1 is the hardest stage. Not a medical device and not for diagnosis."
)
