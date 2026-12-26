# %% [markdown]
# # PawPortrait: photo coach and "needs a boost" models for PetFinder.my AI Fur Good
#
# This notebook trains the small models behind PawPortrait, a fundraising tool that runs in the browser.
#
# * **Embedding model:** CLIP ViT-B/32 vision encoder (OpenAI, MIT licence), using the int8 ONNX export
#   `Xenova/clip-vit-base-patch32/onnx/vision_model_quantized.onnx`. The browser app runs exactly the same
#   file with onnxruntime-web, so the numbers here are the numbers users get.
# * **Heads** (plain linear and logistic models, so any shelter or PetFinder.my engineer can retrain them with scikit-learn):
#   1. Appeal: predicts Pawpularity (0 to 100) from the photo.
#   2. Composition: 12 photo flags (Eyes, Face, Near, Blur, ...) to give concrete photo tips.
#   3. Slow adoption risk: chance a pet is still unadopted after 100 days (AdoptionSpeed == 4).
#      There's a photo-only version (for the public photo coach) and a photo + profile version (for the shelter queue).
# * **Validation:** 5-fold cross-validation against simple baselines. Adoption folds are grouped by RescuerID,
#   so a rescuer's pets never appear in both train and test.
#
# Data: PetFinder.my starter datasets (Adoption Prediction, Pawpularity), used under the competition rules with credit to PetFinder.my.

# %%
import os, sys, glob, json, time, math, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime==1.20.1"], check=False)
import numpy as np, pandas as pd
from PIL import Image
import onnxruntime as ort
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import KFold, GroupKFold, StratifiedKFold
from sklearn.metrics import mean_squared_error, roc_auc_score, brier_score_loss
from scipy.stats import spearmanr

SEED = 42
rng = np.random.default_rng(SEED)
OUT = "/kaggle/working"
os.makedirs(f"{OUT}/web", exist_ok=True)

# %% [markdown]
# ## 1. Find the data

# %%
ROOT = "/kaggle/input"
def find(pattern):
    hits = sorted(glob.glob(f"{ROOT}/**/{pattern}", recursive=True))
    return hits

paw_csv = [p for p in find("train.csv") if "pawpularity" in p.lower()]
ado_csv = [p for p in find("train.csv") if "adoption" in p.lower()]
print("pawpularity csv:", paw_csv)
print("adoption csv:", ado_csv)
paw_csv, ado_csv = paw_csv[0], ado_csv[0]
PAW_IMG = os.path.join(os.path.dirname(paw_csv), "train")
if not os.path.isdir(PAW_IMG):
    PAW_IMG = os.path.join(os.path.dirname(os.path.dirname(paw_csv)), "train")
ADO_IMG = [d for d in glob.glob(f"{ROOT}/**/train_images", recursive=True) if "adoption" in d.lower()][0]
print(PAW_IMG, len(os.listdir(PAW_IMG)))
print(ADO_IMG, len(os.listdir(ADO_IMG)))

paw = pd.read_csv(paw_csv)
ado = pd.read_csv(ado_csv)
print(paw.shape, ado.shape)
paw.head()

# %% [markdown]
# ## 2. CLIP image embeddings (the same ONNX file and preprocessing as the browser)

# %%
import urllib.request
ONNX_URL = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx"
ONNX_PATH = "/kaggle/working/vision_model_quantized.onnx"
if not os.path.exists(ONNX_PATH):
    urllib.request.urlretrieve(ONNX_URL, ONNX_PATH)
sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
print([(i.name, i.shape) for i in sess.get_inputs()], [(o.name, o.shape) for o in sess.get_outputs()])

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

def preprocess(path):
    """Shortest side to 224 (bicubic), centre crop 224, CLIP normalisation. Mirrored in web/app.js."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = 224 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    w, h = im.size
    l, t = (w - 224) // 2, (h - 224) // 2
    im = im.crop((l, t, l + 224, t + 224))
    x = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)

IN_NAME = sess.get_inputs()[0].name
OUT_NAMES = [o.name for o in sess.get_outputs()]
EMB_OUT = "image_embeds" if "image_embeds" in OUT_NAMES else OUT_NAMES[0]

def embed(paths, bs=32):
    from concurrent.futures import ThreadPoolExecutor
    embs = []
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        for i in range(0, len(paths), bs):
            batch = np.stack(list(ex.map(preprocess, paths[i:i + bs])))
            e = sess.run([EMB_OUT], {IN_NAME: batch})[0]
            e = e / np.linalg.norm(e, axis=1, keepdims=True)
            embs.append(e.astype(np.float32))
            if i % (bs * 50) == 0:
                print(f"{i}/{len(paths)}  {time.time() - t0:.0f}s", flush=True)
    return np.concatenate(embs)

paw_paths = [os.path.join(PAW_IMG, f"{i}.jpg") for i in paw.Id]
X_paw = embed(paw_paths)
np.save(f"{OUT}/X_paw.npy", X_paw)

# first photo of each adoption profile (pets with no photo are kept for the profile-only baseline)
ado["img"] = [os.path.join(ADO_IMG, f"{p}-1.jpg") for p in ado.PetID]
ado["has_img"] = ado.img.map(os.path.exists)
print("adoption pets with a photo:", ado.has_img.mean().round(3))
ado_i = ado[ado.has_img].reset_index(drop=True)
X_ado = embed(ado_i.img.tolist())
np.save(f"{OUT}/X_ado.npy", X_ado)

# %% [markdown]
# ## 3. Appeal head: Pawpularity from the photo
# Baseline = predict the training-fold mean. Pawpularity from photos is known to be a weak signal
# (the 2021 contest's best RMSE was about 16.8 vs about 20.6 for the mean), so we report it honestly.

# %%
y = paw.Pawpularity.values.astype(float)
kf = KFold(5, shuffle=True, random_state=SEED)
oof = np.zeros(len(y)); oof_base = np.zeros(len(y))
alphas = [1, 3, 10, 30]
best = None
for a in alphas:
    o = np.zeros(len(y))
    for tr, va in kf.split(X_paw):
        m = Ridge(alpha=a).fit(X_paw[tr], y[tr]); o[va] = m.predict(X_paw[va])
    r = mean_squared_error(y, o) ** 0.5
    print(f"alpha={a}: RMSE {r:.3f}")
    if best is None or r < best[1]: best = (a, r, o)
ALPHA, rmse, oof = best
for tr, va in kf.split(X_paw): oof_base[va] = y[tr].mean()
rmse_base = mean_squared_error(y, oof_base) ** 0.5
rho = spearmanr(y, oof).correlation
print(f"Appeal: RMSE {rmse:.3f} vs mean baseline {rmse_base:.3f}; Spearman {rho:.3f}")
appeal = Ridge(alpha=ALPHA).fit(X_paw, y)
# percentile table so the app can say "better than N% of shelter photos"
pct_table = np.percentile(oof, np.arange(0, 101)).round(3).tolist()

# error analysis: where does it miss?
paw["oof"] = oof; paw["err"] = paw.oof - paw.Pawpularity
flags = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
err_by_flag = {f: {"rmse_flag1": float(np.sqrt((paw.loc[paw[f] == 1, "err"] ** 2).mean())),
                   "rmse_flag0": float(np.sqrt((paw.loc[paw[f] == 0, "err"] ** 2).mean()))} for f in flags}
top_dec = paw.groupby(pd.qcut(paw.Pawpularity, 10, duplicates="drop"))["oof"].mean()
print("mean prediction by true-score decile (shrinkage check):\n", top_dec.round(1))

# %% [markdown]
# ## 4. Composition heads: 12 photo flags → concrete tips

# %%
flag_heads, flag_metrics = {}, {}
for f in flags:
    yf = paw[f].values
    if yf.sum() < 50 or (1 - yf).sum() < 50:
        continue
    o = np.zeros(len(yf))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_paw, yf):
        m = LogisticRegression(C=1.0, max_iter=2000).fit(X_paw[tr], yf[tr]); o[va] = m.predict_proba(X_paw[va])[:, 1]
    auc = roc_auc_score(yf, o)
    m = LogisticRegression(C=1.0, max_iter=2000).fit(X_paw, yf)
    flag_heads[f] = {"w": m.coef_[0].round(6).tolist(), "b": float(m.intercept_[0])}
    flag_metrics[f] = {"auc": round(auc, 3), "prevalence": round(float(yf.mean()), 3)}
    print(f"{f:14s} AUC {auc:.3f}  prevalence {yf.mean():.2f}")
# Which flags move Pawpularity? (honest: correlations are small; tips are framed as "shelter photo best practice")
flag_effect = {f: round(float(paw.loc[paw[f] == 1, "Pawpularity"].mean() - paw.loc[paw[f] == 0, "Pawpularity"].mean()), 2) for f in flags}
print("Pawpularity difference when the flag is present:", flag_effect)

# %% [markdown]
# ## 5. Slow-adoption risk: photo-only and photo + profile
# Target: AdoptionSpeed == 4 (no adoption within 100 days). Folds are grouped by RescuerID.

# %%
ado_i["slow"] = (ado_i.AdoptionSpeed == 4).astype(int)
ys = ado_i.slow.values
groups = ado_i.RescuerID.values
TAB = ["Type", "Age", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "VideoAmt", "PhotoAmt"]
T = ado_i[TAB].astype(float).copy()
T["Age"] = np.log1p(T.Age); T["Fee"] = np.log1p(T.Fee); T["PhotoAmt"] = np.log1p(T.PhotoAmt)
T["desc_len"] = np.log1p(ado_i.Description.fillna("").str.len())
T["pure_breed"] = (ado_i.Breed2 == 0).astype(float)
TAB2 = list(T.columns)
t_mu, t_sd = T.mean().values, T.std().replace(0, 1).values
Tz = ((T.values - t_mu) / t_sd).astype(np.float32)

def cv_logit(X, C=0.5):
    o = np.zeros(len(ys))
    for tr, va in GroupKFold(5).split(X, ys, groups):
        m = LogisticRegression(C=C, max_iter=3000).fit(X[tr], ys[tr]); o[va] = m.predict_proba(X[va])[:, 1]
    return o

o_prior = np.full(len(ys), ys.mean())
o_img = cv_logit(X_ado)
o_tab = cv_logit(Tz)
X_both = np.hstack([X_ado, Tz])
o_both = cv_logit(X_both)
ado_metrics = {name: {"auc": round(roc_auc_score(ys, o), 3), "brier": round(brier_score_loss(ys, o), 4)}
               for name, o in [("prior", o_prior), ("photo_only", o_img), ("profile_only", o_tab), ("photo_plus_profile", o_both)]}
print("slow-adoption base rate:", ys.mean().round(3)); print(ado_metrics)
# top-decile lift: of the 10% the model flags, how many really were slow?
def lift(o):
    k = int(len(o) * 0.1); idx = np.argsort(-o)[:k]; return round(float(ys[idx].mean() / ys.mean()), 2)
for name, o in [("photo_only", o_img), ("profile_only", o_tab), ("photo_plus_profile", o_both)]:
    ado_metrics[name]["top10pct_lift"] = lift(o)
print(ado_metrics)

m_img = LogisticRegression(C=0.5, max_iter=3000).fit(X_ado, ys)
m_both = LogisticRegression(C=0.5, max_iter=3000).fit(X_both, ys)

# %% [markdown]
# ## 6. Export: small JSON heads for the browser + a demo shelter queue

# %%
heads = {
    "model": "Xenova/clip-vit-base-patch32 onnx/vision_model_quantized.onnx (MIT)",
    "preprocess": {"size": 224, "resize": "shortest-side bicubic", "crop": "center", "mean": MEAN.tolist(), "std": STD.tolist()},
    "appeal": {"w": appeal.coef_.round(6).tolist(), "b": float(appeal.intercept_), "pct": pct_table},
    "flags": flag_heads,
    "slow_photo": {"w": m_img.coef_[0].round(6).tolist(), "b": float(m_img.intercept_[0])},
}
json.dump(heads, open(f"{OUT}/web/heads.json", "w"))
metrics = {"n_pawpularity": int(len(y)), "n_adoption_with_photo": int(len(ys)),
           "appeal": {"rmse": round(rmse, 3), "rmse_mean_baseline": round(rmse_base, 3), "spearman": round(rho, 3), "ridge_alpha": ALPHA},
           "flags": flag_metrics, "flag_effect_on_pawpularity": flag_effect, "appeal_error_by_flag": err_by_flag,
           "slow_adoption": ado_metrics, "slow_base_rate": round(float(ys.mean()), 3)}
json.dump(metrics, open(f"{OUT}/metrics.json", "w"), indent=2)
print(json.dumps(metrics["appeal"]), json.dumps(metrics["slow_adoption"]))

# Demo shelter queue: 60 pets held out of training by RescuerID group (scored with a model trained without them).
rescuers = ado_i.RescuerID.unique(); rng.shuffle(rescuers)
hold = set(rescuers[: max(1, len(rescuers) // 50)])
mask = ado_i.RescuerID.isin(hold).values
m_q = LogisticRegression(C=0.5, max_iter=3000).fit(X_both[~mask], ys[~mask])
q = ado_i[mask].copy(); q["risk"] = m_q.predict_proba(X_both[mask])[:, 1]
q["appeal"] = appeal.predict(X_ado[mask])
q = q.sort_values("risk", ascending=False).head(60)
os.makedirs(f"{OUT}/web/demo", exist_ok=True)
demo = []
for _, r in q.iterrows():
    im = Image.open(r.img).convert("RGB"); im.thumbnail((320, 320))
    fn = f"demo/{r.PetID}.jpg"; im.save(f"{OUT}/web/{fn}", quality=80)
    demo.append({"id": r.PetID, "name": (r.Name if isinstance(r.Name, str) else "Unnamed")[:24],
                 "type": "Dog" if r.Type == 1 else "Cat", "age_months": int(r.Age), "fee": int(r.Fee),
                 "photos": int(r.PhotoAmt), "risk": round(float(r.risk), 3), "appeal": round(float(r.appeal), 1),
                 "actually_slow": int(r.slow), "img": fn})
json.dump({"source": "PetFinder.my Adoption Prediction starter dataset (credit: PetFinder.my)", "pets": demo},
          open(f"{OUT}/web/demo_pets.json", "w"))
print("demo pets:", len(demo), "of which actually slow:", sum(d["actually_slow"] for d in demo))

# parity fixtures: embeddings for 5 demo photos, so the browser can check it matches Python
fx = [{"img": d["img"], "emb_head": embed([os.path.join(OUT, "web", d["img"])])[0][:8].round(5).tolist()} for d in demo[:5]]
json.dump(fx, open(f"{OUT}/web/parity.json", "w"))
os.remove(ONNX_PATH)  # don't ship the 89 MB model in outputs; the app loads it from Hugging Face
print(os.listdir(f"{OUT}/web"))
