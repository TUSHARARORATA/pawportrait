# PawPortrait

**Better photos, more funding for rescue pets.** Built for the PetFinder.my *AI Fur Good* hackathon on Kaggle.

Live demo: https://tushararorata.github.io/pawportrait/  
Training notebook (public): https://www.kaggle.com/code/tushararora10/pawportrait-photo-coach-and-needs-a-boost-models  
Demo video (2 min): https://youtu.be/i88SrHLq5XM

PawPortrait is a free photo coach for shelters and rescuers. Upload a pet photo and a small AI model, running entirely in your browser, will:

1. **Score the photo** ("better than N% of shelter photos") and give concrete tips: show the eyes, get closer, avoid blur, remove text overlays.
2. **Make a fundraising card** with the pet's name and a QR code that links straight to the shelter's donation page.
3. **Rank a shelter's pets by risk of a long wait** (the "needs-a-boost" queue), so volunteers make cards for the pets who need them most.

Photos never leave the device. There's no server and no per-user inference cost.

## Models and validation

The models are trained in a Kaggle notebook (`notebook/pawportrait_train.ipynb`) on the PetFinder.my starter datasets.

- **Embedding:** CLIP ViT-B/32 vision encoder (OpenAI, MIT licence), int8 ONNX export from `Xenova/clip-vit-base-patch32`. It runs in the browser with onnxruntime-web.
- **Heads:** plain linear and logistic models stored as JSON (`web/heads.json`, 81 KB). Anyone can retrain them with scikit-learn.

Every result below is 5-fold cross-validated:

| Model | Result | Baseline |
|---|---|---|
| Photo appeal (Pawpularity, 9,912 photos) | RMSE 18.01, Spearman 0.44 | RMSE 20.59 if you always guess the mean |
| 12 composition flags | AUC 0.84 to 0.99 | 0.5 |
| Slow adoption, 100+ days (14,652 pets, folds grouped by rescuer) | AUC 0.743 using photo + profile; 0.715 from the photo alone | 0.671 from the profile alone |

Pets in the top 10% of predicted risk are **2.24×** as likely as average to wait more than 100 days.

**Browser vs notebook:** on 60 held-out pets, the browser's appeal scores correlate 0.966 with the notebook's (mean gap 1.6 points out of 100).

## What is simulated

- The pay-what-you-want HD unlock is a demo dialog. No real payment is taken.
- The sponsor slot is a mock-up.

## Run locally

```bash
node serve.mjs   # http://127.0.0.1:8746
```

## Credits and licences

- Pet data and demo photos: PetFinder.my starter datasets, used under the competition rules with credit to PetFinder.my.
- CLIP model: OpenAI (MIT licence).
- onnxruntime-web (MIT) and qrcode-generator (MIT).
- PawPortrait code: MIT.
