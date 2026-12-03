import argparse
import json
from pathlib import Path
import csv 

import numpy as np
from sklearn.metrics import f1_score

from src.data import get_arrays
from src.denoise import denoise, mse, psnr
from src.features import extract
from src.models import SVM, Softmax
from src.noise import add_noise

## parameter : 
FILTERS = ("none", "box", "gaussian", "median", "bilateral")
SIGMAS = (0.0, 0.05, 0.10, 0.20, 0.30)
FEATURES = ("hog", "pixels")
CLASSIFIERS = ("svm", "softmax")
MODELS = {"svm": SVM, "softmax": Softmax}

def sub_args(args, **kw):
    d = vars(args).copy()
    d.update(kw)
    return argparse.Namespace(**d)


def filter_sigma(name, sigma, args):
    return max(0.02, 0.5 * sigma) if name == "bilateral" else args.filter_sigma


def c_for(args, clf):
    return getattr(args, f"c_{clf}", None) or args.C


def run_grid(args, xs, ys, xt, yt):
    rows, models = [], {}
    for feature in FEATURES:
        ftr = extract(xs.astype(np.float32) / 255.0, feature)
        for clf in CLASSIFIERS:
            model = MODELS[clf](C=c_for(args, clf)).fit(ftr, ys)
            models[(feature, clf)] = model
            for filt in FILTERS:
                for sigma in SIGMAS:
                    a = sub_args(args, feature=feature, classifier=clf, filter=filt,
                                 filter_sigma=filter_sigma(filt, sigma, args))
                    m = evaluate(a, sigma, model, xt, yt)
                    rows.append(m)
                    print(json.dumps(m), flush=True)
    return rows, models

def write_csv(rows, path):
    keys = ["noise_std", "filter", "feature", "classifier", "seed",
            "psnr", "mse", "accuracy", "macro_f1"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})


def evaluate(args, sigma, model, xt, yt):
    clean = xt.astype(np.float32) / 255.0
    den = denoise(add_noise(xt, sigma, args.seed), args.filter, args.kernel_size, args.filter_sigma)
    pred = model.predict(extract(den, args.feature))
    p = psnr(clean, den)
    return {
        "noise_std": sigma,
        "filter": args.filter,
        "feature": args.feature,
        "classifier": args.classifier,
        "seed": args.seed,
        "psnr": round(p, 2) if np.isfinite(p) else 100.0,
        "mse": round(mse(clean, den), 6),
        "accuracy": float((pred == yt).mean()),
        "macro_f1": float(f1_score(yt, pred, average="macro")),
    }

def plot_curves(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for feature in FEATURES:
        for clf in CLASSIFIERS:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for filt in FILTERS:
                sub = sorted((r for r in rows if r["feature"] == feature
                              and r["classifier"] == clf and r["filter"] == filt),
                             key=lambda r: r["noise_std"])
                s = [r["noise_std"] for r in sub]
                axes[0].plot(s, [r["psnr"] for r in sub], "o-", label=filt)
                axes[1].plot(s, [r["accuracy"] for r in sub], "o-", label=filt)
            axes[0].set(xlabel="noise std", ylabel="PSNR (dB)", title=f"PSNR / {feature} / {clf}")
            axes[1].set(xlabel="noise std", ylabel="accuracy", title=f"accuracy / {feature} / {clf}")
            axes[0].legend(); axes[1].legend(); fig.tight_layout()
            fig.savefig(out / f"curves_{feature}_{clf}.png", dpi=150)
            plt.close(fig)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--noise-std", type=float, default=0.10)
    p.add_argument("--filter", default="none")
    p.add_argument("--kernel-size", type=int, default=3)
    p.add_argument("--filter-sigma", type=float, default=1.0)
    p.add_argument("--classifier", default="svm")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--run-all", action="store_true")
    p.add_argument("--tune",action="store_true") ## tune hyperparams
    p.add_argument("--feature",default="hog")
    args = p.parse_args()   

    ## train , val , test 
    (xs, ys), (xv, yv), (xt, yt) = get_arrays(args.data_dir, seed=args.seed)

    if args.max_samples:
        n = args.max_samples
        xs, ys,xv,yv,xt, yt = xs[:n], ys[:n], xv[:n],yv[:n],xt[:n], yt[:n]


    if args.tune: 
        fva = extract(xv.astype(np.float32) / 255.0, args.feature) 
        ftr = extract(xs.astype(np.float32) / 255.0, args.feature) 
        for C in (0.001,0.01,0.1,1.0,10.0): 
            m = MODELS[args.classifier](C=C).fit(ftr,ys) 
            print(f"At hyperparams C{C} we have val_acc {float((m.predict(fva)==yv).mean()):.4f}")
        return 

    # model = SVM(C=args.C).fit(extract(xs.astype(np.float32) / 255.0, args.feature), ys)

    model = MODELS[args.classifier](C=args.C).fit(extract(xs.astype(np.float32) / 255.0, args.feature), ys)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    
    if args.run_all: 
        rows, _ = run_grid(args,xs,ys,xt,yt) 
        write_csv(rows,out/"results.csv") 
        plot_curves(rows,out)
        return 
    
    
    for sigma in (args.noise_std,): 
        metrics = evaluate(args, sigma, model, xt, yt)
        dest = out / f"noise_{sigma:.2f}" if args.run_all else out
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics))


if __name__ == "__main__":
    main()
