# inspect_h5.py
import argparse, h5py, numpy as np

def main(path, key=None, head=5):
    print(f"File: {path}")
    with h5py.File(path, "r") as f:
        # lista keys top-level
        print("\n[Datasets nel file]:")
        for k in f.keys():
            d = f[k]
            print(f"  - {k}: shape={d.shape}, dtype={d.dtype}, chunks={d.chunks}, compression={d.compression}")

        # attributi del file
        if len(f.attrs):
            print("\n[Attributi del file]:")
            for k, v in f.attrs.items():
                print(f"  {k} = {v}")

        # se non specifichi --key e c'è un solo dataset, usalo
        if key is None:
            keys = list(f.keys())
            if len(keys) == 0:
                print("\n!! Nessun dataset trovato nel file.")
                return
            if len(keys) > 1:
                print("\n> Più dataset trovati, specifica --key. Prendo il primo per debug.")
            key = keys[0]

        if key not in f:
            print(f"\n!! Dataset '{key}' non trovato. Keys disponibili: {list(f.keys())}")
            return

        dset = f[key]
        print(f"\n[Leggo dataset '{key}'] shape={dset.shape}, dtype={dset.dtype}")

        # carica tutto in RAM (va bene per feature; se enorme, campiona)
        X = dset[...]
        print(f"Caricato: np.array con shape={X.shape}, dtype={X.dtype}")

        # statistiche base
        finite = np.isfinite(X)
        num_finite = finite.sum()
        num_nan    = np.isnan(X).sum()
        num_inf    = np.isinf(X).sum()
        num_nonzero = np.count_nonzero(X)

        print("\n[Statistiche]")
        try:
            print(f"  min={np.nanmin(X):.6f}  max={np.nanmax(X):.6f}  mean={np.nanmean(X):.6f}")
        except ValueError:
            print("  (impossibile calcolare min/max/mean; array vuoto?)")
        print(f"  nonzero={num_nonzero} / {X.size}  ({100.0*num_nonzero/X.size:.4f}%)")
        print(f"  NaN={num_nan}  Inf={num_inf}  finite={num_finite}/{X.size}")

        # prime righe
        if X.ndim == 2 and X.shape[0] > 0:
            h = min(head, X.shape[0])
            print(f"\n[Prime {h} righe (prime 8 colonne)]:")
            with np.printoptions(precision=4, suppress=True, linewidth=120):
                print(X[:h, :min(8, X.shape[1])])
        else:
            print("\n(Nota: mi aspettavo un array 2D [N,D] di feature.)")

        # se tutto è zero, sottolinealo
        if num_nonzero == 0:
            print("\n!! ATTENZIONE: tutte le feature sono 0.0.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True, help="Percorso del file .h5")
    ap.add_argument("--key", default=None, help="Nome del dataset (default: primo trovato)")
    ap.add_argument("--head", type=int, default=5, help="Quante righe mostrare")
    args = ap.parse_args()
    main(args.path, args.key, args.head)
