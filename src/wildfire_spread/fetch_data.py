"""CLI (``wildfire-fetch-data``): fetch the Kaggle dataset for local training.

Two modes:

- **Full** (default): bulk-download the whole dataset in one request, cached on
  disk. This is the way to train off Kaggle on the full data.

      wildfire-fetch-data

- **Subset** (``--incidents``): assemble a small, self-contained local copy with
  only the complete samples for a few fires -- handy for testing the pipeline
  end-to-end without pulling ~83 GB. Point ``data.root_path`` at the output dir.

      wildfire-fetch-data --incidents Dixie Park --out data/subset
      # then set data.root_path: data/subset

Requires Kaggle API credentials (``~/.kaggle/kaggle.json`` or the
``KAGGLE_USERNAME`` / ``KAGGLE_KEY`` environment variables).
"""

import argparse
import os
import shutil

from wildfire_spread import data_source


def _download_file(rel_path: str) -> str:
    """Download a single dataset file via kagglehub; return its local path."""
    import kagglehub

    return kagglehub.dataset_download(data_source.KAGGLE_DATASET, path=rel_path)


def _fetch_into(rel_path: str, out_dir: str) -> None:
    """Fetch ``rel_path`` and copy it under ``out_dir`` (raises FileNotFoundError
    if genuinely absent; re-raises other errors, e.g. rate limits)."""
    try:
        src = _download_file(rel_path)
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        if "404" in msg or "not found" in msg.lower():
            raise FileNotFoundError(rel_path)
        raise RuntimeError(
            f"Failed to fetch {rel_path} from Kaggle ({e}). This is usually API "
            f"rate limiting -- wait a few minutes and retry."
        )
    dst = os.path.join(out_dir, rel_path)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def _required_rel_paths(fire: str, date: str) -> list:
    """All required feature + label files for one (fire, date), as dataset-relative
    paths (derived from feature_manifest so it matches what the model consumes)."""
    from wildfire_spread import feature_manifest as fm

    rels = []
    for category, files in fm.get_all_required_features().items():
        for fname in files:
            rels.append(f"{category}/{fire}/{date}/{fname}")
    rels += [
        f"hrrr/{fire}/{date}/label_MASSDEN.tif",
        f"data/perimeters/polygons/{fire}/{date}/label.tif",
        f"data/perimeters/linestrings/{fire}/{date}/label.tif",
    ]
    return rels


def fetch_subset(incidents: list, out_dir: str, limit: int | None) -> None:
    """Assemble a local dataset of complete samples for ``incidents`` in ``out_dir``."""
    import pandas as pd

    out_dir = os.path.abspath(out_dir)
    os.makedirs(os.path.join(out_dir, "catalog"), exist_ok=True)

    # Manifest first -- the loader needs it, and it lists the candidate samples.
    manifest_local = _download_file(data_source.MANIFEST_REL)
    shutil.copy2(manifest_local, os.path.join(out_dir, data_source.MANIFEST_REL))
    df = pd.read_csv(manifest_local).astype({"fire_name": str, "date": str,
                                             "data_type": str})
    ready = df[(df["status"] == "ready") & (df["data_type"] == "linestring")]
    candidates = [
        (f, d) for f, d in zip(ready["fire_name"], ready["date"])
        if f in set(incidents)
    ]
    if not candidates:
        raise SystemExit(f"No ready samples found for incidents={incidents}.")

    kept = 0
    for fire, date in candidates:
        if limit is not None and kept >= limit:
            break
        rels = _required_rel_paths(fire, date)
        try:
            for rel in rels:
                _fetch_into(rel, out_dir)
        except FileNotFoundError as missing:
            # Sample is incomplete (missing a required modality) -> drop it, and
            # remove any partial files so the subset only holds complete samples.
            print(f"  skip {fire}/{date}: incomplete ({missing})")
            for sub in ("data/perimeters/linestrings", "data/perimeters/polygons",
                        "data/perimeters/intense_heat", "hrrr", "landfire",
                        "gridmet_cropped", "population"):
                shutil.rmtree(os.path.join(out_dir, sub, fire, date),
                              ignore_errors=True)
            continue
        kept += 1
        print(f"  fetched {fire}/{date} ({kept} complete)")

    if kept == 0:
        raise SystemExit("No complete samples were fetched.")
    print(f"\nWrote {kept} complete samples to:\n  {out_dir}\n")
    print(f"Train against it with:\n  data.root_path: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--incidents", nargs="+", metavar="FIRE",
        help="Fetch only these fires' complete samples (subset mode) instead of "
             "the full dataset.",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="In subset mode, cap the number of samples fetched.",
    )
    parser.add_argument(
        "--out", default="data/subset",
        help="In subset mode, output directory (default: data/subset).",
    )
    args = parser.parse_args()

    if args.incidents:
        print(f"Assembling a local subset for {args.incidents} in {args.out} ...")
        fetch_subset(args.incidents, args.out, args.limit)
        return

    print(
        f"Bulk-downloading the full '{data_source.KAGGLE_DATASET}' dataset "
        f"(~83 GB) via kagglehub. This can take a while..."
    )
    root = data_source.download_dataset()
    print(f"\nDataset available at:\n  {root}\n")
    print(
        "Train against it with either:\n"
        f"  - data.root_path: {root}\n"
        "  - data.root_path: kaggle   (the kagglehub cache is reused)"
    )


if __name__ == "__main__":
    main()
