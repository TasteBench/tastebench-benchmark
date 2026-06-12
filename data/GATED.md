# Gated data

Three inputs are not redistributable in the public release of this benchmark:

1. **NECTAR sensory + ingredient + nutrition CSVs** — `data/consolidated_datasets/nectar_consolidated_*.csv`, plus the derivative label files `shared/data/nectar_product_labels.csv` and `food_similarity/zero_shot_baselines/data/product_labels_manually_cleaned.csv`. These contain participating brand identities and are NDA-protected by NECTAR.
2. **NECTAR product images** — `data/product_images/cropped/`. The packaging-cropped photos are NECTAR-owned and fall under the same NDA.
3. **Taste Like CPG product directory** — `data/taste_like/*.csv`. NECTAR-acquired (November 2024). Public availability of this data via the original taste-like.com website is uncertain post-acquisition; we ship it gated alongside NECTAR's own data so that the cross-reference deobfuscation attack against the public Kaggle competition (matching public Taste Like features against the obfuscated bundle to identify NECTAR products by elimination) is not made trivial by this repo.

These files are deliberately excluded from version control (see `.gitignore`) and are not part of the public release.

## What is *not* gated

- The **TasteBench Kaggle competition** dataset (`tastebench-challenge-2026`), which is a deliberately obfuscated, zero-shot release: NECTAR products are interleaved with samples from the Taste Like CPG product directory, all product codes are renumbered, and labels are withheld. See `kaggle_tastebench/generate_data/generate_kaggle_datasets.ipynb` for the construction.
- **All rendered tables and analysis artifacts**: out-of-fold prediction CSVs (`food_similarity/results/oof_predictions/`), human-baseline tables and figures (`human_baseline/results/`), CI tables, and rendered LaTeX (`rendered_tables/`). These are sufficient to reproduce every reported number and re-render every table and figure without access to the gated data.
- **Public datasets** the pipeline depends on: FoodAtlas v4.0 and FooDB (both fetched via `data/download_public.sh`), and the FART train/val/test splits (fetched via `molecular/src/data/download.py`).

## How to request access

All researchers request access through the same route: the TasteBench
data-access Google Form at
<https://docs.google.com/forms/d/e/1FAIpQLSdYXkB1yEOt_gMBrnHIpHv_xX9peh5NS1kdbfuY8-6-77kSug/viewform>.
Approval grants access to a private Kaggle Dataset holding the four
NECTAR CSVs, the cropped product images, and the Taste Like CPG
directory CSVs. The Croissant metadata for this bundle ships at
`croissant/nectar.json`.

Once your request is approved you receive the Kaggle Dataset URL, which
you then download and unpack as described below.

## Downloading the bundle

1. Complete the Google Form to receive the Kaggle Dataset URL, then open it in your browser.
2. Click **Download** on the Kaggle Dataset page. Depending on your browser and Kaggle's delivery path, you will end up with one of:
   - A folder named `archive/` directly (some setups auto-extract on download), or
   - A zip file `archive.zip`, which you'll need to extract: `unzip archive.zip -d archive`.

   In either case, the resulting `archive/` folder contains four NECTAR CSVs plus image and Taste Like contents. The image and Taste Like contents may appear as `images.zip` and `taste_like.zip` (Kaggle's native bundle layout) or as already-extracted `images/` and `taste_like/` directories — the unpack script in the next step accepts both forms.

## Unpacking into the pipeline

The Kaggle Dataset uses the flat layout convention: four CSVs at the top level plus `images.zip` (cropped product photos) and `taste_like.zip` (Taste Like CPG directory). The recommended path is the one-command helper script.

From the project root (the repository root):

```bash
bash data/unpack_nectar_bundle.sh ~/Downloads/archive
```

The script copies each CSV to its target subdirectory, places the image and Taste Like contents (extracting `images.zip`/`taste_like.zip` or copying the already-extracted directories), and verifies every expected file is present. If you would rather copy by hand (e.g., to debug a failure), the file-to-folder mapping is:

| File in the downloaded bundle | Target folder (relative to project root) |
|---|---|
| `nectar_consolidated_ingredients_nutrition.csv` | `data/consolidated_datasets/` |
| `nectar_consolidated_sensory_rating.csv` | `data/consolidated_datasets/` |
| `nectar_product_labels.csv` | `shared/data/` |
| `product_labels_manually_cleaned.csv` | `food_similarity/zero_shot_baselines/data/` |
| `images.zip` (extract contents) | `data/product_images/` (creates `cropped/<year>/<category>/<product_code>/<view>.jpg`) |
| `taste_like.zip` (extract contents) | `data/taste_like/` (5 CSVs from the Taste Like CPG product directory) |

After unpacking, the artifacts sit at:

```
data/consolidated_datasets/nectar_consolidated_ingredients_nutrition.csv
data/consolidated_datasets/nectar_consolidated_sensory_rating.csv
data/product_images/cropped/<year>/<category>/<product_code>/<view>.jpg
shared/data/nectar_product_labels.csv
food_similarity/zero_shot_baselines/data/product_labels_manually_cleaned.csv
data/taste_like/*.csv
```

These are the paths `food_similarity/prepare_data.py`, `human_baseline/human_panelist_baseline.py`, and the LLM zero-shot baselines read from. With the bundle in place, the Tier 1 retraining path (`bash food_similarity/reproduce.sh`) reproduces all rendered artifacts byte-identically (subject to BCa CI bootstrap seed = 42 and joblib worker scheduling).

## Verifying without the gated data

You can verify all rendered numbers from the committed artifacts alone:

- `food_similarity/results/oof_predictions/` contains every leave-one-out prediction the food-similarity tables depend on (including the LLM predictions, which cost real money to regenerate via the OpenRouter API).
- `food_similarity/scripts/render_*.py` and `molecular/scripts/render_*.py` re-render every table from those OOFs and the molecular parquet predictions.
- `human_baseline/results/` contains the human-baseline summary, group-size curve data, per-category comparisons, and split-half reliability JSON used to render the human-baseline table and the group-size curve figure.
- `molecular/results/` contains the GNN grid-search outputs (12 trained checkpoints + per-run metrics) used for the molecular tables.

The entire numerical content of every rendered table is committed and rerunnable from public inputs. The gated NECTAR raw ratings are needed only to regenerate the OOFs from scratch.
