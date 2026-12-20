# Session-based next-item recommendation (YooChoose)

How to run the two deliverables of this project on Windows:

| File | What it is |
| --- | --- |
| `04_YooChoose_Data_Preprocessing_fixed_executed_fairpool.ipynb` | The notebook: cleaning, EDA, preprocessing, 11 methods, evaluation. Already executed, all outputs saved. Your copy may carry a suffix such as `-4d48b487`; the name does not matter. |
| `app.py` | The Streamlit application: one file, runs the same workflow on any click log, plus a general tabular workspace. If your copy is named differently (for example `app-aa8a888a.py`), either rename it to `app.py` or use its real name in the `streamlit run` command below. |
| `yoochoose-clicks.dat` | The raw click log (you already have it). Needed only to re-run the notebook. |
| `yoochoose-buys.dat` | Optional, used by the buys cleaning demonstration only. |

Everything below is run from the folder that holds these files. The Python launcher on Windows is `py`.

---

## 1. Install the Python packages

```bat
py -m pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

The GRU4Rec section of the notebook (and the optional GRU4Rec method in the app) needs TensorFlow. Everything else runs without it:

```bat
py -m pip install tensorflow-cpu
```

For the app only:

```bat
py -m pip install streamlit pandas numpy matplotlib scikit-learn openpyxl
```

`openpyxl` is what lets the app read and write Excel files. TensorFlow is optional there too.

---

## 2. Run the notebook

1. Put `yoochoose-clicks.dat` **in the same folder as the notebook**. `yoochoose-buys.dat` is optional.
   The loader also looks in `./yoochoose-data`, in `/content` and `/content/yoochoose-data` (Colab), and in a
   `CUSTOM_DATA_DIR` variable you can set in the first code cell. Accepted names:
   `yoochoose-clicks.dat` / `.csv` / `.xlsx`.
2. Open the notebook in Jupyter, JupyterLab or VS Code, choose the kernel that has the packages above, then run
   **Kernel, Restart & Run All** (VS Code: **Run All**).
3. Wait. The run takes roughly 3 to 5 minutes on a laptop, of which about 110 seconds is GRU4Rec training. The
   1.49 GB click file is read in 1,000,000-row chunks, so the full 33 million rows are never held in memory.
4. When it finishes, check that the last cell printed the final summary table. Saved outputs stay inside the
   notebook, so it can be read or shown without running it again.

What the notebook writes next to itself: `cleaned_yoochoose_clicks.csv`, `preprocessing` tables
(`preprocessed_yoochoose_clicks.csv`, `session_features.csv`, `train/validation/test_sessions.csv`,
`encoded_item_mapping.csv`), the fitted scalers and encoders, and a `models/` folder with the trained models,
the PrefixSpan rules, the GRU4Rec model and `experiment_metadata.json`.

TensorFlow is needed only to re-run the notebook end to end: without it the run stops at section 4.5B (GRU4Rec
training), and the comparison tables that come after it do not get rebuilt. The delivered notebook is already
executed, so nothing has to be re-run to show results: its saved outputs include GRU4Rec and the full comparison.

---

## 3. Run the Streamlit app

Open the folder that contains `app.py` in VS Code (**File > Open Folder**), then open a terminal in that folder
(**Terminal > New Terminal**) and run:

```powershell
py -m streamlit run app.py
```

PowerShell and the VS Code terminal are fine as they are; no `cd` is needed because the terminal already starts in
the open folder. If you use **cmd.exe** instead, change folder first with `cd /d "E:\Data Mining\project"` and
then run the same `py -m streamlit run app.py`. If your copy of the app has a different name, use that name in the
command.

The browser opens at `http://localhost:8501`. To stop the app, press `Ctrl+C` in the terminal.

### Sidebar (always visible)

1. **Workflow**: choose `Session recommendation (click log)` for this project, or
   `General tabular analysis` for the generic dataset workspace.
2. **Source**: three options.
   - `Upload a file` for a small CSV or Excel file.
   - `File path on this computer` for the large YooChoose file. Paste the full path, for example
     `E:\Data Mining\project\yoochoose-clicks.dat`, and press **Load file**. Use this instead of uploading:
     it reads the file in place with a row cap, so a 1.5 GB log does not have to travel through the browser.
   - `Synthetic demo click log` for a generated log, useful for a quick demo with no data at hand.
3. **Maximum rows to load**: default 300,000. Raise it if you want more of the file; the app stays responsive at
   the default.
4. **First row is a header**: leave on `auto`. The `.dat` file has no header and the app detects that.

### Session recommendation workflow

1. **Tab 1, Data and mapping.** Check the dropdowns. For the YooChoose `.dat` file the app suggests
   session = `column_1`, item = `column_3`, timestamp = `column_2`; the category column is optional and can stay
   on `(none)`, or you can point it at `column_4`. Set **Max clicks kept** (default 200,000), then press
   **Build sessions**. A cleaning summary and the first rows appear, with a CSV download of the cleaned clicks.
2. **Tab 2, EDA.** Session length and duration distributions, repeat rate, catalogue size.
3. **Tab 3, Preprocessing.** Encoded clicks, engineered session features, class imbalance, CSV downloads.
4. **Tab 4, Models and evaluation.** Leave the defaults (15,000 training sessions, 3,000 validation,
   3,000 test), keep the six ML models selected, then press **Run the comparison**. It takes about one to three
   minutes. The tab then shows the validation table, the test table, the pool coverage and ceiling, the new-item
   sensitivity table, the top-10 list per session and a session inspector.
   - To include the deep model, install `tensorflow-cpu`, restart the app, then tick **Add GRU4Rec** before
     running. Without TensorFlow the checkbox is disabled and the other ten methods still run.
5. **Tab 5, Export.** Validation and test tables, pool coverage, sensitivity, top-10 examples, a JSON run summary,
   the trained models as a pickle, and the cleaned data as CSV or Excel.

### General tabular analysis workflow

Pick `General tabular analysis` in the sidebar, load any CSV or Excel file, then work through
**Overview, Cleaning, EDA, Visualisation, Preprocessing, Modelling, Export**. It profiles the columns, cleans
missing values, duplicates, constants and IQR outliers, builds charts, and trains classifiers, regressors or
clusterers with the usual metrics (accuracy, precision, recall, F1, confusion matrix, ROC-AUC, MAE, MSE, RMSE,
R-squared, silhouette, Davies-Bouldin) and an export of the results.

---

## 4. Reading the numbers correctly

- The **notebook's saved numbers are the project results** quoted in the report and the slides. They come from
  one specific sample: 199,998 clicks, 55,849 sessions, seed 42, and a fixed evaluation protocol.
- The **app recomputes everything from the file you load**. A different row cap, a different file or a different
  column mapping will give different numbers. That is expected, and the app says so on screen.
- Every method in both places is scored on the **same candidate pool** for the same sessions, with the same
  repeat rule. The pool ceiling and the coverage are reported next to the scores, so a Recall@10 of 0.32 is read
  against a ceiling of 0.35, not against 1.0.
- The **test split was already inspected** in an earlier run of this notebook. It is reported as a single
  re-evaluation under a protocol frozen on validation, not as a fresh holdout.

---

## 5. Common problems

| Symptom | Fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'streamlit'` | `py -m pip install streamlit` and run the app with the same `py` |
| `ModuleNotFoundError: No module named 'tensorflow'` | `py -m pip install tensorflow-cpu`, or skip the GRU4Rec section |
| `FileNotFoundError: Could not find YooChoose clicks dataset` | The `.dat` file is not next to the notebook. Move it there or set `CUSTOM_DATA_DIR` |
| App is slow or the browser tab freezes | Lower **Maximum rows to load** in the sidebar and press **Load file** again |
| `Address already in use` | Another Streamlit is running. Close it, or run `py -m streamlit run app.py --server.port 8502` |
| Excel upload fails | `py -m pip install openpyxl` |
| Notebook kernel dies during GRU4Rec | Close other programs and rerun, or stop before section 4.5B. The delivered notebook already has GRU4Rec and the comparison saved, so no rerun is needed just to show results |

---

## 6. Where the raw data comes from

Official YooChoose archive (RecSys Challenge 2015):
`https://s3-eu-west-1.amazonaws.com/yc-rdata/yoochoose-data.7z`

Extract it and keep `yoochoose-clicks.dat` (required) and `yoochoose-buys.dat` (optional) next to the notebook.
The team already has the extracted copy, so this is only needed on a new machine.

If you only want to see the application running and have no data at hand, choose
**Synthetic demo click log** in the sidebar: it generates a click log, so the whole
session workflow runs with no download at all.

---

## 7. Saving a trained model and using it again

The Export tab of the general workspace writes every fitted pipeline to
`trained_models.pkl`. To use one after a restart, open the Modelling tab, load that
file under **Reuse a pipeline you saved earlier**, pick a pipeline and score a new CSV
or Excel file with it. Nothing is retrained: the saved model predicts directly, and the
predictions download as a CSV.
