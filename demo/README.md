# demo/

`app.py` is the RoboEye web app (Streamlit). It is UI only: data loading, validation and the gap rule come
from `src/roboeye/`. Gaps are recomputed live from the label table, so changing the dataset, the labeling
tool or the minimum task size updates every page.

```bash
# from the repository root
pip install -r requirements.txt
streamlit run demo/app.py        # opens http://localhost:8501
```

| Tab | What it answers |
| --- | --- |
| ① Overview | What is in my dataset: clips per task, and the share of each condition level |
| ② Gaps | What is missing: candidate gaps as cards + full task × level matrix with the labeler's human-check kappa |
| ③ Gap detail | Why it is missing and what to do: q value, site-adjusted check, verdict, where to collect, example clips |
| ④ Dataset comparison | How another dataset differs, which of my gaps it fills, what is still missing after merging |
| ⑤ Tool reliability | Accuracy of each labeler vs 300 human labels, cost per hour of video, agreement on unseen sites |
| ⑥ Clip browser | Any clip's 4 frames with every tool's labels (and the human label when available) |

`data/` is the bundle described in [data/README.md](../data/README.md#demo-bundle-demodata). `sample_inputs.json`
lists example settings and what the app shows for them. A step-by-step walkthrough is in
[docs/TUTORIAL.md](../docs/TUTORIAL.md).
