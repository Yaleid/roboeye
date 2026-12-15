# TA feedback and how we addressed it

**Feedback (proposal discussion with the TA, October 2026):** the idea is good; once the system catches the key
information (a gap), it should also analyze the cause, i.e. *why* the gap exists and *what caught it*. Anomaly
detection by itself is not required.

## What we built in response

| The TA asked | What RoboEye does | Where |
| --- | --- | --- |
| **What caught the gap** | Every gap shows which condition and level it is about, which labeler produced the labels (VLM 32B, LoRA 4B, CLIP, or robot metadata), and how far that labeler can be trusted (its kappa vs 300 human labels is printed next to the matrix). Switching the labeler shows how the gap list depends on it. | demo tabs ② and ⑤; `src/roboeye/schema.py` |
| **Evidence** | Observed vs expected counts, a binomial test with Benjamini-Hochberg correction (q value), and the actual clips in the cell next to random clips of the same task | demo tab ③; `src/roboeye/gaps.py` |
| **Why the gap exists** | A site-adjusted expectation separates gaps caused by *which labs collected the data* from gaps every lab shares. Each gap gets one of four verdicts: not explained by site, site-caused, implied by the task, not enough evidence. The causes come from these statistics, not from an LLM's guess. | demo tab ③; [ARCHITECTURE.md](ARCHITECTURE.md#the-gap-rule) |
| **What to do about it** | Each verdict comes with an action: collect on purpose; collect at the site where the condition is common (e.g. press tasks at BAIR); no need to collect; wait for more data | demo tab ③ |
| **Check the explanation** | We tested the "site-caused" explanations on 6 new sites: those gaps disappear there, as predicted, and merging the two datasets fills all 7 of the original gaps | [RESULTS.md §5](RESULTS.md#5-replication-at-6-new-sites-and-merging); demo tab ④ |

The causal analysis uses collection metadata (site, collector) only; we report the site/collector confound as a
limitation rather than claim more than the data supports.
