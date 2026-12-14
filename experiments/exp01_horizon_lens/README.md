# exp01: long-horizon Jacobian lens (E15)

**Status:** designed and pre-registered on 2026-12-13; code and tests written; not run.

**Question.** The Jacobian lens averages over future positions, so it mostly reads what a token contributes to the next few words. If it is restricted to targets 512 or more tokens later, does it read facts at a turn (e.g. "Boston") that the near-future lens misses? That would show whether "J-space does not do fact recall" is partly a near-word bias.

**How.**
- The lens is fitted on the compressor itself (Qwen2.5-7B-Instruct), with Qwen3-8B as a replication.
- Contexts are 8192-token LoCoMo conversation windows.
- One vector-Jacobian product per readout token, split into four distance bins (under 64, 64–511, 512–2047, 2048 and over).
- Two-fold cross-fit by conversation: each conversation is read by a lens fitted only on the other fold.
- All layers are reported; the gate uses the middle half, fixed by formula.

**Gate.** PASS if the far bins beat the near bin on answer-word visibility AUC by at least 0.05 in the middle-half layers, with a conversation-bootstrap interval above 0.

| File | |
|---|---|
| [hypothesis.md](hypothesis.md) | Question, claim, what each outcome means |
| [design.md](design.md) | Pre-registered design |
| [setup.md](setup.md) | How to run, cost, outputs |
| [results.md](results.md) | To fill in |
| [run.sbatch](run.sbatch) | Cluster script |

Feeds exp02: its concept directions come from this lens.
