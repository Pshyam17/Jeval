# E15 hypothesis: a long-horizon Jacobian lens

## Background
The Jacobian lens (Gurnee et al., Anthropic, July 2026) reads a hidden state `h_l,t` as `W_U norm(J_l h_l,t)`, with
`J_l = E[d h_final,t' / d h_l,t]` averaged over all later positions `t' >= t`. Near pairs carry most of the Jacobian's size, not most of the pair count: the same-position term contains the identity skip path, and influence decays with distance, even though in an 8,192-token context only 1.6% of pairs are under 64 tokens apart. So the lens mostly reads what a token contributes to the next few words. Anthropic reports that its "J-space" is not involved in simple fact recall. Yan et al. (arXiv 2608.25347) find the lens's Jacobian energy is mostly short-range.

For agent memory, what matters is what a token contributes to predictions thousands of tokens later: a question in a later session, after compaction.

## Question
If the lens is restricted to targets far in the future, does it read facts and entities at a turn that the near-future lens does not?

## Claim under test
H1. Restricted to targets 512 or more tokens later, the lens on the compressor (Qwen2.5-7B-Instruct) makes a later question's answer word readable at the turns that mention it, beyond the word's own position. It does so more than the same lens restricted to targets under 64 tokens later. This is measured by AUC over turns, in the middle half of the layers.

H0. Far targets give no such advantage: answer words are no more readable in far-target readouts than in near-target ones.

## What each outcome means
- **H1 holds.** "J-space does not do fact recall" is at least partly a bias of averaging over near targets. A lens built for memory, read across a compaction boundary (the channel lens) or across rounds (the iterated lens), is worth building next.
- **H0 holds.** The lens stays a tool for rules and intentions, not facts. We stop pursuing the facts angle with lenses and use probes and attribution for facts.
- **Mixed** (e.g. an advantage only at some layers, or only on Qwen3-8B). Report the curves and do not build on them until a second sample replicates them.

## Not claimed
This is a readout measurement, not a causal test. A word being readable does not mean the model uses it later; E16 and later patching tests address use.
