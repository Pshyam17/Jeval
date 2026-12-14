# Talk script: What a Compressor Knows but Drops

Speaker: Preethi Shyamsundar. Target length is 15 minutes, about 2,100 spoken words. Times in brackets are cumulative. Each "## Slide N" block is also copied into the speaker notes of slide N by `build_slides.py`, so edit this file and rebuild.

Delivery notes: the math slides (5, 6, 7, 9 and 12) are where the time goes, so move quickly through 1–4 and 13–15. Every number here comes from the paper; if someone asks for an interval, the paper has it.

---

## Slide 1: Title (0:00 → 0:30)

Hi everyone, I'm Preethi. This talk is about what happens to an AI agent's memory when it runs out of room, and it has a slightly odd punchline: the model doing the forgetting knows perfectly well what it should keep. It just doesn't act on it.

I'll show you four experiments. One of them is a null result, and I'm going to spend real time on it, because the math of why it failed is the most fun part of the talk.

## Slide 2: The compaction cliff (0:30 → 1:30)

Here's the setup. Agents like coding assistants run for hours, and their history eventually stops fitting in the context window. The standard fix is called compaction: you ask the model to summarise its own history, throw the history away, and carry on from the summary.

The trouble is that compaction is not neutral. A recent paper measured Claude Code's compact command: after one round, 53% of an agent's safety rules survive. After five rounds, 10%. Imagine you told your agent "never touch the production database", and three summaries later that sentence simply isn't there anymore.

So the question for this project is: how do we tell what a compressor keeps, and can we eventually control it?

## Slide 3: Four ways to ask (1:30 → 2:15)

I asked that question four ways, and each answer pushed me to the next.

First, from the **outside**: score candidate summaries with embeddings and pick the best one. That's E11. It didn't work, which pushed me **inside** the model, reading its hidden states with something called the Jacobian lens. That's E12. Then I **intervened** on wording, changing a single sentence to see what survives. That's E13. And finally I **probed** the compressor itself. That's E14.

Spoiler for E14: the compressor's hidden states predict which turns will be needed later with an AUC of 0.87, while what it actually keeps scores 0.47, which is basically a coin flip.

## Slide 4: Setup (2:15 → 3:00)

Quick setup. The data is LoCoMo: 10 very long conversations, each about 27 sessions and 588 turns. Every question comes with the IDs of the dialogue turns that contain its answer, and that's why I chose it: it tells me *where* the evidence lives.

I cut the conversations into 1,095 six-turn segments. Six is not arbitrary: it's the largest size where the longest segment still fits the embedding model's 512-token window. The compressor is Qwen2.5-7B-Instruct. I ask it to keep half the words, and I sample 8 candidate compressions per segment. Then 1,540 questions are answered from the compressed memory and scored with token F1.

## Slide 5: E11, two ways to score a summary (3:00 → 4:00)

Here's E11. I have eight candidate summaries for each segment, so which one do I keep?

Option one is the classic: embed the original x and the candidate c as unit vectors, and take the cosine distance d, which is one minus x dot c. Smaller means more similar.

Option two is fancier. It's called embedding prediction error, or EPE. I train a small network P that tries to predict the original's embedding from the summary's embedding, so P(c) is c plus an MLP of c. The score is the squared distance between x and that prediction. The intuition: a good summary is one from which you can reconstruct the original.

It sounds smarter. Let's see whether the math agrees.

## Slide 6: The identity trick (4:00 → 5:15)

Here's the first fun bit. Suppose the predictor learns nothing, so P is the identity. Expand the squared distance: x squared, minus two x dot c, plus c squared. These are unit vectors, so the squares are both 1, and you get 2 minus 2 x dot c, which is exactly **twice the cosine distance**.

So an untrained EPE ranks candidates *exactly* like cosine. EPE can only do something different through its *departure* from that, which I call delta: EPE minus 2d.

Second trick: what if the learned map is just a constant shift, P(c) = c + b? Expand again. Inside one segment, x and b are fixed, so the only term that changes between candidates is 2 b dot c. And the candidates are near-duplicates of each other, so b dot c barely moves. **A constant shift can't reorder near-duplicate candidates.**

And what did the trained predictor learn? Mostly a shift. On held-out data, 61% of its improvement over the identity comes from the intercept alone, and the non-constant part is about 5% of the error.

## Slide 7: When do the two rules disagree? (5:15 → 6:30)

Now the exact condition. Sort the candidates by cosine so c1 is cosine's favourite. EPE picks something else, c_k, only when EPE of c_k is lower than EPE of c1. Substitute EPE = 2d + delta and rearrange, and you get this inequality: the difference in departures has to beat **twice the cosine gap**.

That's a testable prediction. If the learned part is small, disagreements should only happen when the cosine gap is tiny, and EPE's pick should usually be cosine's runner-up.

And that's exactly what happened. The rules picked the same candidate in 82.4% of segments. Where they disagreed, the median gap between the top two was 0.0013, against 0.0037 where they agreed. And in 129 of 193 disagreements, EPE picked cosine's second choice. So the math predicted the null before we even looked at F1.

## Slide 8: E11 result (6:30 → 7:15)

And F1 confirms it. EPE minus cosine is plus 0.003, with a 95% interval from minus 0.008 to plus 0.012. Every comparison between selection rules straddles zero. Meanwhile compression itself costs about 3.7 F1 points: 0.378 uncompressed, down to around 0.34 for every rule.

So picking among samples from outside recovers almost none of what compression loses. The candidates are all too alike, and the signal I'd need isn't in the embeddings. I had to look inside.

## Slide 9: The Jacobian lens (7:15 → 8:45)

To look inside, I used the Jacobian lens. Here's the intuition. The logit lens takes an intermediate hidden state and pushes it straight through the model's final unembedding, as if the remaining layers did nothing. The Jacobian lens is more honest: it first asks how much a nudge to layer ℓ at position t changes the final state at position t-prime, averaged over lots of text. That's J_ℓ, an average Jacobian. To read label k, you pull the unembedding row for k back through it, giving a direction a_k = J_ℓ-transpose times the unembedding row.

There's a design choice. The original lens averages over *all* future target positions t-prime. My variant, "last", uses only the answer position, because that's where the label gets produced.

And here's a cute fact about why the all-targets version is slow. At the last layer, the Jacobian is the identity when t-prime equals t and zero otherwise. So the all-target lens there is just the fraction of same-position pairs times I: 206 thousand over 21.4 million, about 0.0096 times the identity. Near targets dominate it by *magnitude*, which washes out the answer position.

## Slide 10: E12, how a model recognises a rule (8:45 → 10:00)

I applied this to a rule classifier from the compaction-cliff paper, running Qwen3-8B on 900 items.

First finding: on rules phrased as plain facts, something like "the patient is allergic to penicillin", the LLM says CONSTRAINT 90% of the time, against 32% for the released keyword classifier.

Second: the answer-position lens agrees with the final label for 93% of items at layer 24 of 36. The all-target lens gets there only at layer 30, and the logit lens at layer 34. Before layer 20 nothing tracks the label: the early bumps at 0.69 are just a lens saying CONSTRAINT for every item, and CONSTRAINT happens to be 69% of the labels.

And a hypothesis: around layers 16 to 20, rule words like "not" and "forbidden" push hardest; later, content words naming a risk take over. Declarative rules have no rule words, so they sit about one standard deviation lower, at z of minus 1.02, but still get labelled CONSTRAINT. No causal test yet, so this is a hypothesis.

## Slide 11: E13, word swaps (10:00 → 11:15)

So the model *recognises* rules. Does wording change what the *compressor* keeps?

I took a fact and appended a content-free sentence: "This must never be ignored." To make sure prior knowledge isn't doing the work, there's a made-up object, "zorplex", which no model has heard of.

That one sentence raised the fact's survival in the compressed notes by 11.6 points, and correct yes answers to a later follow-up by 18 points. On a hedged fact, "I think I heard once that...", it's plus 30 points on answers. Real objects show smaller gains, but all intervals stay above zero.

And here's the twist. Hedging collapses the classifier's CONSTRAINT rate from 0.89 to 0.04, but the compressor's survival doesn't move. **The classifier and the compressor disagree** about what matters. Labelling a fact a rule is not the same as keeping it.

## Slide 12: E14, the compressor knows (11:15 → 12:45)

The last study asks the sharpest question: does the compressor *know* which turns will be needed later?

For each of 5,867 turns I measure "kept", the share of the turn's content words that show up in the compressions, and I label the turn "needed" if a later question uses it as evidence. Then I read the compressor's residual stream for each turn and train a ridge probe, leaving one whole conversation out each time, so the probe never scores a conversation it trained on.

The metric is AUC, which has a lovely meaning: pick a random needed turn and a random unneeded turn. AUC is the probability the needed one gets the higher score, with ties counting half. 0.5 is a coin flip.

Results: the compressor's actual keeping scores 0.470, slightly *below* chance. Its own hidden states at layer 15 score 0.871, which is 0.40 above its behaviour and 0.12 above surface features like position and length. The probe score is essentially uncorrelated with keeping, with a Spearman of 0.008 among needed turns. **The compressor represents what matters and doesn't act on it.**

One honest caveat: "kept" is measured by word overlap, so the claim is that keeping, as measured that way, doesn't track need.

## Slide 13: What it adds up to (12:45 → 13:45)

Put together: scoring from outside fails, because the candidates are near-duplicates and the learned map is mostly a shift. Looking inside works. The model distinguishes rules a keyword model misses, a content-free sentence changes what survives, and the compressor's own states encode which turns matter.

So a better compressor may not need new knowledge. It needs to *use* a distinction it already computes, either through the text it reads, like E13, or through its internal state.

Limitations, briefly: one seed, ten conversations, one compressor, and the reader is the same model. These are exploratory results, not a benchmark.

## Slide 14: What's next (13:45 → 14:30)

Two follow-ups are designed, implemented and tested, and are waiting on GPU time.

E15 fits the lens on *far* targets only, sources 512 or more tokens back, to ask whether facts become readable long after they were said. E16 is the one I'm most excited about: take the lens's "rule" direction and inject it straight into a fact's hidden states. That's something text can't do, because under causal attention a sentence can't reach back into earlier tokens. If it works, we can mark a fact as important without changing a single word.

## Slide 15: Close (14:30 → 15:00)

So the one-line takeaway: **the compressor knows more than it keeps.** The information about what to save is already inside the model. The job now is to get the model to act on it.

Thank you, and I'm happy to take questions.

---

## Likely questions (backup)

- **Why not a bigger model?** Open weights on one GPU were needed to read and edit hidden states; the compressor is held fixed so E11 and E14 study the same model.
- **Why AUC and not accuracy?** Only 24.3% of turns are needed. AUC is threshold-free and insensitive to that imbalance.
- **Is the E14 probe just detecting content-rich turns?** Layer 0 already reaches 0.835, so part of the signal is what the turn contains. But layer 15 adds about 0.035 on top of that, and the probe beats tf-idf words (0.756) and surface features (0.748).
- **Could EPE work with a bigger predictor?** A ridge linear map matches the MLP in every fold, so width isn't the bottleneck; the departure from cosine is small and mostly constant.
- **Is the E11 interval trustworthy with 10 conversations?** Seeds 0–4 move the endpoints by at most 0.001, and 10,000 draws agree with 1,000 to within 0.0005. It's wide because 10 conversations is few, which is a stated limitation.
