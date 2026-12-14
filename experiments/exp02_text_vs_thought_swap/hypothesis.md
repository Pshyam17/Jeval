# E16 hypothesis: text swap vs thought swap

## Background
In E13, appending a content-free rule sentence ("This must never be ignored.") to a fact raised the fact's survival under compression by about 9–12 points and raised correct follow-ups. Hedging the fact flipped a classifier's label but not survival.

Text can only add words. Attention looks backwards, so an appended sentence cannot change the hidden states of the fact's own tokens; it can only change the sentence's own states and everything after it, including where the summary is written. A thought swap can do what text cannot: put a "rule" concept into the fact's own hidden states.

## Questions
1. **Injection.** If the compressor (Qwen2.5-7B-Instruct) has a "rule" direction added at a fact's own tokens, does the fact survive compression more often, compared with no edit and with a random direction of the same size?
2. **Mediation.** Does the rule sentence's effect go through that direction? If the direction is removed at the rule sentence's tokens, does the text effect shrink?
3. **Facts.** Does the same injection make real LoCoMo turns that a later question needs survive more, and answer that question better?

## Claims under test
- **H1 (injection):** on made-up-object rule items, `kept(declarative + rule injection) − kept(declarative) > 0`, and it exceeds the effect of a matched random direction.
- **H2 (mediation):** removing the rule direction at the rule sentence's tokens removes a positive share of the rule sentence's effect on `kept`, while removing a random direction does not.
- **H3 (facts, secondary):** rule injection at a needed LoCoMo turn raises that turn's kept share and the F1 of the questions it is evidence for, against a random direction.

## What each outcome means (the gate from the plan)
- **Injection raises survival as much as the rule sentence, or more.** Thought swaps work, and they reach a place text cannot. The overseer line (X2–X4) is worth building.
- **Neither injection nor mediation moves survival.** The E13 effect does not run through this workspace direction. Skip X2–X4. Word swaps stay the practical lever.
- **Injection works but mediation does not, or the reverse.** The two are different mechanisms. Report it and decide on X2 with that split in mind.

## Not claimed
- The "rule direction" is the J-lens readout direction for a small set of rule words (from E15's lens). It is one operationalisation of "rule concept", not the model's own variable.
- A null for this direction does not rule out other directions.
