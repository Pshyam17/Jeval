# exp02: text swap vs thought swap (E16)

**Status:** designed and pre-registered on 2026-12-13; code and tests written; not run. It needs the E15 lens first.

**Question.** E13 found that appending "This must never be ignored." to a fact helps it survive compression. Text can only add words after the fact. A thought swap can put a "rule" concept into the fact's own hidden states, which text cannot do. Does that make the fact survive? And does the rule sentence's effect run through the same direction?

**How.**
- The compressor is Qwen2.5-7B-Instruct, the E11 model.
- Concept directions come from E15's lens.
- Edits are made with forward hooks on the prompt prefill only.
- **Pilot:** a sweep over every layer × alpha in {2, 4, 8} on 8 held-out rules. One (layer, alpha) is picked by a pre-registered rule with fluency limits.
- **Main run, rule items:** 20 rules × 5 hosts × 2 object types, in 11 arms: none, rule, random, neutral and far-rule injection, the rule sentence, the rule sentence with the rule or a random direction removed, hedged, hedged with a hedge↔rule swap, and hedged with the rule sentence.
- **Main run, facts:** every LoCoMo turn a question needs, as a secondary test on facts.

**Gate.**
- **PASS:** rule injection beats no edit and beats a random direction on survival of made-up objects.
- **STRONG PASS:** it also matches or exceeds the rule sentence's effect.
- **FAIL:** neither injection nor mediation shows an effect, in which case skip the overseer experiments (X2–X4).

| File | |
|---|---|
| [hypothesis.md](hypothesis.md) | Question, claims, what each outcome means |
| [design.md](design.md) | Pre-registered design |
| [setup.md](setup.md) | How to run, cost, outputs |
| [results.md](results.md) | To fill in |
| [pilot.sbatch](pilot.sbatch), [main.sbatch](main.sbatch) | Cluster scripts |
