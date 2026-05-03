# Annotation Guidelines — EN→HI MT Evaluation

## What you will see

For each of 50 items you receive:

* **Source** (English sentence)
* **Reference** (Hindi gold translation, professionally produced)
* **Translation A** and **Translation B** (two candidate Hindi translations)

You will not be told which system produced A vs B; the labels are
shuffled per item so order is not informative.

## What to record (six fields)

For each item, fill the row in `human_annotations_template.csv`:

| Field | Range | Meaning |
|---|---|---|
| `score_A` | 1–5 | Quality of Translation A on its own (see scale below) |
| `score_B` | 1–5 | Quality of Translation B on its own |
| `preference` | A / B / tie | Which translation is better overall (forced choice; "tie" only if truly indistinguishable) |
| `confidence` | 1–3 | How confident you are in the preference |
| `notes` | free text | Optional — what tipped your decision; common failure modes you noticed |

## The 1–5 scale

Score each translation **independently**, comparing it to the source
(and consulting the reference when useful, but your judgement, not the
reference, is final).

| Score | Label | Description |
|---|---|---|
| 5 | **Excellent** | Faithful and natural. Could be published. No errors. |
| 4 | **Good** | Faithful; minor stylistic infelicity (one awkward word, slightly off register). Meaning fully preserved. |
| 3 | **Acceptable** | Meaning largely preserved but with a clear flaw: a missing nuance, an awkward construction, a minor mistranslation that doesn't change the gist. |
| 2 | **Poor** | Meaning partially preserved; at least one significant error (wrong sense, dropped clause, fluency-breaking ungrammaticality). |
| 1 | **Very poor** | Meaning broken, incomprehensible, or hallucinated content. |

## Preference vs scores

The pairwise `preference` is *not* automatic from `score_A`/`score_B`.
If you give A=4 and B=4 but feel A is slightly better, mark
`preference=A`. Only mark `tie` if you genuinely cannot pick.

## What to focus on, in order

1. **Adequacy** (does it preserve the source meaning?). This is the
   most important axis. A fluent mistranslation is worse than an
   awkward correct translation.
2. **Fluency** (is the Hindi grammatical and natural?).
3. **Terminology / named entities / numbers** (are these correct and
   appropriately rendered?).
4. **Register / style** (does it match the source register?). This is
   the lowest-priority axis.

## Edge cases

* **Both translations are wrong but in different ways.** Score each on
  the 1–5 scale; pick the one closer to source meaning for `preference`.
* **One is more literal, one is freer but accurate.** If both preserve
  meaning, prefer the one that reads more naturally in Hindi. Penalise
  hyper-literal calques.
* **One uses Sanskritized vocabulary, one uses common Hindi.** Default
  to common Hindi unless the source register clearly demands Sanskritized.
* **Code-mix / Hinglish.** Treat as a fluency penalty; don't reject
  outright unless the source itself is informal.

## What to avoid

* Don't peek at the other annotators' files.
* Don't change earlier rows after seeing later items.
* If you're unsure, mark `confidence=1` — that information is useful
  for the analysis.

## Time budget

About 90 seconds per item, 75 minutes total per annotator. Take a
break halfway through.

## Worked examples

These three examples illustrate the scale calibration. Source is in
English; candidates are in Hindi (Devanagari).

### Example 1 — calibrating "5 / Excellent" vs "4 / Good"

> **Source:** *The library opens at nine in the morning.*
> **Reference:** पुस्तकालय सुबह नौ बजे खुलता है।
> **Candidate A:** पुस्तकालय सुबह नौ बजे खुलता है।
> **Candidate B:** पुस्तकालय प्रातः नौ बजे खुलता है।

A is identical to the reference: clear 5. B is correct and natural,
but `प्रातः` is a slightly more formal/Sanskritized choice for
"morning" than the conversational `सुबह` — score 4.
**Preference:** A (mild). **Confidence:** 1–2.

### Example 2 — fluent but factually wrong (the trap)

> **Source:** *The meeting starts at 3 PM on Tuesday.*
> **Candidate A:** मीटिंग मंगलवार को दोपहर 3 बजे शुरू होती है।
> **Candidate B:** मीटिंग बुधवार को दोपहर 3 बजे शुरू होती है।

A is correct, fluent, faithful — score 5. B reads just as fluently in
Hindi, but it has changed Tuesday (मंगलवार) to Wednesday (बुधवार) —
a meaning-changing factual error. Adequacy fails: score 2 at most.
**Preference:** A. **Confidence:** 3. *Do not let B's fluency rescue
the score; adequacy is the top priority.*

### Example 3 — correct but awkwardly written

> **Source:** *Please close the door behind you.*
> **Candidate A:** कृपया अपने पीछे का दरवाज़ा बंद करें।
> **Candidate B:** कृपया स्वकीय पश्चात् द्वार को संवृत करने की कृपा करें।

A is fluent, idiomatic Hindi — score 5. B is technically meaning-
preserving (a Sanskrit-register paraphrase) but jarring as everyday
Hindi: register mismatch and stilted vocabulary. Score B as 2 or 3
on overall quality even though adequacy is fine — the style penalty
applies.
**Preference:** A. **Confidence:** 3.
