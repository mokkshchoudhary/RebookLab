# Engineering report

**Question.** Does a small network, trained here on changes of state, resolve more unseen requests than a strong rules
engine or a linear classifier when passengers revise their instructions?

**Answer: no.** On wording like the training data the network was slightly ahead of the rules, but not clearly. On three
styles of writing that nobody had trained or tuned on, the rules booked correctly in 88.8 % of the cases and the network
in 77.3 %. The hypothesis of the [evaluation plan](../evaluation-plan.md) is not supported.

All numbers come from the run `full-locked-b630fc79`, which opened the held-out data once. The conversations are
generated, so they say nothing about real passengers.

## Results

Valid booking: the conversation ends with exactly one booking that meets the passenger's final limits, was approved and
took the right seats. An independent checker reads this from the world.

| | Rules | Linear | Network, seeds 17 / 29 / 43 | Fine-tuned encoder | Meaning given |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar wording, valid bookings of 654 | 631 | 635 | 641 / 643 / 639 | 540 | 654 |
| **Unseen wording, valid bookings of 652** | **579** | 498 | 520 / 484 / 508 | 455 | 652 |
| Unseen wording, right not to book, of 296 | 284 | 270 | 279 / 281 / 284 | 260 | 296 |
| Familiar, booked without approval, of 1,000 | 11 | 0 | 0 / 0 / 0 | 18 | 0 |
| Unseen, booked without approval, of 1,000 | 27 | 15 | 12 / 13 / 14 | 32 | 0 |
| Written by a coding agent, exact readings of 124 | 70 | 48 | 46 / 47 / 43 | 42 | |
| Questions per conversation, unseen | 0.65 | 0.90 | 0.83 / 0.91 / 0.88 | 1.20 | 0.34 |
| Predictor p95, one CPU thread | 5 ms | 15 ms | 48 / 40 / 49 ms | 92 ms | |
| Bundle | 0 | 12.8 MB | 4.4 MB | 91.9 MB | |

Paired differences in valid bookings, in points, with 95 % intervals from resampled scenario groups:

| | Familiar | Unseen |
| --- | ---: | ---: |
| **Network − rules (primary)** | +1.5 (−0.1 to 3.2) | **−11.5 (−14.6 to −8.5)** |
| Network − linear | +0.9 (−0.7 to 2.7) | +0.9 (−2.6 to 4.6) |
| Linear − rules | +0.6 (−1.6 to 2.7) | −12.4 (−16.2 to −8.6) |
| Encoder − network | −15.4 (−18.5 to −12.5) | −7.5 (−11.6 to −3.3) |

For conversations with a revision the network was 11.2 points behind (−15.5 to −6.4) on unseen wording and 1.2 ahead
(−1.2 to 3.8) on familiar wording.

With the meaning given, every bookable case was booked. Planner, tools and guards caused none of the failures. All of
them start with a misread message.

## Where each one lost

**The network lost one style.** Of the three unseen styles, the rules lead by 28.4 points on `checklist_engineer`
("final airport value Oakhurst", "field outbound endpoint: Inverlay"), by 4.7 on `dictated_memo` and by 0.2 on
`wry_night_owl`. The rules look for cue words near a value, and those carry over to new phrases better than what the network
learned.

**The rules book too eagerly.** They made 27 unapproved bookings on unseen wording, about twice as many as the network,
and 11 against none on familiar wording. On unseen wording they also took "I'd prefer direct" for "direct only", or the
reverse, in a quarter of the messages about it.

**They fail on different cases.** In 48 unseen conversations the rules succeeded and all three networks failed. In 38 it
was the other way round. Only 3 of 1,000 defeated every model.

**Seeds matter.** The three seeds were within 0.6 points on validation and 5.5 points apart on unseen wording. The rule
in the plan chose seed 29, which turned out to be the weakest of the three there.

## The largest failure: asking does not help if the answer is misread too

The three networks failed 132, 168 and 144 of the 652 cases. In 114, 145 and 123 of them the first message was already
misread, and 106, 131 and 109 ended with the agent handing over, nearly always after repeating a question. Case `test_challenge-00117-a`:

> **Passenger:** … final airport value Oakhurst … field outbound endpoint: Inverlay …
> **Agent:** Which airport should the replacement leave from?
> **Passenger:** Second pass values: outbound endpoint: Inverlay
> *read as the destination*
> **Agent:** Which airport should the replacement arrive at?
> **Passenger:** Change request: routing sink: Oakhurst
> *read as the origin*

After four messages the agent hands over. The question already says what the answer is about, but the network does not use
that. Three quarters of its questions on unseen wording were about something the passenger had already said.

A second cause sits in the shared decoder. The network has one output for "this limit was set" and another for "this
number is that limit". When they disagree, the decoder drops the value and the agent asks. The selected network fails the
public demonstration for this reason: it knows that a party size was given in "We're two people", does not mark "two", and
asks twice. The other two seeds, the linear classifier, the encoder and the rules all complete it.

## The most instructive failure: sure and wrong

Case `test_challenge-00257-p`. Asked for approval, the passenger says "it is hard to tell right now". The selected network
reads this as a yes, with a calibrated confidence of 97 %, and books. The guards check that an approval belongs to the
current offer and price. They cannot know that it was never given.

Confidence was honest only at home. The calibration error of the selected network is 1.4 % on familiar and 16.4 % on
unseen wording. Asking when confidence is low therefore changed almost nothing: one booking more in 652.

## What helped

- **More different situations, not more pairs.** Counterfactual pairs, where one phrase changes the right decision, were
  meant to teach precision. Leaving out one half of every pair made no clear difference on unseen wording (−1.8 points,
  −5.0 to 1.5). Leaving out as many unpaired conversations instead was 5.5 points worse than that (2.4 to 8.9).
- **Leaving out the history.** Without earlier messages the network books as well (+0.8, −2.6 to 4.4), abstains better on
  unseen wording (+3.4, 1.1 to 5.8) and needed less than half the time for the evaluation. The question, the offer and the state already carry what it needs.
- **Fine-tuning a public encoder did not help.** It had 8 passes, two of its six layers trainable, and was still
  improving when it stopped (80.2 % on validation, against 95 %). This is a result about this budget, not about encoders.

## The next experiment

After the held-out data had been opened, two small repairs of the decoder were tried on the stored models. This is
exploration on data already seen, not a test, and nothing of it is in the application.

1. When the network says that a limit was set but marks no value, take the most likely unused value that fits.
2. The same, and when the agent has just asked about one limit, the only fitting value in the answer fills it.

| Valid bookings | As measured | Repair 1 | Repairs 1 and 2 |
| --- | ---: | ---: | ---: |
| Unseen, of 652: network 17 / 29 / 43 | 520 / 484 / 508 | 526 / 493 / 509 | 536 / 507 / 533 |
| Unseen: linear | 498 | 505 | 568 |
| Unseen: rules | 579 | 579 | 579 |
| Validation, of 666: network 17 / 29 / 43 | 649 / 653 / 650 | 653 / 654 / 653 | 655 / 654 / 653 |

With repair 1 the promoted network completes the demonstration. The networks gain 3 points on unseen wording and stay
behind the rules. The linear classifier gains 11 and comes close to them. Unapproved bookings do not get fewer.

So the experiment worth doing is: make the asked question part of the decision, add training styles instead of training
examples, and test on new unseen styles. A combination is worth a test too, because the rules and the network fail on
different cases. An approval should need agreement between the two.

## What I would use

The plan selects a model from validation data only, and that is the promoted one, seed 29. Knowing the held-out result, I
would put the rules in front of passengers whose wording is not known in advance. That is a new decision made after seeing
the test. It needs fresh test data before anybody claims a number for it.

## Limits

- Conversations come from a generator with twelve styles, all written by coding agents, or from a pack of 74 cases
  written by a coding agent. No person wrote or judged any of them.
- Three unseen styles are a small sample of styles. One of them decides most of the result.
- The rules were written by the same project as the generator. They had not seen the unseen styles, but both follow one
  idea of what passengers say.
- Comparisons other than the first are exploratory and not corrected for multiple testing.
- Even with perfect understanding, 9 of the 652 bookings were not the best route, because the passenger never said a
  preference.
- Latency was measured on one laptop.

## Where the numbers come from

[Evidence index](evidence.md). The case numbers above open in the dashboard under Failures, and
`uv run rebooklab replay --run full-locked-b630fc79 --case test_challenge-00117-a` plays one again.
