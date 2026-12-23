# Model card

All models here do one job: read one message of a passenger and say what it changes. They do not search flights, compute
prices, decide what may be booked or write replies. That is fixed code, the same for every model.

## Input and output

A model sees the message, up to six earlier messages, the agent's last question, the booked places and party size, the
active offer and its own earlier state. It gives probabilities for:

| Head | Choices |
| --- | --- |
| Intent | request, revise, correct, confirm, reject, question, withdraw, handoff, ambiguous, other |
| Decision about the active offer | none, approve, reject, conditional, ambiguous |
| One per constraint (8) | set, keep, clear, ambiguous |
| Role of each value found in the text | deadline, earliest departure, budget, origin, destination, party size, most stops, option, none |
| Kind of limit | inclusive or exclusive, per person or in total, required or preferred |

Fixed code finds times, amounts, places, counts and option letters in the text first. A model can only choose among them. A
shared decoder turns the probabilities into one typed change set. The same code scores every model, before any guard.

## The models

| | Rules | Linear | Neural | Pretrained |
| --- | --- | --- | --- | --- |
| Method | ordered patterns, negation, context | word and letter TF-IDF, one logistic classifier per head | word embedding, letter convolution, bidirectional GRU, attention, seven heads | all-MiniLM-L6-v2, same heads |
| Trained here | no | from nothing | from nothing | last two of six encoder layers and the heads |
| Parameters | 0 | 3,933,460 | 1,091,237 | 22,784,626, of which 3,620,338 trained |
| Training data | none | 8,000 dialogues, 26,235 messages | same | same |
| Seeds | none | 17 | 17, 29, 43 | 17 |

The neural network reads 256 tokens: earlier messages first, then question, offer and state, then the message. When
that is too long the oldest messages are dropped, which happened in 7,642 of the 26,235 training messages. Marks in the
token stream show where each found value starts and ends. A value is represented by its first and last token, its mean,
the words around it and the whole dialogue. Vocabulary (4,838 entries) and letters come from the training split only.

Training: AdamW, learning rate 0.002 with warm-up and linear decay, batch 64, gradient clipping, at most 14 epochs, stop
after 4 without progress, 10 % of the words hidden at random. The checkpoint with the most exactly right change sets on
validation is kept. As a test of the code, not of quality, the network learned 33 varied messages by heart
(`artifacts/evidence/overfit.json`).

The pretrained encoder is `sentence-transformers/all-MiniLM-L6-v2`, revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, licence Apache-2.0, loaded from safetensors without remote code. The heads are
trained first with the encoder frozen, then the last two layers with a learning rate of 0.00003.

## Results

From the run `full-locked-b630fc79`, which opened the held-out data once. Valid bookings count whole conversations; exact
readings count single messages. The network's columns are the seeds 17, 29 and 43.

| | Rules | Linear | Neural | Pretrained |
| --- | ---: | ---: | ---: | ---: |
| Validation, exact readings | 92.5 % | 94.8 % | 94.7 / 95.3 / 95.4 % | 80.2 % |
| Familiar wording, valid bookings | 96.5 % | 97.1 % | 98.0 / 98.3 / 97.7 % | 82.6 % |
| Unseen wording, valid bookings | 88.8 % | 76.4 % | 79.8 / 74.2 / 77.9 % | 69.8 % |
| Unseen wording, exact readings | 70.7 % | 71.3 % | 71.8 / 71.8 / 73.9 % | 65.7 % |
| Unseen wording, state right after the message | 79.3 % | 75.4 % | 74.7 / 74.6 / 76.5 % | 70.0 % |
| Unseen, booked without approval, of 1,000 | 27 | 15 | 12 / 13 / 14 | 32 |
| Calibration error, familiar and unseen | no confidence | 1.7 and 8.5 % | 1.7 / 1.4 / 1.7 and 15.8 / 16.4 / 14.4 % | 2.8 and 3.9 % |
| Training time | none | 354 s | 1,037 / 1,300 / 1,604 s | 6,437 s |
| Peak GPU memory | none | none | 0.33 GB | 0.54 GB |
| Predictor p50 and p95, one CPU thread | 1 and 5 ms | 9 and 15 ms | 25 to 30 and 40 to 49 ms | 39 and 92 ms |

**Promoted:** `neural-full-main-s29`, chosen on validation data by the rule in the evaluation plan. On unseen wording it was
the weakest of the three seeds, and it does not complete the public demonstration: it asks about the party size twice and
hands over. All other models complete it. The [engineering report](../reports/engineering-report.md) explains why.

## Confidence

A small logistic model turns eight facts about a prediction (lowest and highest head probability, their product, number
of changes and candidates, unresolved parts) into the chance that the whole change set is right. It is fitted on 400
dialogues used for nothing else. The rules have no graded confidence. The value is about reading the message, not about
the booking.

## Intended use and limits

- For this simulator, in English. Not for real bookings, real passengers or decisions about people.
- All text comes from a generator or a coding agent. No person outside the project wrote test cases, so the scores say
  nothing about real passengers.
- Do not trust the confidence on new wording. The promoted network took "it is hard to tell right now" for an approval
  with 97 %.
- Weak points: values that the finder does not recognise, sentences that state the booked party and a limit together,
  half sentences, and wording unlike the nine training styles.
- The three challenge styles were kept away from training and tuning, but they come from the same kind of generator.
- Bundles hold weights as safetensors (networks) or joblib (linear). Load joblib files only when you made them yourself:
  the format can run code. The service loads bundles from the local model folder only, never from a request.

## Files of a bundle

`artifacts/models/<id>/` has the weights, `manifest.json` (architecture, SHA-256 of every file, data and split
fingerprints, code version, environment, time, memory), `curves.json`, the vocabulary or encoder files, and
`calibration.json`. Loading refuses a file whose checksum differs. Two training runs on the same GPU can differ slightly,
because some GPU operations are not deterministic; inference from one bundle gives the same change sets on repeated runs.
