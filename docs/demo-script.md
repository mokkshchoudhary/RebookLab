# Five-minute tour

Start the application (`docker compose up -d --wait`), open <http://127.0.0.1:3200> and choose **rules** as the model.
Everything below runs on real predictions of the model named at the top of the page. The networks with seed 17 and 43 give
the same offers. The promoted network, seed 29, does not: that is the subject at 3:30. From there on the tour describes
the full experiment. After the smoke profile alone the pages work the same way with other models and numbers.

## 0:00 The situation

The live desk shows booking BK-1042: two travellers, Alder to Bracken, flight cancelled. It is 08:00 in the simulation.

Send:

> My flight was cancelled. We're two people going from Alder to Bracken. We have to arrive by 6 pm and stay together. I can spend £60 extra for both of us. I'd prefer a direct flight.

Point at the marked words in the message, the limits on the right, and the reason next to each option that is out. **B** is
offered. It has a stop, although a direct flight is preferred, because A has one seat, C is late, and D costs too much.
Nothing is booked.

## 1:00 The passenger changes their mind

> Actually we need to be there by 5:30 pm. I can stretch to £80 total. Everything else stays the same.

Two limits change and the rest stays. B is withdrawn. **D** and E both fit; D is offered because it is direct.

## 1:45 The last seat goes

> Yes, book that one.

Just before the booking another customer takes a seat on D. The booking fails as a whole, no seat is taken from any flight,
and **E** is offered for £75. Show that nothing is booked.

> Yes, D please.

This approves an offer that no longer exists, so it books nothing.

> Yes, book E for both of us for £75.

Now one booking exists: both travellers on both flights, arrival 17:20, ten minutes to spare, £5 of the budget unused. The
failed attempt on D is listed separately.

## 3:00 One word

Under the first message choose "Edit and compare", change "6 pm" to "7 pm" and run it. C now fits: it is direct and free.

## 3:30 Two models, same words

Replay lab, "Start", "Play all". On the left the rules, on the right the promoted network. The first message is already
marked as different. The network noticed that a party size was given, did not mark the word "two", asks about it twice and
hands over. It had the best validation score of all candidates.

## 4:00 Does it work in general?

Results, "Challenge test": three styles of writing that nobody trained or tuned on. The rules win by 11.5 points. Then
"Familiar test": there the network is slightly ahead. That difference is the finding.

## 4:30 Where it breaks

Failures. Open a case, for example `test_challenge-00257-p`: "it is hard to tell right now" is read as a yes. "Read" against "meant" shows the first wrong message, and the table under it what it did to the
booking. Open it on the live desk and change a word.

## The same without a browser

```powershell
uv run rebooklab demo --scenario last-two-seats          # through the running service
uv run rebooklab demo --scenario last-two-seats --local  # in this process, with the independent checker
uv run rebooklab demo --scenario last-two-seats --oracle # diagnostic: the meaning is given, no model is used
```
