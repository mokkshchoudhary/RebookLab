# Session API

Base address `http://127.0.0.1:8200`, or `/api` through the dashboard. Interactive reference: `http://127.0.0.1:8200/docs`.
Times are minutes after midnight UTC, money is pence. Every error has the form
`{"code": "...", "message": "...", "retryable": false}`.

| Route | Purpose |
| --- | --- |
| `GET /v1/scenarios`, `GET /v1/models`, `GET /v1/models/{id}` | what can be started, and the card of a model |
| `POST /v1/sessions` | a new sandbox with its own world |
| `GET /v1/sessions/{id}` | the whole state, for reload and polling |
| `POST /v1/sessions/{id}/turns` | one message of the passenger |
| `POST /v1/sessions/{id}/confirm` | the confirm button for one quote |
| `POST /v1/sessions/{id}/shocks` | schedule a fault in this sandbox |
| `POST /v1/sessions/{id}/reset` | start this sandbox again |
| `GET /v1/sessions/{id}/events?cursor=` | ordered events without message text; server-sent events with `Accept: text/event-stream` |
| `GET /v1/runs`, `GET /v1/runs/{id}` | stored runs, their settings and metrics |
| `GET /v1/runs/{id}/cases` | cases, filtered by `model`, `policy`, `split`, `tag`, `stage`, `success` and `transcript` (only cases with a stored conversation) |
| `GET /v1/runs/{id}/cases/{case}?model=&policy=` | a finished replay with labels and the checker's verdict |
| `GET /v1/runs/{id}/report` | the HTML report |
| `GET /v1/datasets` | size, fingerprint and overlap checks of the generated datasets |
| `GET /health/live`, `GET /health/ready` | the process answers; models, simulator, database and migrations work |

## Who owns a sandbox

The first `POST /v1/sessions` sets a random cookie. A client without cookies sends its own random value in
`X-RebookLab-Client`. A sandbox of somebody else answers 404. A sandbox and its text are deleted one hour after the last
message, or when the same visitor opens a thirteenth one.

## A booking in three requests

```powershell
$api = 'http://127.0.0.1:8200'
$me = @{ 'X-RebookLab-Client' = [guid]::NewGuid().ToString() }
function Send($path, $body) {
  Invoke-RestMethod "$api$path" -Method Post -Headers $me -ContentType 'application/json; charset=utf-8' `
    -Body ([Text.Encoding]::UTF8.GetBytes(($body | ConvertTo-Json)))
}

$session = Send '/v1/sessions' @{ scenario = 'last-two-seats'; model = 'rules' }
$turn = Send "/v1/sessions/$($session.session_id)/turns" @{
  request_id = 'message-0001'
  utterance  = "We're two people going to Bracken by 6 pm, 60 pounds extra in total, direct if possible."
}
$turn.reply
Send "/v1/sessions/$($session.session_id)/confirm" @{
  quote_id = $turn.quote.id; session_revision = $turn.state.revision; idempotency_key = 'confirm-0001'
}
```

The second answer, shortened:

```json
{
  "action": "propose",
  "quote_label": "B",
  "quote": {
    "id": "Q-0001", "leg_ids": ["RL201", "RL202"], "party_size": 2, "total_extra_minor": 4000,
    "constraint_revision": 1, "issued_at": 480, "expires_at": 490, "status": "active"
  },
  "reply": "Option B: RL201 13:20 to 14:55 then RL202 16:10 to 17:40. Change at Carrick for 75 minutes. Total for the party: £40. No seats have been booked. ..."
}
```

It also carries the raw `prediction` with evidence offsets and confidence, `interventions`, the `diff` of every
constraint, all `options` with reasons, and the `tool_events`.

## Repeating and conflicting requests

- The same `request_id` or `idempotency_key` with the same content returns the stored answer. With other content: 409
  `idempotency_conflict`.
- A confirmation for another quote or an older revision: 409 `confirmation_mismatch`. Read the session again.
- Two messages at once in one sandbox: 409 `session_busy`, retryable.

## Limits

500 characters per message, 16 KiB per request, 120 requests per minute and visitor (counted by the running API process), 4 predictions at a time, 12
sandboxes per visitor. The `REBOOKLAB_*` variables in `src/rebooklab/serving/settings.py` change them. No route takes a
file path, a web address or code.
