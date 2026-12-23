# Troubleshooting

Start with `uv run rebooklab doctor`. It names what is missing and what is only optional.

| What you see | Why | What to do |
| --- | --- | --- |
| `run this from the RebookLab folder` | Commands read `configs/` and `fixtures/` relative to the current folder | `cd` to the folder with `AGENTS.md` |
| `no data; run: rebooklab data build ...` | Training needs the dataset first | Run the command that the message shows |
| `was made from other inputs; kept as ...` | Settings, data or training code changed since that bundle was trained | Nothing. The old bundle is in `artifacts/models-archive`, a new one is trained |
| `the test data was already opened by ...` | The held-out splits open once per dataset | Read the stored run. Use `--reopen "reason"` only for a defect; the new run is marked |
| `was trained again after this run` during `replay` | The run used another bundle than the one in `artifacts/models` | Move the bundle back from `artifacts/models-archive` |
| `pretrained ... Blocked` in a report | The public encoder is not in `.cache/encoders` | See "The pretrained encoder" below. All other models still run |
| CUDA out of memory | Another program uses the GPU | Close it or add `--device cpu`. Training continues from the last epoch |
| Training was interrupted | | Repeat the same command. Finished models are reused and the open one resumes |
| `no service at http://127.0.0.1:8200` | The containers are not running | `docker compose up -d --wait`, or add `--local` to `demo` |
| `docker compose up` waits and fails at `migrate` | An old volume has another password | `docker compose logs migrate`. `docker compose down --volumes` deletes the sandboxes and starts clean |
| A port is in use | Another program has 3200, 8200 or 5644 | Set `REBOOKLAB_WEB_PORT`, `REBOOKLAB_API_PORT` or `REBOOKLAB_DB_PORT` in `.env` |
| The dashboard says that the service does not answer | The API is stopped or still loading a model | `docker compose ps`, then "Try again" |
| "Results" is empty | No run is stored | `uv run rebooklab evaluate --profile smoke --split validation` |
| The dashboard still uses the old model after a promotion | A loaded model stays in memory | `docker compose restart api` |
| PowerShell shows `Â£` | Old console code page | `chcp 65001`, or use Windows Terminal |

## The pretrained encoder

The comparison model needs one download of about 90 MB, once: `sentence-transformers/all-MiniLM-L6-v2`, revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, licence Apache-2.0. Put these files into
`.cache/encoders/all-MiniLM-L6-v2/`: `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`,
`special_tokens_map.json` and `vocab.txt`.

```powershell
$revision = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
$target = '.cache/encoders/all-MiniLM-L6-v2'
New-Item -ItemType Directory -Force $target | Out-Null
foreach ($name in 'config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt') {
  Invoke-WebRequest "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/$revision/$name" -OutFile "$target/$name"
}
```

The loader compares the SHA-256 of the weights with the pinned value, never runs remote code and never
goes online.

## Start from nothing

```powershell
docker compose down --volumes      # deletes the sandboxes of this project only
Remove-Item -Recurse artifacts     # deletes data, models and stored runs
```

Both can be made again with the commands in the README. A full experiment takes several hours.
