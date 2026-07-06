# ClawGym Local Rollout

This workspace has a local OpenClaw + `localclawbench` setup:

- Python env: `.venvs/clawgym311`
- OpenClaw npm package: `openclaw-runtime/node_modules/.bin/openclaw`
- Isolated OpenClaw state: `.openclaw-home`
- Output runs: `clawgym_runs/`

## Smoke Rollout

Terminal 1:

```bash
.venvs/clawgym311/bin/python clawgym_local/mock_openai_server.py --port 18080
```

Terminal 2:

```bash
./clawgym_local/run_smoke_rollout.sh
```

The smoke model only replies once and does not edit files, so reward is expected
to be `0.0`. It verifies that the OpenClaw agent loop, workspace staging,
trajectory copy, and reward execution all work.

## Real Rollout

Configure an OpenClaw model provider, then run:

```bash
MODEL="your-provider/your-model" \
INDICES="1" \
ROLLOUTS=1 \
./clawgym_local/run_rollout.sh
```

For an OpenAI-compatible local server, copy `openclaw.local-model.json5`, change
the provider id, `baseUrl`, `apiKey`, and model id, then apply it with:

```bash
OPENCLAW_HOME="$PWD/.openclaw-home" \
openclaw-runtime/node_modules/.bin/openclaw config patch --file your-model.json5
```
