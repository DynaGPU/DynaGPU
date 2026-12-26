# Running the Node Agent

_Written 2026-12-26. Covers the agent as of Stage 4 of [the plan](plan.md): shares only, no Kubernetes. Tested against a fake driver; not yet run on a GPU._

## Summary

`dynagpu-agent` runs once per GPU server. Apps that have the shim loaded connect to it; it works out each app's turn length from its share and has the shims apply it.

For now the shares come from a configuration file. Reading them from Kubernetes claims is Stage 5.

## Quick start on one machine

```bash
make build shim                      # bin/dynagpu-agent and shim/build/libdynagpu.so

sudo mkdir -p /run/dynagpu /etc/dynagpu
sudo cp examples/agent.json /etc/dynagpu/agent.json
sudo bin/dynagpu-agent               # reads /etc/dynagpu/agent.json

# In two other terminals: the same GPU, a 70/30 split
DYNAGPU_CLAIM=chatbot-gpu LD_PRELOAD=$PWD/shim/build/libdynagpu.so ./my-chatbot
DYNAGPU_CLAIM=report-gpu  LD_PRELOAD=$PWD/shim/build/libdynagpu.so ./my-report-job
```

The agent logs each app as it registers and each turn length it sets. Stop the agent and both apps go back to the GPU's normal equal turns within about a second.

## Configuration file

JSON. A key the agent does not know is an error, so a spelling mistake cannot be silently ignored. Check a file without starting anything:

```bash
bin/dynagpu-agent --config agent.json --check
```

| Key | Default | Meaning |
| --- | --- | --- |
| `shares` | required | The share rules, see below |
| `defaultShare` | `0` | Share for GPU apps that no rule selects. `0` leaves them alone |
| `socket` | `/run/dynagpu/agent.sock` | The socket shims connect to. Apps must be able to reach it |
| `lease` | `"1s"` | How long an app keeps its settings without hearing from the agent |
| `cycle` | `"10ms"` | Length of one round of turns, when no turn would be below `minTurn` |
| `minTurn` | `"5ms"` | The shortest turn given |
| `allowUntestedDriver` | `false` | Enforce on NVIDIA driver branches outside 535 to 620 |
| `driverVersionPath` | `/sys/module/nvidia/version` | Where to read the driver version |

### Share rules

```json
"shares": [
  {"claim": "chatbot-gpu", "share": 70},
  {"pod": "1234-abcd", "container": "report", "share": 30}
]
```

- A rule selects an app when **every** selector it sets (`pod`, `container`, `claim`) equals the app's tag.
- Rules are tried in order and **the first match wins**, so put specific rules first.
- `share` is 1 to 100, a percentage of the GPU's time when the GPU is busy.
- The tags are what the app's environment says: `DYNAGPU_POD_UID`, `DYNAGPU_CONTAINER`, `DYNAGPU_CLAIM`. **An app can claim any tag it likes.** That is acceptable on one machine you control; Stage 5 checks them against what the container runtime recorded.

### How shares become turns

`turn = cycle × share ÷ total of the shares on that GPU`, and if that makes the smallest turn shorter than `minTurn`, every turn is stretched so the smallest is exactly `minTurn`.

| Apps on the GPU | Turns |
| --- | --- |
| 70 and 30 | 11,667 µs and 5,000 µs |
| 90 and 10 | 45 ms and 5 ms |
| One app, any share | 10 ms |
| 80 and 60 | 6,667 µs and 5,000 µs, with a warning: the shares are over 100 |

Two things follow that are easy to miss:

- **Only apps the agent manages are in the plan.** An app with no rule (and `defaultShare` 0), or without the shim, keeps the GPU's default 2 ms turn and still takes its turns. It takes time away from the managed apps, so their split of the *whole* GPU is no longer what the rules say.
- **A small share means a long wait.** With 95 and 5, the small app waits up to 95 ms for its next turn; with 99 and 1, up to 495 ms.

## While it runs

| Signal | Effect |
| --- | --- |
| `SIGHUP` | Reads the file again and replans every GPU. Only the shares are reloaded; other keys need a restart. A file with an error is refused and the running shares stay |
| `SIGUSR1` | Logs the current plan: every GPU, every app, its share, the turn it should have and the turn in force |
| `SIGTERM`, `SIGINT` | Stops. Every app is back on normal turns before the agent exits |

Apps are never restarted for any of this. After an agent restart, the shims reconnect by themselves (within 2 seconds) and get their turns again.

## When things go wrong

| Situation | What the agent does |
| --- | --- |
| The NVIDIA driver is outside branches 535 to 620, or no driver is loaded | Logs `NOT ENFORCING on this node`, serves no socket, and stays running. No app is touched |
| Another agent already serves the socket | Refuses to start |
| A turn length cannot be set | Logs it, shows it under `SIGUSR1`, and tries again after 1 s, doubling up to 30 s |
| The driver does not keep a turn length | The same. The shim puts the app's own turn back meanwhile |
| An app stops answering | Its shim is disconnected, which makes the shim undo everything |
| The shares on a GPU add up to more than 100 | Still splits in proportion, and warns |

## Not built yet

- Hard limits and priority (Stage 6), metrics (Stage 7), multi-GPU apps switched together (Stage 8).
- Shares from Kubernetes claims and automatic shim injection (Stage 5).
- **Multi-GPU apps:** each GPU is planned by itself. A job that needs all its GPUs at the same moment can run far below its share ([week 3, E11](../spike/results/week3.md#e11-nccl)). Do not rely on shares for such jobs yet.
