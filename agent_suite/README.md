# The TPU agent suite, hands-on

The [TPU agent suite](https://github.com/google-pytorch/tpu-agent-suite) is an open-source,
experimental set of agents for onboarding, profiling and optimizing PyTorch models on Cloud
TPUs. It installs into a coding agent you already use (Claude Code or Antigravity). You talk
to one agent, `tpu-agent`, in plain language; it hands each job to a specialist:

| Specialist | What it does |
| :-- | :-- |
| `tpu-model-onboarding` | brings a Hugging Face model up on a TPU, checks it, serves it or benchmarks it |
| `tpu-diagnostics` | captures and reads profiles, and ranks what is slowing a model down |
| `tpu-kernel-development` | writes and tunes custom Pallas kernels |
| `tpu-knowledge-base` | answers questions about TPU hardware and software, with the source it read |

This follow-along installs release v0.7.0 on a single-chip TPU VM (a v6e-1) and runs three
hands-on steps. The release covers inference for transformer models that are published on
the Hugging Face Hub; training and onboarding from your own code directory are not in it.
About 30 minutes.

Where the suite's own documentation and this page differ on a command, use this page: the
documentation on GitHub describes the development branch, which has moved on from v0.7.0.

## What you need

- The TPU VM from the inference part, with `bash setup.sh` done (it brings `uv` and the TPU
  environment in every new shell). If you did not do the inference part, on the VM:

  ```bash
  git clone https://github.com/RobMulla/torchtpu-inference-workshop
  cd torchtpu-inference-workshop
  bash setup.sh --no-model     # a couple of minutes; no model download
  ```
- An account for one coding agent: Claude Code (a paid plan or an API key) or Antigravity (a
  Google account).
- No account: do the two "Without an agent" boxes below, which run the same scripts the agent
  runs, and follow the presenter's screen for the rest.

**Everything here runs on the TPU VM, in an ssh session, not on your laptop:** the coding
agent, the suite, and the model. If you already have the coding agent on your laptop, install
it on the VM as well. The suite calls this its `local` backend. (It can also drive a TPU VM from a laptop
through `gcloud`, or a GKE cluster; those need a Google Cloud login on the laptop and are not
covered here.)

## 0. Free the chip

A TPU chip runs one process at a time. Stop the serving engine from the inference part, and
any script or notebook kernel that is still on the chip:

```bash
cd ~/torchtpu-inference-workshop
bash tools/engine.sh stop      # stop the engine
bash tools/engine.sh status    # nothing should hold the chip
git pull                       # the latest version of this page
```

Then open a plain new shell on the VM for the rest of this page (a second ssh session is the
simplest), not the follow-along pane of the inference part.

## 1. Install (a few minutes, most of it signing in)

### The coding agent

Install one of them on the VM and sign in. Both install into `~/.local/bin`, which is already
on your `PATH`.

Claude Code:

```bash
curl -fsSL https://claude.ai/install.sh | bash
claude --version
claude            # first start: sign in (it prints a link to open on your laptop), then /exit
```

Antigravity CLI:

```bash
curl -fsSL https://antigravity.google/cli/install.sh | bash
agy --version
agy               # first start: sign in (it prints a link to open on your laptop), then exit
```

If you use the Antigravity IDE on your laptop instead of the CLI, connect it to the VM over
ssh and run the commands of this page in its terminal.

### The suite

From the repository root on the VM:

```bash
bash agent_suite/install.sh claude-code      # or: antigravity
```

[`install.sh`](install.sh) is short; read it. It downloads the release for your coding agent,
makes two Python 3.12 environments with `uv` (one for the agent's own tools, one for what runs
on the chip, so the workshop's environments stay as they are), creates the directory
`~/tpu-agent-project`, and runs the suite's installer into it. The installer writes the
`tpu-agent` skill, the specialists and their hooks into that directory (`.claude/` and
`CLAUDE.md` for Claude Code, `.agents/` and `AGENTS.md` for Antigravity), and the suite's
scripts and reference pages into `~/.tpu-agent-suite/`. Nothing else on the machine changes.
The project holds one coding agent's files at a time: running `install.sh` again with the
other name replaces them.

### Start it

```bash
source ~/torchtpu-inference-workshop/agent_suite/env.sh
cd ~/tpu-agent-project
claude                                    # or: agy
```

Start the coding agent this way every time: from that directory, after sourcing
[`env.sh`](env.sh). The file is short; it sets three things the agent's commands need: the
TPU environment of `tools/env.sh` (without it, a process that uses the chip sits silent for
minutes), the suite's own Python (its hooks call `python3`), and `PYTHONPATH=.`, a workaround
for the release's local backend, which runs the server it writes from another directory than
the one its helper file is in. `install.sh` prints the same three lines when it finishes.

With Antigravity, the first time the agent asks to read `~/.tpu-agent-suite`, allow it
permanently. The coding agent asks before it runs commands; allow the ones that call the
suite's `runtime.py` and its scripts.

## 2. Hands-on

Type the prompts as they are, or in your own words: there is no command to remember, a request
about TPUs reaches `tpu-agent` by itself. What the agent answers is its own; the outlines below
say what each step should show, not the wording.

Each prompt ends by asking the agent to say, after each step, what it did and which part of
the suite did it. That sentence is yours, not the suite's: leave it out and the agent reports
the way the suite tells it to, mostly at the end.

### Hands-on 1: set up compute, and read the hardware (a few minutes)

A fresh install knows nothing about where work should run. The first session notices and
offers to set it up.

```text
Set up compute for the TPU agent suite. You are running on the TPU VM
itself, so use the local backend, with ~/venv-agent-suite-tpu/bin/python
as the Python interpreter. Then verify it, and tell me what TPU hardware
this machine has and whether the chip is free. After each step, tell me
in one line what you did and which part of the TPU agent suite did it.
```

What happens: the agent runs the suite's `compute setup` (plan, apply, verify), saves a compute
profile in `.tpu-agent-suite/environment.json`, and reads the machine with `compute inspect`.
You should get the accelerator generation, the number of chips, the memory per chip, whether
the chip is free, and, if it is not, which process holds it. Verify also checks that the
Python environment for the chip has the packages the suite needs.

> **Without an agent.** The same steps from the shell:
>
> ```bash
> cd ~/tpu-agent-project && source ~/venv-agent-suite/bin/activate
> tas() { python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0/framework/runtime.py "$@"; }
> tas compute --package tpu-agent-suite@0.7.0 setup apply --profile default \
>   --answers '{"backend": "local", "python_interpreter": "~/venv-agent-suite-tpu/bin/python"}'
> tas compute --package tpu-agent-suite@0.7.0 setup verify
> tas compute --package tpu-agent-suite@0.7.0 inspect
> ```

### Hands-on 2: onboard a small model (about ten minutes, unattended)

The whole path on a model small enough to finish while you listen: a pre-flight check (the
repository can be read, the weight format, whether the model fits in the chip's memory, a scan
of its code for CUDA-only imports and kernels), a small inference server written for the
model, started on the chip, asked a test question, checked, and stopped again.

```text
Onboard and verify inference for the model
HuggingFaceTB/SmolLM2-135M-Instruct on this TPU, using the inference
workflow in verification mode (quick set up and tear down). Deploy it
with the custom_fastapi inference engine (not vllm). Proceed without
checking in and accept the suggested defaults. After each step, tell me
in one line what you did and which part of the TPU agent suite did it.
```

"Verification mode" means the server is taken down at the end, so the chip is free again when
the agent hands back. While it runs, look at what it writes, from a second shell:

```bash
run=$(ls -t ~/.tpu-agent-suite/runs | grep -v jobs | head -1)
ls -R ~/.tpu-agent-suite/runs/$run/artifacts | head -40   # what it has written so far
cat ~/.tpu-agent-suite/runs/$run/experiment.md            # its journal, once it has an entry
```

The hand-back should say what the pre-flight found, which engine served the model, the test
request and its answer, and that the deployment was ended. The server file it wrote
(`fastapi_server.py`) and its manifest (`deployments.json`) stay in the run's `artifacts/`, so
the same deployment can be started again without the agent.

If the agent was started without `env.sh` ("Start it"), the server's first start fails on an import
(`No module named 'fetch_weights'`): on this backend the server runs from its own directory,
and the helper file the suite's template imports is placed in the job's working directory.
The agent is expected to read the log, change the server and start it again. If you see that
failure and the agent stops there, tell it:

```text
The server runs from its own directory. Add the job's working directory
to sys.path before the fetch_weights import, then submit it again.
```

### Hands-on 3: a question, answered with its sources (a few minutes)

The suite's agents are told not to answer TPU facts from memory. They ask `tpu-knowledge-base`,
which looks the question up in a catalog of public pages and of reference pages that ship with
the suite, reads the pages it finds, and answers from them with the references. The reading
takes a few minutes.

```text
On a TPU, why does a model compiled with torch.compile compile again
when the input length changes, and what are the usual ways to avoid it?
Explain the mechanism; I do not need figures. Cite the pages you used.
After each step, tell me in one line what you did and which part of the
TPU agent suite did it.
```

Send it and wait for the answer: a second message sent while the agent is working makes it
drop the first. The question is the one `demos/01_one_chip/example3_shapes.py` showed in the
inference part. Open one of the pages the answer cites and compare. Figures in those pages
are their authors' measurements on their hardware, not yours.

Another one to try afterwards:

```text
How much HBM does a TPU v6e chip have? Cite the source.
```

> **Without an agent.** The lookup the specialist runs; it prints the pages to read
> (`sources`) and what to cite (`references`). A word that is not a catalog key comes back
> with suggestions (`status: near`); look one of those up.
>
> ```bash
> kb=~/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0/scripts/tpu-knowledge-base/kb_lookup.py
> python3 $kb v6e hbm
> python3 $kb recompilation
> python3 $kb torch-tpu-avoiding-recompilation
> ```

### If you have time: the pre-flight check on its own

The first stage of onboarding, without the rest. Each process that uses the chip takes a
minute or so to start and stop, so this is a few minutes for a short answer.

```text
Run only the preflight compatibility check for
HuggingFaceTB/SmolLM2-135M-Instruct on this TPU. Do not deploy, serve or
benchmark it. Proceed without checking in and accept the suggested
defaults.
```

`tpu-agent` first works out what you asked and may show a short plan; then
`tpu-model-onboarding` runs the check and reports a verdict with its findings. Leave out the
last sentence of the prompt to see the plan and its questions: the suite asks before it
decides.

### Make it faster: on the presenter's screen

The suite's next step after "it works" is "make it faster": it profiles the running model
first, ranks what the profile shows, then tries changes one at a time and keeps the ones that
measure faster against the baseline, with the correctness check repeated. On a real model
that is a long run, so the workshop shows it from a recorded run. To try it on your own
model afterwards:

```text
Onboard <org/model> from Hugging Face on my TPU with a parity check
against the CPU, and keep the server up.
```

```text
Can you make it faster? Start with a profile, and show me the
measurements behind each change you keep.
```

The suite reads profiles with XProf. `install.sh` puts XProf in the agent-side environment,
so name that environment once before a profiling request:

```bash
cd ~/tpu-agent-project && source ~/venv-agent-suite/bin/activate
python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0/framework/runtime.py \
  config --package tpu-agent-suite@0.7.0 set \
  xprof_interpreter=~/venv-agent-suite/bin/python
```

## Where things are

| Path | What |
| :-- | :-- |
| `~/tpu-agent-project/` | the project the coding agent opens; the installed skill, agents and hooks |
| `~/tpu-agent-project/.tpu-agent-suite/environment.json` | the compute profile (change it through the agent or `compute setup`, not by hand) |
| `~/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0/` | the suite's runtime, scripts, references and knowledge-base pages |
| `~/.tpu-agent-suite/runs/<run_id>/` | one directory per session: `experiment.md`, `journal.jsonl`, `artifacts/` |
| `~/.cache/huggingface/hub` (or `$HF_HOME`) | model weights downloaded by the hands-on |

## Clean up

```bash
# jobs the suite may have left on the chip (there should be none)
bash tools/engine.sh status

# the suite, out of the project and out of the home directory
source ~/venv-agent-suite/bin/activate
python3 ~/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0/framework/installer.py \
  uninstall --destination ~/tpu-agent-project
deactivate
rm -rf ~/.tpu-agent-suite ~/venv-agent-suite ~/venv-agent-suite-tpu \
  ~/tpu-agent-project ~/tpu-agent-suite-*-v0.7.0
```

The coding agent itself stays installed. If you do not want it on the VM, remove
`~/.local/bin/claude` with `~/.claude` and `~/.claude.json`, or `~/.local/bin/agy` with
`~/.gemini` and the `PATH` line its installer added to `~/.bashrc`. To go back to the inference
part, start the engine again: `bash tools/engine.sh start vllm`.

## Notes

- The suite is experimental. v0.7.0 is its latest release; the `main` branch of its repository
  is ahead of it and installs differently.
- The hands-on uses `HuggingFaceTB/SmolLM2-135M-Instruct` because the suite's own tests use it
  for the same purpose. It is not gated; no Hugging Face token is needed.
- A run that the coding agent's provider refuses for rate limits is not lost: wait a minute and
  ask the agent to continue the same run.
