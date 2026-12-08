# Follow along on your own TPU

For a session where everyone has a Cloud TPU VM with one chip (a v6e-1). The presenter runs
each demo on stage; you run the same files on your VM right after. Five steps, numbered as
on the "Your turn" slides.

Everything here was run on a clean Compute Engine TPU VM (`ct6e-standard-1t`, Ubuntu 22.04)
on Dec 7, 2026. Every number you see is your own run's.

## Set up (once, a few minutes)

**Everything on this page runs on the TPU VM, not on your laptop.** Your laptop is only the
terminal. Log in to your VM (ssh), with a terminal at least 140 columns wide, and there:

```bash
git clone https://github.com/RobMulla/torchtpu-inference-workshop
cd torchtpu-inference-workshop
bash setup.sh
```

`setup.sh` runs unattended and is safe to run again. It installs:

- `~/venv-torchtpu`: TorchTPU (torch + torch_tpu), the clients of the serving demos,
  TensorBoard with XProf, and [tpu-top](https://github.com/hosseinsarshar/tpu-top), a
  community monitor for the chip;
- `~/venv-vllm`: vLLM on TorchTPU (`vllm-torchtpu`), in a venv of its own;
- the weights of `Qwen/Qwen3-8B`, the model the engine serves on one chip;
- one line in `~/.bashrc` that sources [`tools/env.sh`](tools/env.sh): the environment a
  Compute Engine TPU VM needs (read the file; it is short).

Then open the session:

```bash
bash tools/session.sh
```

A shell on the left, the chip on the right: which process holds it, how much HBM is in
use, how busy it is. It is a tmux session of its own. If your connection drops, log in
again and run the same line: everything is still there. `Ctrl-b o` moves between panes,
`Ctrl-b d` leaves the session running, `bash tools/session.sh stop` ends it.

A first check, in that shell: `python check.py` asks PyTorch whether the TPU is there
(`available: True`, `device: tpu`) and multiplies two small matrices on the chip.

In this shell the runtime's start-up log lines are hidden, so a script's own output is
what you read; `command python ...` shows everything.

**One rule for the whole session: a TPU chip runs one process at a time.** The training
scripts and the scripts of steps 1, 2 and 5 take the chip while they run; the serving engine of steps 3 and 4 takes
it until you stop it. `engine.sh status` says who has it.

## Training. A small network, three scripts

The training part of the day, before the inference steps. In the session's shell:

```bash
cd ~/torchtpu-inference-workshop/demos/05_train
python train1_loop.py eager
python train1_loop.py compiled
```

`train1_loop.py` trains a small convolutional network to read handwritten digits (MNIST,
downloaded once; without a network it makes its own images and says so): 200 steps in
bfloat16, every batch the same shape, the loss kept on the chip until it is printed.

Look for: the loss falls and the accuracy on held-out images prints at the end; in the
compiled run step 1 takes seconds, which is the compile; after it the steps are quick in
both.

```bash
python train2_shapes.py ragged
python train2_shapes.py drop_last
```

The data does not divide into whole batches: six of 256 and a last one of 100. Look for:
in `ragged` the step with the batch of 100 takes seconds, a new shape and a second
compile; with `drop_last` every step has the same shape.

```bash
python train3_sync.py every_step
python train3_sync.py every_n
```

Look for: the same losses in both, and more steps per second when the loss is added up on
the chip and read every 50 steps than when `loss.item()` is called at each step. The first
line of each run includes the compile.

Then `cd ../01_one_chip` for the inference steps.

## Step 1. One script, eager then compiled

The shell starts in `demos/01_one_chip`.

```bash
cat example1_eager.py
python example1_eager.py
diff example1_eager.py example2_compile.py
python example2_compile.py
```

Look for: the step time each run prints once it has settled; the first step of the
compiled run, which is the compile; your process on TPU 0 in the right pane.

If you are ahead: `TORCH_TPU_DEFER_AND_FUSE=1 python example1_eager.py` is the same file
in the optimized eager mode.

## Step 2. Five input lengths, then start the engine

```bash
python example3_shapes.py static
python example3_shapes.py pad
```

Look for: with `static`, a slow first step for every new length (a compile each time);
with `pad`, only two, because every input is rounded up to one of two sizes.

Then start the serving engine. It needs a few minutes: it loads the weights into HBM,
reserves the KV cache, and compiles a program for every shape it will serve.

```bash
engine.sh start vllm
```

It prints a line every ten seconds and says `ready` when the server answers. Leave it and
look up; the session goes on while it starts. Watch HBM fill in the right pane.

## Step 3. One long prompt, asked about twice

```bash
engine.sh status
cd ../02_sglang
cat ask.py
python ask.py 8000
```

`ask.py` sends PyTorch's `nn.Transformer` source with a question, then the same document
with a second question. `8000` is the port of the vLLM server you started (SGLang's is
30000); both engines cache prefixes by default.

Look for: the time to the first token for each question, and the last line of each
answer, which says how many prompt tokens came from the cache.

## Step 4. One request, then 64 at once

```bash
cd ../03_vllm
python burst.py 1
python burst.py 64
```

Look for: tokens per second in total, and for each request, in the two runs.

Then the same burst with long contexts, next to the engine's own counters:

```bash
engine.sh watch
python burst.py 64 3000
```

`engine.sh watch` opens `kv_watch.py` in a pane under the shell: the share of the KV cache
in use, requests running and waiting, evictions, tokens per second. `burst.py 64 3000`
gives each of the 64 requests about 3,000 tokens of its own context, which on one chip is
more than the cache holds.

Look for: the cache bar reaching the top; requests waiting for room; `evict` counting the
requests the engine set aside and started again. If you want more: `python burst.py 128
3000`.

Then stop the engine. The last step needs the chip.

```bash
engine.sh unwatch
engine.sh stop
```

## Step 5. RMSNorm in ops, then as one kernel

```bash
cd ../04_kernel
cat rmsnorm_eager.py
python rmsnorm_eager.py
cat rmsnorm_pallas.py
python rmsnorm_pallas.py
python rmsnorm_tiles.py
```

Look for: the step time of the three plain ops and of the one kernel; `max abs diff`,
which says the two give the same answer; in the tile sweep, small tiles are slow and
then the time flattens.

## Step 6, if you have time. Look at a profile

Step 1 printed step times. A profile shows what the chip did inside one step. The engine
must be stopped (the end of step 4).

```bash
cd ../01_one_chip
python profiler.py eager
python profiler.py compiled
tensorboard.sh
```

`profiler.py` is the model of step 1 under the standard PyTorch profiler, with the TPU as
one of its activities; it writes a trace of five steps. `tensorboard.sh` starts TensorBoard
with XProf, the TPU profiler, on the VM and prints one link per trace.

TensorBoard listens on the VM only. To see it, forward its port from your laptop, in a
second terminal on the laptop that you leave open:

```bash
ssh -L 6006:localhost:6006 <your VM>
# or: gcloud compute ssh <your VM> -- -L 6006:localhost:6006
```

Then open a printed link in the laptop's browser. Click the timeline once; `w` and `s`
zoom, `a` and `d` move.

Look for: in `eager`, one step is many small programs with gaps between them, where the
chip waits for the host; in `compiled`, one step is one program. The kernel scripts of
step 5 wrote traces too (`rmsnorm_eager`, `rmsnorm_pallas`): three ops against one.

## After the session

- **A profile of the engine.** `bash demos/03_vllm/profile.sh` profiles the running
  engine over a small burst; `tensorboard.sh` then lists its trace with the others.
- **What the compiler built.** `bash hlo.sh` in `demos/01_one_chip`.
- **The agent suite.** The second part of the workshop is in
  [`agent_suite/`](agent_suite/). Stop the engine first.
- **On four chips** the same two `serve.sh` files serve `Qwen/Qwen3-32B` across all of
  them; nothing else changes.

## If something does not work

| What you see | What to do |
|---|---|
| A script waits up to 45 seconds before its first line | The chip is still being released by the script you ran just before. It only shows when two runs follow each other at once; nothing to fix |
| A script sits silent for minutes before its first line | The shell lacks the TPU environment. Open a new shell, or `source tools/env.sh` |
| `engine.sh: command not found` | You are not in the session's shell. `bash tools/session.sh`, or call it as `bash tools/engine.sh` from the top of the clone |
| A script fails at its first op, or `engine.sh start` says an engine is already running | Something else has the chip. `engine.sh status`, then `engine.sh stop` |
| `engine.sh start` says the server stopped | It prints the end of the log; the whole log is `logs/vllm.log` |
| No monitor in the right pane, or a plain table in place of tpu-top | The terminal was narrower than 130 columns when the session started. Widen it, `bash tools/session.sh stop`, start it again |
| `ask.py` or `burst.py` cannot connect | The engine is still starting. `engine.sh status`; `engine.sh log` follows its log |

## Clean up

`engine.sh stop`, `bash tools/session.sh stop`, and delete the VM when you are done with
it: a TPU VM bills while it exists.
