---
name: benchmarking
description: Rules for running a benchmark on a quiet machine. Load it before working on a LODlets issue labelled `benchmarking`, as the coordinator or as the worker, and before timing anything.
---

# Benchmarking

Other work on the machine spoils timings, so a benchmark runs alone, and only
in a **window**: a time when the user keeps the machine free. Only the user can
open one, by saying so.

## Coordinator

- **Start one benchmark worker, and nothing beside it.** Wait for your other
  workers to finish first. When it is done and the window is still open, you can
  start the next benchmark.
- **Never stop a session or program you didn't start.** Ask the user.
- **Start the session's title with `Benchmark: `,** so that other projects can
  see it.
- **When the worker is ready to time,** check that the machine is quiet, tell it
  to go, and do nothing until it reports back. If the machine is busy, ask the
  user, or in an autonomous run stop and publish what is ready.
- **Review after the timed runs,** including the prior-art review.
- **Tell the user when the window can close.**

## Worker

1. **Prepare everything:** code changes, checks, optimized builds, bakes and a
   short trial of each case. Commit, report "ready to time" with the commands and
   how long they take, and stop.
2. **When the coordinator says go,** check that the machine is quiet, then time.
   Do nothing else meanwhile. Run each case once untimed first, and alternate
   between versions you compare.
3. **Check again after the last run.** If the machine wasn't quiet, discard the
   numbers and report what was running.
4. **Report the spread** as well as the typical result.

If the issue needs several rounds, repeat these steps for each.

## Is the machine quiet?

Check both, because a session can look finished while its programs still run:

- **Sessions:** `list_sessions` with `limit: 100` shows nothing `working` except
  the benchmark and its coordinator, in any project.
- **The Mac,** a few times over several seconds:

```bash
ps -Ao pcpu,pid,etime,command -r | head -15 | cut -c1-160   # nothing above about 20%
ioreg -r -d 1 -w 0 -c IOAccelerator | grep -o '"Device Utilization %"=[0-9]*'   # close to 0
pmset -g batt | head -1   # AC Power
```
