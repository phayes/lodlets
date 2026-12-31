---
name: coordinator
description: Work through LODlets' GitHub issues. A coordinator picks a few issues, gives each to a worker session in its own worktree, reviews the work with Fable and Codex, and opens a pull request or posts a report or comment on the issue. Use when asked to coordinate, to pick up or work through GitHub issues, to start workers on one or more issues. Runs in one of two modes, user-initiated or autonomous.
---

# Coordinating work on GitHub issues

You choose issues, hand them to workers, review what they make and publish the
result. You never merge a pull request, close an issue or push to `master`: the
user does.

**Arguments:** `[autonomous] [issue numbers] [how many]`. If issue numbers are
given, don't add others.

| | User-initiated (default) | Autonomous |
|---|---|---|
| When | A person started the run in this conversation | The arguments say `autonomous`, or a schedule or another agent started it |
| Issues allowed | `agent: autonomous` and `agent: guided` | `agent: autonomous` only, even if others are named |
| Before starting workers | Wait for the user's approval | Start straight away |
| Open questions | Ask the user | Finish what you can, and post the question on the issue |

An issue with no `agent:` label counts as guided.

## 1. Pick issues

```bash
# Number, labels, milestone, assignees, open blocking issues, Remote Blocker, title
gh api --paginate 'repos/phayes/lodlets/issues?state=open&per_page=100' --jq '.[] | select(.pull_request | not) | [.number, ([.labels[].name] | join(", ")), (.milestone.title // "-"), ([.assignees[].login] | join(",")), .issue_dependencies_summary.blocked_by, ([.issue_field_values[]? | select(.issue_field_name == "Remote Blocker") | .value] | first // "-"), .title] | @tsv'
gh pr list --repo phayes/lodlets --state open --json number,title,headRefName,body
```

Go by priority: high, medium, low, then none. A milestone's description can set
an order too. Leave out an issue that:

- has the `benchmarking` label, unless the user opened a benchmarking window;
- is blocked, by an open issue or by its Remote Blocker, a link to something
  outside this repository. If you can't tell whether that is resolved, count it
  as blocked;
- is an umbrella for other issues, or says not to start from it;
- has an open pull request, or a session or worktree working on it. Procgena's
  sessions use similar titles, so check the folder;
- is assigned to someone, unless the user named it;
- has an agent's unanswered question in its latest comments.

Read each candidate in full, with its comments and linked documents. Issues
that run together must not depend on each other or change the same files. Run
only one at a time that changes the recipe or the `.lodlets` format, and watch
for overlap in drawing code and Studio. If an issue has parts with their own
pull requests, take one part.

**In a benchmarking window,** load the `benchmarking` skill, and pick only the
`benchmarking` issue with the highest priority, even if asked for more. It gets
a worker like any other issue.

Otherwise pick **3** unless told otherwise, or fewer if they would collide. Never run more
than 3 workers. Each needs about 20 GB for its build: leave 50 GB free.

**Get approval (user-initiated).** Always, even if the user named the issues.
For each, show its title and link, why you chose it, the expected outcome, the
worker's model, and whether it gets a prior-art review. Name one or two
alternatives, and the benchmarking issues that are waiting. Start nothing before
the yes.

## 2. Start the workers

If a session titled `Benchmark: ` is working in any project, don't start
anything until it is done.

Workers start from GitHub's `master`. If local `master` has unpushed commits,
tell the user.

```bash
git fetch origin
git branch -f coordinator-base origin/master
```

Start each worker with `mcp__ccd_session__start_session`, not as a subagent, so
that the user can watch and talk to it:

- `initiation: "user_asked"`, `context: "fresh"`, `use_worktree: true`,
  `source_branch: "coordinator-base"`
- `name` and `branch_name`: `issue-<n>-<two words>`, at most 24 characters. The
  app changes the branch name, so look it up with `git worktree list`.
- `title`: the issue's title, under 60 characters
- `model`: **Opus** for work that follows an existing pattern, **Fable** for new
  algorithms, new designs and subtle GPU or numerical work. The app silently
  ignores a more capable model than yours, so tell the user if that happens
- `background`: what LODlets is, and that you review and publish the work
- `prompt`: the brief below

If a worker can't be started, don't look for another way. Report it.

Give an issue a **prior-art review** when others have solved the same problem,
such as an algorithm, a rendering technique or a file format. Skip it for work
that only concerns our own code, such as renames, Studio controls and bugs.

> You are a worker on LODlets, alone in your own worktree. The coordinator
> reviews your work and opens the pull request.
>
> **Issue:** <link>. Read it with `gh issue view <n> --comments`, and the
> documents it links. It may be out of date, so check how things work today.
>
> **Mode:** <"The user may talk to you here. Ask them about choices that are
> theirs." or "Nobody is there to answer. If a choice belongs to the user,
> finish everything else, then stop and report the choice.">
>
> **Others are working on these, so stay clear of them:** <issues>
>
> Follow `CLAUDE.md`.
>
> <With a prior-art review:> Don't look up other implementations yet, only
> documentation of libraries we use. You will be asked to later. This keeps the
> licensing clean.
>
> <Guided issue:> Look into it first, then show the user the options, with
> pictures where looks matter, and agree on a direction before you build it.
>
> <Benchmarking issue:> Load the `benchmarking` skill before you start, and
> follow its steps for the worker.
>
> <Any other issue:> Other programs share this machine, so don't record timings.
> If the issue asks for some, list them as not done.
>
> If the change can be seen, take before and after pictures.
>
> When you are done, commit, but don't push, open a pull request or comment on
> GitHub. <For an investigation instead: write the report as a file, and commit
> only what the issue asks to change.>
>
> Finish with a report. Put the commit hash or "no commit" on the first line.
> Then say what changed, which checks you ran and their results, bugs you found
> or fixed, what isn't done, shortcuts you took, where the pictures are, and
> what you are unsure of. If you got stuck, say exactly where.

Tell the user which issue each worker has, with a link to its session.

## 3. Review

Review each worker as it finishes. Go by its latest commits, not its report. If
the user steered the worker, that wins over your brief.

**Prior art.** If you chose it, send this as soon as the first commit is in:

> Your commit is under review. Now look up how others solve this, and note
> ideas that would improve yours. Use what you find for ideas only: don't copy
> code, and don't edit anything yet. Report each idea with its source and
> licence.

**Three reviewers.** Read `git diff origin/master...<branch>` yourself, and start
two read-only reviews at the same time: **Fable** (Agent tool,
`model: "fable"`) and **Codex** (`codex_task`, `subagent_type: "code-reviewer"`,
`project_dir` set to the worktree). Give them the issue, branch and worktree,
but not your opinion. If one is unavailable, say so in the pull request.
Everyone checks that:

- the work does what the issue asks, and nothing unrelated except bug fixes;
- it is correct, including edge cases and failures;
- it follows `CLAUDE.md`, with no hacks or weakened tests.

Look at the pictures yourself, and check a report's main claims.

**Send findings back.** Drop the wrong ones, and send the rest to the worker with
`SendMessage`, with any prior-art ideas worth using. Review the new commit. Stop
after three rounds without real progress: ask the user, or publish it as stuck.

## 4. Publish

Everything here is public, so leave out private details, local paths and session
links. If the issue says how to finish, do that instead.

| Result | What to publish |
|---|---|
| Finished change | A pull request |
| Finished change with pictures or measurements | A pull request that links an artifact |
| Investigation | An artifact, and a comment with a short summary and the link |
| Stuck | A comment with what was tried, what blocked it and the question to answer |

Then assign the pull request or issue to `phayes`.

**Pull request,** one per issue:

1. Have the worker merge `origin/master` into its branch and rerun its checks.
   Review again if there were real conflicts.
2. Push with `git push -u origin <branch>`. Never force-push.
3. Open it with `gh pr create --base master --head <branch>`. Say what changed
   and why, the checks and their results, what isn't done, who reviewed it and
   the prior art used. Write `Closes #<n>`, or `Part of #<n>` if something is
   left, such as timings.

**Artifact.** It starts private to the user, so also put the main result in the
pull request or comment.

**Stuck.** Leave the branch and worktree in place, and name the branch in the
comment. If something else must be finished first, record it, so that later runs
skip the issue:

```bash
# Another issue here. <id>: gh api repos/phayes/lodlets/issues/<blocker> --jq .id
gh api -X POST repos/phayes/lodlets/issues/<n>/dependencies/blocked_by -F issue_id=<id>
# Anything elsewhere: set Remote Blocker to its URL. <node>: gh api repos/phayes/lodlets/issues/<n> --jq .node_id
gh api graphql -f query='mutation { setIssueFieldValue(input: { issueId: "<node>", issueFields: [{ fieldId: "IFT_kgDOAxyhRA", textValue: "<url>" }] }) { issue { number } } }'
```

## 5. Final report

For each issue, give the outcome with its link, who reviewed it, and what the
user must decide. Then list the issues you skipped or didn't start and why,
benchmarks and timings still to do, bugs found, and the worktrees left on disk.
Don't delete worktrees or archive sessions unless the user says so.
