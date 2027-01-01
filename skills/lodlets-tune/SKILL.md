---
name: lodlets-tune
description: Improve a LODlets bake recipe step by step with the user, one change at a time, and record what was tried. Use when a baked model should look better, draw faster or take less space.
---

# Tune a recipe

Without a recipe, start with `lodlets-recipe`. To choose what to change, use the table in
`lodlets-diagnose`. For settings, read the [reference](https://github.com/phayes/lodlets/blob/master/docs/recipes/reference.yml).
If you have the docs of the installed version, read its own `docs/` instead of these links.

## Before the first change

Read the recipe and run `lodlets bake pine.glb --dry-run`. It says whether the bake is up to date, and
warns about anything the model loses. Then:

1. **Agree on the problem and the goal.** Which part, at what distance? The goal could be a frame
   time, a file size, or no visible change beyond 20 m.
2. **Agree on how to check it.** See what is at hand, suggest one way, and let the user decide. It
   could be their game or engine, a script that saves pictures, `lodlets studio`, or the user
   looking and telling you what they see. Say what that way can't show.
3. **Agree on fixed views:** near, just before and after each switch, and far. Add a crowd if the
   model is used in one. Work out the [switch distances](https://github.com/phayes/lodlets/blob/master/docs/models.md#3-choose-the-voxel-sizes)
   for the user's resolution, field of view and quality.

Wait for the user's answers. Then **check a baseline in every view** before you change anything. A
bake that is up to date will do. Keep a copy of it.

## Each step

1. Copy the last recipe that you kept, and change **one** thing in the copy. Say what it should do and
   what it might cost. Two settings may change together only if one limits the other.
2. Bake the copy to a new file. The user's recipe and bake stay as they are, so you can always
   compare and go back. A bake can take minutes.

   ```sh
   lodlets bake pine.glb --config tries/02.lodrecipe.yml --output tries/02.lodlets
   ```

3. Check the same views in the agreed way.
4. Compare with the baseline and with the last version you kept. Keep the change or undo it.
5. Record it before the next change.

Stop when the goal is met, when several changes in a row don't help, or when the user says so. Then
copy the best recipe over the user's, bake to the usual place, and check that final file once more.

## The record

Keep it beside the recipe, such as `pine.tuning.md`. Start with the goal, the way of checking and the
views. Then add one row for each step:

| Step | Change, and from which step | Measured | What was seen, and by whom | Kept? Why |
| --- | --- | --- | --- | --- |

## Rules

- **Never say that something looks right or runs faster without a check.** If you can't check it, or
  the agreed way can't show that change, say so and ask. If the user wants to finish anyway, record the result as unchecked. The only thing that
  the bake itself measures is the file's size, so take that from its output.
- **Keep measurements and opinions apart.** The user decides how it should look. If you look at
  pictures yourself, say that it's your impression.
- **One slow or fast frame proves nothing.** Repeat timings, and compare them on the same machine.
- **Don't change the source model** or its `bake_part` properties without asking.
- **Some settings don't need a bake.** [Quality](https://github.com/phayes/lodlets/blob/master/docs/models.md#choose-a-quality)
  applies to every model while the app runs. If all models have the same problem, suggest it first.
