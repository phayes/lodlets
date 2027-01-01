//! Checks the instructions in `skills/` for invalid examples, unknown names and broken
//! documentation links.
use crate::Command;
use clap::{CommandFactory, Parser};
use lodlets::{ModelConfig, ViewQuality};
use std::{collections::BTreeSet, fs, path::Path};
use yaml_serde::Value;

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
/// Use full GitHub links so readers can open the docs from a copy of the skill in another project.
const DOCS: &str = "https://github.com/phayes/lodlets/blob/master/";
/// Custom properties you can set on a glTF model and mention in a skill.
const PROPERTIES: [&str; 2] = ["bake_part", "bake_color"];
/// Sample filenames allowed in skills. Recipe filenames are checked separately.
const EXAMPLES: [&str; 3] = ["pine.glb", "pine.tuning.md", "tries/00.lodlets"];

/// Lists the problems found in the Markdown text of one skill.
fn problems(text: &str) -> Vec<String> {
    let mut found = vec![];
    let mut prose = String::new();

    // Check each YAML block as a complete recipe and each nonblank shell line as one command.
    let mut blocks = text.split("```");
    prose += blocks.next().unwrap();
    while let Some(block) = blocks.next() {
        let (language, body) = block.split_once('\n').unwrap_or((block, ""));
        match language.trim() {
            "yaml" => {
                if let Err(error) = ModelConfig::from_yaml(body) {
                    found.push(format!("{error:#}"));
                }
            }
            "sh" => {
                let lines = body.lines().map(str::trim).filter(|l| !l.is_empty());
                found.extend(lines.filter_map(|l| command(l).err()));
            }
            other => found.push(format!("a block in an unchecked language, \"{other}\"")),
        }
        match blocks.next() {
            Some(text) => prose += text,
            None => found.push("a block never ends".into()),
        }
    }

    // Look for context only in the same paragraph or table row as the name.
    let rows = prose.replace("\n|", "\n\n|");
    for paragraph in rows.split("\n\n") {
        // Check names inside backticks. Flag unquoted names like `keep_area` and `--dry-run`.
        for (i, span) in paragraph.split('`').enumerate() {
            if i % 2 == 1 {
                found.extend(name(span, paragraph).err());
                continue;
            }
            let links = span.split("](").skip(1);
            found.extend(links.filter_map(|l| link(l.split(')').next().unwrap()).err()));
            let words = span.split(|c: char| c.is_whitespace() || "()[]|,".contains(c));
            let words = words.filter(|w| !w.contains("://") && !w.trim_matches('-').is_empty());
            let bare = words.filter(|w| w.contains('_') || w.starts_with("--"));
            found.extend(bare.map(|w| format!("{w} needs backticks")));
        }
    }
    found
}

/// Uses the lodlets command-line parser to check an example without running it.
fn command(line: &str) -> Result<(), String> {
    match Command::try_parse_from(line.split_whitespace()) {
        Ok(_) if line.starts_with("lodlets ") => Ok(()),
        Ok(_) => Err(format!("{line} isn't a lodlets command")),
        Err(error) => Err(format!("{line}: {error}")),
    }
}

/// Checks the text between backticks against known commands, settings and names.
/// Pass the surrounding paragraph or table row so the check can recognize words
/// such as `preset` in “the `solid` preset”.
fn name(span: &str, paragraph: &str) -> Result<(), String> {
    let known = if let Some(option) = span.strip_prefix("--") {
        let command = Command::command();
        command
            .get_subcommands()
            .flat_map(|c| c.get_arguments())
            .any(|a| a.get_long() == Some(option))
    } else if span.starts_with("lodlets ") {
        return command(span);
    } else if span.contains(':') {
        sections().any(|(before, after)| {
            ModelConfig::from_yaml(&format!("{before}{{ {span} }}{after}")).is_ok()
        })
    } else {
        let quality = format!("{:?}", ViewQuality::MAX).contains(&format!(" {span}:"));
        let preset = ModelConfig::from_yaml(&format!("defaults: {{ preset: {span} }}")).is_ok();
        let folder = Path::new(ROOT).join("skills").join(span);
        let recipe = span == "lodrecipe.yml"
            || span
                .strip_suffix(".lodrecipe.yml")
                .is_some_and(|model| !model.is_empty());
        span == "lodlets"
            || PROPERTIES.contains(&span)
            || EXAMPLES.contains(&span)
            || settings().contains(span)
            || (preset && paragraph.contains("preset"))
            || (quality && paragraph.contains("quality"))
            || recipe
            || folder.join("SKILL.md").is_file()
            || (span.ends_with('/') && Path::new(ROOT).join(span).is_dir())
    };
    known
        .then_some(())
        .ok_or_else(|| format!("`{span}` doesn't exist"))
}

/// Supplies the surrounding YAML to try a setting in each recipe section.
/// This lets a skill show a single setting without the rest of the recipe.
fn sections() -> impl Iterator<Item = (&'static str, &'static str)> {
    [
        ("", ""),
        ("voxlets: ", ""),
        ("meshlets: ", ""),
        ("defaults: ", ""),
        ("materials: { a: ", " }"),
    ]
    .into_iter()
}

/// Lists setting names from the reference recipe, including the commented examples
/// for `preset` and `split`.
fn settings() -> BTreeSet<String> {
    fn collect(value: &Value, keys: &mut BTreeSet<String>) {
        for (key, value) in value.as_mapping().into_iter().flatten() {
            let key = key.as_str().unwrap();
            keys.insert(key.into());
            if ["parts", "materials", "shared_voxlets"].contains(&key) {
                // Skip user-defined names and collect the settings inside each rule.
                let named = value.as_mapping().into_iter().flatten();
                named.for_each(|(_, rule)| collect(rule, keys));
            } else {
                collect(value, keys);
            }
        }
    }
    let text = include_str!("../../../docs/recipes/reference.yml");
    let text = text.replace("# preset:", "preset:");
    let text = text.replace("# split:", "split:");
    let mut keys = BTreeSet::new();
    collect(&yaml_serde::from_str(&text).unwrap(), &mut keys);
    keys
}

/// Checks the local copy of a linked document for the requested heading, if any.
fn link(url: &str) -> Result<(), String> {
    let path = url
        .strip_prefix(DOCS)
        .ok_or_else(|| format!("{url} isn't a link to this repository's documents"))?;
    let (path, heading) = path.split_once('#').unwrap_or((path, ""));
    let text = fs::read_to_string(Path::new(ROOT).join(path)).map_err(|e| format!("{url}: {e}"))?;
    let slug = |line: &str| {
        let title = line.trim_start_matches('#').trim().to_lowercase();
        let kept = title
            .chars()
            .filter(|c| c.is_alphanumeric() || " -_".contains(*c));
        kept.collect::<String>().replace(' ', "-")
    };
    let mut titles = text.lines().filter(|l| l.starts_with('#'));
    (heading.is_empty() || titles.any(|l| slug(l) == heading))
        .then_some(())
        .ok_or_else(|| format!("{url} has no such heading"))
}

#[test]
fn skills_name_only_what_exists() {
    let folders = fs::read_dir(Path::new(ROOT).join("skills")).unwrap();
    let mut count = 0;
    for folder in folders.map(|entry| entry.unwrap().path()) {
        // Only folders under `skills/` need a `SKILL.md` file.
        if !folder.is_dir() {
            continue;
        }
        let path = folder.join("SKILL.md");
        let text = fs::read_to_string(&path).unwrap();
        assert_eq!(problems(&text), [""; 0], "{}", path.display());
        count += 1;
    }
    assert_eq!(count, 3);
}

#[test]
fn invented_names_are_found() {
    for good in [
        "Raise `keep_area` or set `opaque: false`.",
        "Use the `solid` preset and `--dry-run`.",
        "| Slow | The app's quality, such as `voxel_switch` |",
        "Save `lodrecipe.yml` or `oak.lodrecipe.yml` beside `pine.glb`.",
        "```yaml\ndefaults: { preset: solid }\n```",
    ] {
        assert_eq!(problems(good), [""; 0], "{good}");
    }
    for bad in [
        "Raise `keep_leaves`.",
        "Raise keep_area.",
        "Set `keep_leaves: 1`.",
        "Set `density: fluffy`.",
        "Use the `shrub` preset.",
        // Example names such as `Window_Glow` are specific to the reference recipe.
        "Raise `whole`.",
        "Raise `Everything_*`.",
        "Raise `Window_Glow`.",
        // Identify presets and quality settings in the same paragraph or table row.
        "Raise `foliage` for the leaves.",
        "Raise `voxel_switch` for the leaves.",
        "| Slow | The app's quality |\n| Bare | Raise `voxel_switch` |",
        "Set `voxel_switch: 2`.",
        // These filenames fit neither the recipe naming rules nor the list of sample files.
        "Write `recipe.yml`.",
        "Write `pine.recipe.yml`.",
        "Read `notes.md`.",
        "```yaml\ndefaults: { preset: solid }\n",
        "Use `--quick`.",
        "Pass --dry-run.",
        "Run `lodlets polish pine.glb`.",
        "Use `lodlets-polish`.",
        "```sh\nlodlets bake pine.glb --quick\n```",
        "```yaml\ndefaults: { keep_leaves: 1 }\n```",
        "[a](https://github.com/phayes/lodlets/blob/master/docs/missing.md)",
        "[a](https://github.com/phayes/lodlets/blob/master/docs/models.md#missing)",
    ] {
        assert_eq!(problems(bad).len(), 1, "{bad}: {:?}", problems(bad));
    }
}
