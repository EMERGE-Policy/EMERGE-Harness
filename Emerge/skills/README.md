# Emerge Skills

This directory contains built-in skills that extend Emerge's capabilities.

## Skill Format

Each skill is a directory containing a `SKILL.md` file with:

- YAML frontmatter (name, description, metadata)
- Markdown instructions for the agent

## Reading workspace images from a skill

A main-agent skill runs as instructions in the main agent's context and uses its
registered tools. For current robot cameras, the skill can simply instruct:

```text
Before judging the current scene, call observe_scene and inspect every returned
CURRENT camera view. After an action changes the scene, call observe_scene again.
```

No camera filename or machine-specific absolute path is needed. The controller
publishes `artifacts/observations/observation.json` under the active workspace.
`observe_scene` follows its `views[].image_path` entries, using the same discovery
protocol as `object_location` and `task_verification`. It loads actual image pixels
and saves original snapshots in `memory/images/` with camera and revision metadata.

For another uploaded image, use `view_image` with its path relative to the workspace.
If the producer does not publish an observation manifest, name the upload directory
in the skill, use `list_dir` to discover the relevant file, then call `view_image`.
The producer must identify which image is relevant or current; arbitrary files are
not automatically treated as the current robot observation.

To recall a historical image, read `memory/images/index.jsonl` and pass a stored
path to `view_image`. Skill Markdown is loaded as text; an image filename or Markdown
image link alone does not load the image pixels into model context.

## Attribution

These skills are adapted from [OpenClaw](https://github.com/openclaw/openclaw)'s skill system.
The skill format and metadata structure follow OpenClaw's conventions to maintain compatibility.

## Available Skills

| Skill | Description |
|-------|-------------|
| `memory` | Persistent text and image memory (always loaded) |
| `attach` | Rule-based robot control (geometry-driven motion primitives) |
| `vla` | VLA policy control (natural language instructions) |
| `wam` | Cosmos Policy WAM control (bounded action chunks) |
