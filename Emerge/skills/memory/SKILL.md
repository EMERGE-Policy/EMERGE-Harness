---
name: memory
description: Persistent long-term facts and original image snapshots that remain available across sessions.
metadata: {"Emerge":{"always":true}}
---

# Memory

`memory/MEMORY.md` stores long-term facts such as preferences, project context, relationships, and important notes. It is loaded into every conversation.

## When to Update MEMORY.md

Write important facts immediately using `edit_file` or `write_file`:

- User preferences ("I prefer dark mode")
- Project context ("The API uses OAuth2")
- Relationships ("Alice is the project lead")

## Auto-consolidation

Old conversations are automatically consolidated into `MEMORY.md` when the session grows large. Image memories keep their original files and stored paths. Preserve those references when updating memory.

## Image Memory

- Call `observe_scene` to view all current robot cameras. It finds their paths from `artifacts/observations/observation.json`; no camera filenames are needed in a skill.
- Call `view_image` with a workspace-relative or absolute path to inspect another local image.
- Both tools put actual image pixels into context and save full-resolution originals under `memory/images/`.
- Read `memory/images/index.jsonl` to find historical images by source and time; observations also record camera and revision. Call `view_image` with the stored path to recall an image.
- Keep visual memories as images and references. After an action changes the scene, call `observe_scene` again for current evidence.
