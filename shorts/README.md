# True-story shorts pipeline

    pip install -r shorts/requirements.txt     # ffmpeg must also be installed
    python shorts/pipeline.py shorts/stories/<name> all

Or run one step: `voice`, `align`, `edit`, `check`.

New story: copy `shorts/stories/kittinger`, then
1. `story.json`: put the approved script in `lines` (`{spoken|shown}` when the caption differs from speech) and set `voice` / `rate`.
2. Put clips in `footage/` and give each one a row in the story's `sources.csv`. `edit` refuses to run if a clip has no complete row, an NC/ND licence, or is illustrative without an "Illustrative footage" label.
3. `shots`: each shot starts when the phrase in `at` is spoken. Options are listed at the top of `pipeline.py`.

`edit` re-renders only shots that changed. `check` writes `work/check/sheet.jpg` (a frame every 2 seconds): look at it before publishing.
Voice: ElevenLabs if `ELEVENLABS_API_KEY` is in `.env`, otherwise edge-tts. Output goes to `output/` and is overwritten by the next story, so move finished files first.

Rebuilding Kittinger: `footage/` is not in git. Download the film named in `sources.csv` and run `python shorts/stories/kittinger/cut.py` from the repo root to recreate the clips.
