# AutoClip Astra

> 🌐 **More free tools and Windows software at [vynoriq.com](https://vynoriq.com)**: [Free tools](https://vynoriq.com/tools/) · [Toolbox](https://vynoriq.com/tools/all/) · [Software](https://vynoriq.com/software/)

## In short

- **What it does:** Turns long videos and streams into short vertical clips with smart 9:16 crop, captions and titles. It uses a video-understanding AI model, or a free offline mode.
- **Why use it:** Find the clips worth posting in minutes instead of hours, without a paid clipping service or uploading your footage.
- **Price:** Free. More free tools and software at [vynoriq.com](https://vynoriq.com).


**Drop in a 2-hour stream. Get back the 5 clips worth posting: already vertical, captioned, titled, and explained.**

AutoClip Astra is an open-source auto-clipper built on **GPT-6.3 Astra**, OpenAI's model that reads video and audio directly. It doesn't skim a transcript. It **watches the footage and listens to the audio**: the crash, the scream, the laugh, the silence before the punchline. Then it cuts ready-to-post 9:16 clips with ffmpeg.

No key? It still works. A free **offline mode** finds moments from local audio and motion signals, so anyone can try it in two minutes.

<p align="center">
  <img src="docs/media/clip01.gif" width="216" alt="A clip cut by AutoClip Astra from raw gameplay">
  &nbsp;&nbsp;
  <img src="docs/media/ui.jpg" width="560" alt="AutoClip Astra local web UI with four picked clips and the interest timeline">
</p>
<p align="center"><sub>Real output. Left: clip #1 picked from a 53 s raw gameplay sequence (offline mode, NVENC, 22.5 s total on an RTX 5070). Right: the local web UI after the same run.</sub></p>

---

## Why this exists

Every open-source clipper we tried does the same thing: transcribe, send the text to an LLM, ask "which part is funny?". That works for talking heads. It fails on a gameplay fail with no words, a crowd losing it, a car flying off a cliff, or a long pause before a punchline. Transcripts can't hear any of that. OpusClip and similar tools do better, but they're paid and your footage goes to their servers.

GPT-6.3 Astra is the first OpenAI model that reads video files natively through the Responses API (`video_read` tool) and hears audio without a transcription step. AutoClip Astra wraps it in a proper clipping pipeline: cost control, smart chunking, action-following crops, word-timed captions, and an honest report on why each clip was picked.

| | Transcript-only clippers | Paid SaaS clippers | **AutoClip Astra** |
|---|:---:|:---:|:---:|
| Understands what is **seen** (action, fails, reactions) | No | Partly | **Yes** (Astra watches frames) |
| Understands what is **heard** beyond words (laughs, impacts, tone) | No | Partly | **Yes** (native audio, plus local loudness/impact/laughter signals) |
| Works on videos with **no speech** (gameplay, sports) | No | Partly | **Yes** |
| Free mode with **no API key** | Rarely | No | **Yes**, fully local |
| Your video stays on your machine | Varies | No | **Yes** in offline mode; Astra mode uploads a small proxy and deletes it afterwards |
| Shows **cost before** it spends anything | No | Subscription | **Yes**, estimate first, `--yes` or a click to run |
| Explains **why** each clip was picked | Rarely | Score only | **Yes**, with timestamps, in JSON + Markdown |
| Output quality | Often re-encoded twice | Plan-limited | One encode from the source, CRF 17, up to **2160x3840** |
| Open source | Yes | No | **Yes, MIT** |

## Quickstart (3 commands)

```bash
pip install "autoclip-astra[all] @ git+https://github.com/vynoriq/autoclip-astra"
autoclip my_stream.mp4 --clips 5 --length 30-60 --style gaming
autoclip ui            # local web UI on http://127.0.0.1:8790
```

You need **ffmpeg** on your PATH ([download](https://ffmpeg.org/download.html)). Python 3.10+ (developed on 3.12).

For Astra mode, set your own key first. It is never bundled, logged or sent anywhere except OpenAI:

```bash
export OPENAI_API_KEY=sk-...        # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."
autoclip podcast.mp4 --style podcast --estimate     # see the price, nothing is sent
autoclip podcast.mp4 --style podcast --yes          # run it
```

Or paste the key in the web UI under **Settings**. It is saved only in `~/.autoclip-astra/settings.json` on your computer.

## What you get

```
autoclip_output/my-stream/
  clips/01_nobody-expected-this-ending.mp4   9:16, captions burned in
  clips/01_nobody-expected-this-ending.ass   the caption file, editable
  clips/01_thumb.jpg
  report.json      timestamps, scores, reasons, crop path, cost, token usage
  report.md        the same, readable
  timeline.svg     interest curve with the picked clips marked
```

This is the real timeline from the demo run (4 clips from 53 s of footage):

![Interest timeline](docs/media/timeline.svg)

And an excerpt of the real `report.md` from that run:

> **01. Wait for the end**, 00:43.4 to 00:53.4, score 92/100, 1080x1920
> - Volume jumps 14 dB above the video's normal level around 00:49.5.
> - Heavy on-screen movement: the action is happening, not a menu or a pause.
> - 2 sharp audio hit(s): crash, shot or slam energy.
> - Peak lands 6 s in: enough setup, payoff before viewers swipe.

In Astra mode the reasons come from the model itself and describe what it saw and heard, with times.

### The crop follows the action

Landscape sources are cropped to 9:16 around the action: motion centroids from the local pass (or focus points from Astra), smoothed like a camera operator would move (dead zone, eased pans, capped speed). `--zoom` punches in further on vertical sources. Real frames from the demo with `--zoom 1.5`. Top row: source frame with the crop window. Bottom row: the clip.

![Crop tracking](docs/media/crop-tracking.jpg)

### Word-timed captions

Captions are generated from a local [faster-whisper](https://github.com/SYSTRAN/faster-whisper) transcript, or from Astra's speech lines when whisper is not installed. They are rendered with libass and burned in, one word highlighted at a time, placed above the platform UI. Styles: `gaming` (big, upper case), `podcast` (sentence case on a box), `vlog`.

![Caption styles](docs/media/caption-styles.jpg)

<sub>Caption style preview rendered by the tool on a frame from the demo clip. The demo footage has no speech, so the lines here are sample text.</sub>

## How it works

1. **Probe and listen locally (always, free).** ffmpeg decodes audio at 16 kHz and small grayscale frames at 4 fps. numpy computes, on a 0.25 s grid: loudness above a rolling baseline (excitement), spectral-flux onsets (impacts), 3.5-7 Hz voiced-band modulation (laughter-like bursts), frame difference (motion), hard cuts, and where in the frame the motion is.
2. **Transcribe (optional).** faster-whisper with word timestamps and VAD, decoded through the same ffmpeg (GPU if available, else CPU).
3. **Pick moments.**
   - *Offline:* style-weighted interest curve, peaks, candidate windows that put the peak about a third of the way in, boundaries snapped to cuts, silences and sentence ends, then a non-overlapping greedy pick.
   - *Astra:* the video is cut into small upload copies (960 px, 15 fps, mono AAC), uploaded with the Files API (`purpose="user_data"`), and sent to `gpt-6.3-astra` through the Responses API with the `video_read` tool on server execution and an `input_video_reference` per segment. The prompt asks Astra to scan at about 1 fps and re-read only promising spans, and to answer in a strict JSON schema (structured outputs): times, score, hook title, reasons, focus points for the crop, and speech lines. Uploads are deleted after the run.
4. **Cut.** One ffmpeg pass per clip from the original file: accurate seek, an animated crop (piecewise-linear expression, no frame piping), Lanczos scale to 1080x1920, 1440x2560 or 2160x3840 depending on the source, ASS captions, H.264 at CRF/CQ 17 (NVENC when it works, libx264 otherwise), AAC 256k, faststart.
5. **Report.** JSON, Markdown, SVG timeline, thumbnails.

Request shape and pricing follow OpenAI's documentation:
- Video understanding guide (`video_read`, `input_video_reference`, Files API `user_data`, token accounting): https://developers.openai.com/api/docs/guides/tools-video-understanding
- GPT-6.3 Astra model page (context, limits, prices): https://developers.openai.com/api/docs/models/gpt-6.3-astra
- Latest model guide (native audio and video input): https://developers.openai.com/api/docs/guides/latest-model

### Cost control for long videos

Astra decides how many frames it reads, so AutoClip shows a **range** before anything is sent and refuses to run without `--yes` (CLI) or a confirm click (UI). `--max-cost 5` refuses any run whose expected cost is above $5.

- **Chunking:** in `full` mode the video is split into chunks of about 7.6 minutes, so each request stays under the 272K-token line where the long-context rate (2x input) starts.
- **Focus mode:** for videos over 20 minutes (`--strategy auto`), the free local pass first flags candidate windows. Only those windows (padded by 8 s) go to Astra, packed into as few requests as fit. A 4-hour stream costs about the same as a 15-minute one.
- **Actual usage** (input/output tokens and dollars) is written to the report after every run.

Estimates at `--effort medium`, standard rate ($8 input / $40 output per 1M tokens). The token maths uses the guide's figures: about 404 tokens per 768x432 frame and about 20 tokens per second of audio.

| Video length | Strategy | Requests | Expected | Range |
|---|---|:---:|---:|---|
| 10 min | full | 2 | **$3.55** | $2.06 to $15.04 |
| 30 min | focus (auto) | 3 | **$5.33** | $3.09 to $21.53 |
| 1 hour | focus (auto) | 3 | **$5.33** | $3.09 to $21.53 |
| 1 hour | full (`--strategy full`) | 8 | $19.37 | $10.41 to $85.92 |
| 4 hours | focus (auto) | 3 | **$5.33** | $3.09 to $21.53 |
| any | offline | 0 | **$0** | |

The high end assumes Astra re-reads a lot at 2 fps. Use `--effort low` and fewer clips to cut both output and reading.

## CLI reference

```
autoclip INPUT [--clips 5] [--length 30-60] [--style gaming|podcast|vlog]
               [--mode auto|astra|offline] [--yes] [--estimate] [--max-cost USD]
               [--strategy auto|full|focus] [--effort low|medium|high|xhigh|max]
               [--no-captions] [--hook-overlay] [--no-whisper] [--whisper-model small] [--lang en]
               [--zoom 1.0] [--encoder auto|nvenc|x264] [--quality 17] [--out autoclip_output]
autoclip ui [--port 8790] [--host 127.0.0.1] [--out autoclip_output] [--no-browser]
```

`--mode auto` uses Astra when a key is available and offline mode otherwise. The badge in the UI and the first line of CLI output always say which mode ran.

## FAQ

**Does it work without an OpenAI key?**
Yes. Offline mode is a full pipeline: local audio and motion analysis, optional local transcript, smart boundaries, crop, captions, report. It's clearly labelled as offline in the CLI, the UI and the report.

**What does Astra mode add?**
It understands the scene. Offline mode knows something loud and fast happened at 00:49. Astra knows the truck flipped over the rider. That gives better picks, real hook titles, real reasons, and focus points for the crop.

**Is my video uploaded?**
Offline: never. Astra: a small proxy of the parts being analysed goes to OpenAI through your own key and is deleted from your OpenAI storage when the run ends. The original never leaves your machine.

**How good is the quality?**
One encode from your original file at CRF/CQ 17, with no proxy in between. The output size follows the crop height: vertical 4K or 8K landscape gives 2160x3840, 1440p vertical or 5K landscape gives 1440x2560, 4K landscape keeps its native 1216x2160, and anything smaller becomes 1080x1920.

**My GPU has no NVENC.** It falls back to libx264 automatically. Force either with `--encoder`.

**Captions are missing.** Install faster-whisper (`pip install "autoclip-astra[whisper]"`), or use Astra mode. Footage with no speech gets no captions, which is correct.

**Can I edit the clips afterwards?** Yes. Every clip ships with its `.ass` caption file, and `report.json` has the exact source times and the crop path.

**Why not just send the whole video in one request?** Above 272K input tokens the whole request is billed at the long-context rate. Chunking and focus mode keep you on the cheaper rate.

## Development

```bash
git clone https://github.com/vynoriq/autoclip-astra && cd autoclip-astra
python -m venv .venv && . .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e ".[dev,whisper]"
pytest
```

The tests generate a synthetic video with ffmpeg (a still box, then a box racing on the right with a burst of noise) and check that the offline pass finds the burst, that the crop moves to the right side, that clips are 9:16 and decode cleanly, and that the Astra request matches the documented shape using a mocked client (no network, no key).

## Topics

`gpt-6.3-astra` `openai` `video-ai` `auto-clipper` `shorts` `reels` `tiktok` `opusclip-alternative` `youtube-shorts` `highlights` `video-editing` `ffmpeg` `captions` `whisper` `gameplay` `podcast` `content-creation` `python`

## License

MIT, (c) 2026 Vynoriq. Questions: support@vynoriq.com

GPT-6.3 Astra and OpenAI are trademarks of OpenAI. This project is independent and not affiliated with OpenAI.

## More from Vynoriq

🌐 **Visit [vynoriq.com](https://vynoriq.com)** for more free tools and software, all free to start and with no sign-up:

- **[Free browser tools](https://vynoriq.com/tools/)**: PDF, images, video, Urdu, construction calculators. Everything runs in your browser and nothing is uploaded.
- **[Toolbox](https://vynoriq.com/tools/all/)**: hundreds of small tools in one place.
- **[Windows software](https://vynoriq.com/software/)**: Planner Pro, Commercial, DocControl, ShowMe, Dub, Enhance and more.
