"""Unit tests for the pure parts of the kit. Run: python3 -m unittest"""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from mdk import ai84, cost, dialogue, ffmpeg, http, review, storyboard, timing, validate, yamlish
from mdk.bible import Bible, BibleError

ROOT = Path(__file__).resolve().parent.parent
FIX = Path(__file__).resolve().parent / "fixtures"
EXAMPLE = ROOT / "examples" / "the-last-light"


def fixture(name):
    return json.loads((FIX / name).read_text())


VIDEO_MODELS = fixture("video_models.json")["data"]
IMAGE_MODELS = fixture("image_models.json")["data"]


class YamlishTests(unittest.TestCase):
    def test_nested_lists_blocks_and_comments(self):
        text = """
# comment
series:
  title: "A # not a comment"   # trailing comment
  format:
    aspect_ratio: "9:16"
    max_seconds: 59
desc: >
  folded line one
  folded line two
lit: |
  keep
  lines
items: [a, "b, c", 3]
empty: {}
cast:
  - id: hero
    eras:
      - id: young
        ref: refs/hero-young.png
  - id: crew
plain:
  - one
  - 2.5
  - true
"""
        d = yamlish.loads(text)
        self.assertEqual(d["series"]["title"], "A # not a comment")
        self.assertEqual(d["series"]["format"], {"aspect_ratio": "9:16", "max_seconds": 59})
        self.assertEqual(d["desc"], "folded line one folded line two")
        self.assertEqual(d["lit"], "keep\nlines")
        self.assertEqual(d["items"], ["a", "b, c", 3])
        self.assertEqual(d["empty"], {})
        self.assertEqual(d["cast"][0]["eras"][0]["ref"], "refs/hero-young.png")
        self.assertEqual(d["cast"][1], {"id": "crew"})
        self.assertEqual(d["plain"], ["one", 2.5, True])

    def test_round_trip(self):
        data = {"a": "9:16", "b": ["x: y", "plain words"], "c": [{"id": "h", "n": 1}], "d": {}, "e": "true"}
        self.assertEqual(yamlish.loads(yamlish.dumps(data)), data)

    def test_tabs_rejected(self):
        with self.assertRaises(yamlish.YamlError):
            yamlish.loads("a:\n\tb: 1\n")


class BibleTests(unittest.TestCase):
    def test_template_and_example_load(self):
        for folder, text in [(ROOT, (ROOT / "templates" / "show-bible.yaml").read_text()),
                             (EXAMPLE, (EXAMPLE / "show-bible.yaml").read_text())]:
            b = Bible.from_text(text, folder)
            self.assertTrue(b.title)
            self.assertEqual(b.format["aspect_ratio"], "9:16")
            self.assertEqual(b.production["video_model"], "google/veo-3.1-lite")

    def test_validation_errors(self):
        bad = 'series:\n  title: ""\ncharacters:\n  - id: a\n  - id: a\n    description: x\n'
        with self.assertRaises(BibleError) as ctx:
            Bible.from_text(bad, ROOT)
        msg = str(ctx.exception)
        self.assertIn("series.title", msg)
        self.assertIn("duplicate character id", msg)
        self.assertIn("needs a description", msg)

    def test_refs_negatives_and_prompts(self):
        b = Bible.load(EXAMPLE)
        self.assertEqual(b.ref_path("moss", "old"), EXAMPLE / "refs/moss-old.png")
        self.assertEqual(b.ref_path("moss", None), EXAMPLE / "refs/moss-young.png")  # first era by default
        with self.assertRaises(BibleError):
            b.era("moss", "astronaut")
        negs = b.negatives("image")
        self.assertTrue(any("no humans" in n for n in negs))
        self.assertFalse(any(r in negs for r in b.rules("image")), "rules must not be duplicated as negatives")
        shot = {"visual": "a hedgehog with a key", "location": "shore", "characters": [{"id": "moss", "era": "young"}]}
        still = b.still_prompt(shot)
        self.assertIn("yellow oilskin raincoat", still)
        self.assertIn("night storm", still)
        motion = b.motion_prompt(shot)
        self.assertIn("mouths stay closed", motion)
        self.assertIn("no humans", motion)  # negatives repeated in the video prompt on purpose

    def test_character_rules_stay_out_of_empty_shots(self):
        # Regression (paid E2E 2026-10-20): "Moss is tiny next to everything: the brass lens..."
        # leaked into the empty storm-wave shot and the image model invented an animal there.
        b = Bible.load(EXAMPLE)
        empty = {"visual": "a wave breaks on rocks", "location": "shore", "characters": []}
        with_moss = {"visual": "Moss at the lens", "location": "lamp_room", "characters": [{"id": "moss", "era": "young"}]}
        moss_rule = next(r for r in b.rules("image") if "Moss" in r)
        self.assertNotIn(moss_rule, b.rules("image", empty))
        self.assertIn(moss_rule, b.rules("image", with_moss))
        self.assertIn("Every prop a character touches is in the still; the video model will not add it later.",
                      b.rules("image", empty))  # rules naming nobody still apply
        self.assertNotIn(moss_rule, b.still_prompt(empty))
        self.assertIn("No characters in this shot", b.still_prompt(empty))
        self.assertIn("No characters in this shot", b.motion_prompt(empty))
        self.assertNotIn("Moss stays upright", b.motion_prompt(empty))
        self.assertIn("The only characters in this shot: Moss.", b.still_prompt(with_moss))

    def test_review_checklist_checks_the_cast(self):
        # Regression (paid E2E): the reviewer passed an empty shot with an invented animal in it.
        b = Bible.load(EXAMPLE)
        empty = b.review_checklist({"visual": "waves", "characters": []})
        self.assertTrue(empty[0].startswith("There are no characters at all"))
        self.assertFalse(any("Moss" in c for c in empty))
        cast = b.review_checklist({"visual": "x", "characters": [{"id": "moss", "era": "young"}]})
        self.assertIn("The only characters visible are: Moss. Any extra animal, creature or person is a fail.", cast)
        # Calibrated intent check: details like gaze or expression must not fail a still.
        self.assertTrue(any("small differences in pose, gaze, expression" in c for c in cast))
        self.assertIn("Checklist:\n1. There are no characters at all",
                      review.prompt(b, {"visual": "waves", "characters": []}))

    def test_learned_rules_file_is_merged(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "show-bible.yaml").write_text((EXAMPLE / "show-bible.yaml").read_text())
            b = Bible.load(tmp)
            b.add_rule("image", "Hard hats stay on.")
            b.add_rule("image", "Hard hats stay on.")  # no duplicates
            again = Bible.load(tmp)
            self.assertEqual(again.rules("image").count("Hard hats stay on."), 1)
            self.assertIn("Does not show: no humans, no people, no human faces, no human hands; every character is an animal",
                          again.review_checklist())
            self.assertIn("Hard hats stay on.", again.review_checklist())
            with self.assertRaises(BibleError):
                b.add_rule("music", "x")


class TimingTests(unittest.TestCase):
    LINES = ["[low] One two.", "[warm] Three four five."]

    def test_tags_and_words(self):
        self.assertEqual(timing.strip_tags("[low] Hello... [quietly] there."), "Hello... there.")
        self.assertEqual(timing.spoken_words("[a] one [b] two three"), 3)
        self.assertEqual(timing.estimate_seconds(["one two three four five six"], words_per_second=2), 3.0)

    def test_join_offsets(self):
        text, offsets = timing.join_narration(self.LINES)
        self.assertEqual(text, "[low] One two. [warm] Three four five.")
        self.assertEqual(offsets, [0, 15])
        self.assertEqual(text[offsets[1]:offsets[1] + 6], "[warm]")

    def test_alignment_split(self):
        text, offsets = timing.join_narration(self.LINES)
        n = len(text)
        starts = [i * 0.1 for i in range(n)]
        ends = [s + 0.1 for s in starts]
        # Put a pause between the lines: everything in line 2 starts 1s later.
        starts = [s + (1.0 if i >= offsets[1] else 0) for i, s in enumerate(starts)]
        ends = [e + (1.0 if i >= offsets[1] else 0) for i, e in enumerate(ends)]
        total = ends[-1] + 0.2
        durs = timing.blocks_from_alignment(
            {"characters": list(text), "character_start_times_seconds": starts,
             "character_end_times_seconds": ends}, self.LINES, total)
        # cut = midpoint of end of '.' (index 13) and start of '[' (index 15)
        cut = (ends[13] + starts[15]) / 2
        self.assertAlmostEqual(durs[0], round(cut, 3), places=3)
        self.assertAlmostEqual(sum(durs), total, places=2)

    def test_alignment_mismatch_returns_none(self):
        self.assertIsNone(timing.blocks_from_alignment({"characters": ["x"]}, self.LINES, 5.0))

    def test_silencedetect_parse_and_snap(self):
        stderr = ("[silencedetect @ 0x1] silence_start: 2.9\n"
                  "[silencedetect @ 0x1] silence_end: 3.3 | silence_duration: 0.4\n"
                  "[silencedetect @ 0x1] silence_start: 9.95\n"
                  "[silencedetect @ 0x1] silence_end: 10.2 | silence_duration: 0.25\n")
        sil = timing.parse_silencedetect(stderr)
        self.assertEqual(sil, [(2.9, 3.3), (9.95, 10.2)])
        lines = ["one two three four", "five six seven eight", "nine ten eleven twelve"]
        durs = timing.blocks_from_silences(sil, lines, 12.0)
        # expected cuts at 4.0 and 8.0; first snaps to 3.1, second has no silence within
        # tolerance of 8.0 other than 10.075 (2.075 away), which is inside 2.5s
        self.assertEqual(durs, [3.1, 6.975, 1.925])
        self.assertAlmostEqual(sum(durs), 12.0, places=3)

    def test_choose_clip_duration(self):
        veo = [4, 6, 8]
        self.assertEqual(timing.choose_clip_duration(3.0, veo), 4)
        self.assertEqual(timing.choose_clip_duration(4.9, veo), 4)    # 4 x 1.25 = 5.0 covers it
        self.assertEqual(timing.choose_clip_duration(5.1, veo), 6)
        self.assertEqual(timing.choose_clip_duration(12.0, veo), 8)   # longest, slowed in assembly
        self.assertEqual(timing.choose_clip_duration(5.1, veo, max_slowdown=1.0), 6)

    def test_fit_factor(self):
        self.assertEqual(timing.fit_factor(4.0, 6.0), 1.0)       # trim, never speed up
        self.assertEqual(timing.fit_factor(5.0, 4.0), 1.25)
        with self.assertRaises(ValueError):
            timing.fit_factor(5.0, 0)

    def test_captions_and_srt(self):
        cues = timing.caption_chunks(["[low] one two three four five six", "[up] seven"], [6.0, 2.0], max_words=4)
        self.assertEqual(cues, [(0.0, 4.0, "one two three four"), (4.0, 6.0, "five six"), (6.0, 8.0, "seven")])
        srt = timing.to_srt(cues[:1])
        self.assertEqual(srt, "1\n00:00:00,000 --> 00:00:04,000\none two three four\n\n")

    def test_pronunciations(self):
        self.assertEqual(timing.apply_pronunciations("Nguyen and Nguyens", {"Nguyen": "Win"}),
                         "Win and Nguyens")


class FfmpegTests(unittest.TestCase):
    def test_segment_command(self):
        cmd = ffmpeg.segment_cmd(Path("in.mp4"), Path("out.mp4"), 5.0, 1.25, 1080, 1920)
        vf = cmd[cmd.index("-filter:v") + 1]
        self.assertTrue(vf.startswith("setpts=1.25000*PTS,trim=duration=5.000,setpts=PTS-STARTPTS,"))
        self.assertIn("scale=1080:1920:force_original_aspect_ratio=increase", vf)
        self.assertIn("crop=1080:1920", vf)
        self.assertNotIn("pad=", vf)  # black bars on off-aspect clips
        self.assertIn("-an", cmd)

    def test_mux_soft_burn_none(self):
        soft = ffmpeg.mux_cmd(Path("v.mp4"), Path("a.mp3"), Path("o.mp4"), 30.0, Path("o.srt"), "soft")
        self.assertIn("mov_text", soft)
        self.assertEqual(soft[soft.index("-c:v") + 1], "copy")
        self.assertIn(ffmpeg.LOUDNESS, soft[soft.index("-af") + 1])
        self.assertEqual(soft[soft.index("-t") + 1], "30.000")
        burn = ffmpeg.mux_cmd(Path("v.mp4"), Path("a.mp3"), Path("o.mp4"), 30.0, Path("o.srt"), "burn")
        self.assertTrue(burn[burn.index("-vf") + 1].startswith("subtitles='o.srt'"))
        self.assertEqual(burn[burn.index("-c:v") + 1], "libx264")
        none = ffmpeg.mux_cmd(Path("v.mp4"), Path("a.mp3"), Path("o.mp4"), 30.0, None, "none")
        self.assertNotIn("mov_text", none)
        self.assertEqual(none.count("-i"), 2)

    def test_two_pass_loudness(self):
        # Regression (paid E2E): single-pass loudnorm left real speech at -15.6 LUFS, not -14.
        stderr = """[Parsed_loudnorm_0 @ 0x1]
{
	"input_i" : "-24.31",
	"input_tp" : "-6.02",
	"input_lra" : "5.10",
	"input_thresh" : "-34.60",
	"output_i" : "-14.50",
	"target_offset" : "0.40"
}"""
        m = ffmpeg.parse_loudness(stderr)
        self.assertEqual(m["input_i"], "-24.31")
        f = ffmpeg.loudness_filter(m)
        self.assertIn("measured_I=-24.31", f)
        self.assertIn("linear=true", f)
        self.assertIsNone(ffmpeg.parse_loudness("no json here"))
        self.assertEqual(ffmpeg.loudness_filter(None), ffmpeg.LOUDNESS)
        cmd = ffmpeg.mux_cmd(Path("v.mp4"), Path("a.mp3"), Path("o.mp4"), 30.0, None, "none", measured=m)
        self.assertEqual(cmd[cmd.index("-af") + 1], f)
        self.assertEqual(cmd[cmd.index("-ac") + 1], "2")
        self.assertIn(":print_format=json", ffmpeg.loudness_measure_cmd(Path("a.mp3"))[6])

    def test_concat_list_escapes_quotes(self):
        text = ffmpeg.concat_list_text([Path("/tmp/it's.mp4")])
        self.assertEqual(text, "file '/tmp/it'\\''s.mp4'\n")


class ValidateTests(unittest.TestCase):
    def test_video_params(self):
        veo = validate.find_model(VIDEO_MODELS, "google/veo-3.1-lite")
        validate.validate_video(veo, duration=6, resolution="720p", aspect_ratio="9:16")
        with self.assertRaises(validate.ParamError) as ctx:
            validate.validate_video(veo, duration=5, resolution="480p", aspect_ratio="1:1")
        msg = str(ctx.exception)
        self.assertIn("duration 5s", msg)
        self.assertIn("resolution 480p", msg)
        self.assertIn("aspect ratio 1:1", msg)
        hailuo = validate.find_model(VIDEO_MODELS, "minimax/hailuo-2.3")
        with self.assertRaises(validate.ParamError):
            validate.validate_video(hailuo, duration=6, resolution="1080p", aspect_ratio="9:16")
        aleph = validate.find_model(VIDEO_MODELS, "runway/aleph-2")
        with self.assertRaises(validate.ParamError):
            validate.video_durations(aleph)
        with self.assertRaises(validate.ParamError):
            validate.find_model(VIDEO_MODELS, "nope/not-a-model")

    def test_image_params(self):
        gem = validate.find_model(IMAGE_MODELS, "google/gemini-2.5-flash-image")
        validate.validate_image(gem, aspect_ratio="9:16", n_refs=2)
        mini = validate.find_model(IMAGE_MODELS, "openai/gpt-5-image-mini")
        with self.assertRaises(validate.ParamError):
            validate.validate_image(mini, aspect_ratio="9:16", n_refs=0)
        recraft = validate.find_model(IMAGE_MODELS, "recraft/recraft-v4.1-flash")
        with self.assertRaises(validate.ParamError):
            validate.validate_image(recraft, aspect_ratio="9:16", n_refs=1)


class CostTests(unittest.TestCase):
    def skus(self, mid):
        return validate.find_model(VIDEO_MODELS, mid)["pricing_skus"]

    def test_usd_per_second(self):
        usd, basis = cost.video_clip_cost(self.skus("google/veo-3.1-lite"), 6, "720p")
        self.assertAlmostEqual(usd, 0.18)
        self.assertIn("without_audio_720p", basis)

    def test_cents_per_second_plus_image_input(self):
        usd, basis = cost.video_clip_cost(self.skus("x-ai/grok-imagine-video-1.5-lite"), 6, "720p")
        self.assertAlmostEqual(usd, 0.18 + 0.01)
        self.assertIn("cents", basis)

    def test_token_priced_and_image_to_video_keys(self):
        usd, basis = cost.video_clip_cost(self.skus("bytedance/seedance-2.0-mini"), 5, "720p")
        self.assertAlmostEqual(usd, round(0.0000035 * 720 * 1280 * 24 * 5 / 1024, 4))
        self.assertIn("approx", basis)
        usd, basis = cost.video_clip_cost(self.skus("kwaivgi/kling-v3.0-std"), 5, "720p")
        self.assertTrue(basis.startswith("image_to_video_duration_seconds_720p"))

    def test_minimum_and_unknown(self):
        usd, _ = cost.video_clip_cost({"cents_per_second_output": "28", "minimum_cents_per_generation": "56"}, 1, "720p")
        self.assertAlmostEqual(usd, 0.56)
        usd, basis = cost.video_clip_cost({"something_new": "1"}, 6, "720p")
        self.assertIsNone(usd)
        self.assertIn("unknown", basis)

    def test_image_cost(self):
        eps = fixture("image_endpoints_gemini25.json")["endpoints"]
        usd, _ = cost.image_cost(eps, n_refs=2)
        self.assertAlmostEqual(usd, round(3e-05 * 1290 + 3e-07 * 258 * 2, 4))
        usd, _ = cost.image_cost([{"provider_slug": "x", "pricing": [
            {"billable": "output_image", "unit": "image", "cost_usd": 0.05}]}])
        self.assertEqual(usd, 0.05)
        self.assertEqual(cost.image_cost([])[0], None)

    def test_text_voice_and_total(self):
        self.assertEqual(cost.text_cost({"prompt": "0.000001", "completion": "0.000002"}, 1000, 500)[0], 0.002)
        self.assertIsNone(cost.text_cost({"prompt": "-1", "completion": "-1"}, 1, 1)[0])
        self.assertEqual(cost.voice_cost(1000, 0.3)[0], 0.3)
        est = cost.Estimate()
        est.add("a", "x", 1.0, "")
        est.add("b", "y", None, "")
        self.assertEqual(est.known_total, 1.0)
        self.assertTrue(est.has_unknown)
        self.assertIn("unknown items", est.render())


class StoryboardTests(unittest.TestCase):
    def setUp(self):
        self.bible = Bible.load(EXAMPLE)

    def test_structured_example(self):
        board = storyboard.normalise(storyboard.parse_structured(
            (EXAMPLE / "episodes/E01/script.md").read_text(), "E01"))
        self.assertEqual(len(board["shots"]), 6)
        self.assertEqual(board["title"], 'E01 - "The Night the Light Went Out"')
        self.assertEqual(board["shots"][0]["characters"], [{"id": "moss", "era": "old"}])
        self.assertEqual(board["shots"][3]["characters"], [])
        self.assertEqual(storyboard.validate(board, self.bible), [])
        self.assertLess(timing.estimate_seconds([s["narration"] for s in board["shots"]]), 59)

    def test_prose_is_not_structured(self):
        self.assertIsNone(storyboard.parse_structured("# E01\n\nOnce upon a time a hedgehog climbed a lighthouse.", "E01"))

    def test_validation_catches_problems(self):
        board = {"shots": [
            {"id": "01", "visual": "x", "narration": "[low] He had 3 dogs.", "characters": [{"id": "ghost"}]},
            {"id": "01", "visual": "", "narration": "[this tag is far too long to be a real audio tag] ok",
             "characters": [{"id": "moss", "era": "astronaut"}], "location": "moon"},
        ]}
        problems = "\n".join(storyboard.validate(board, self.bible))
        for needle in ("not unique", "spell out numbers", "unknown character 'ghost'", "no visual",
                       "odd audio tag", "no era 'astronaut'", "unknown location 'moon'"):
            self.assertIn(needle, problems)

    def test_too_long_is_caught(self):
        board = {"shots": [{"id": "01", "visual": "x", "narration": " ".join(["word"] * 200), "characters": []}]}
        self.assertTrue(any("over the 59s cap" in p for p in storyboard.validate(board, self.bible)))


class ReviewTests(unittest.TestCase):
    def test_code_decides(self):
        ok, issues = review.decide({"checks": [{"n": 1, "result": "pass"}, {"n": 2, "result": "PASS"}]}, 2)
        self.assertTrue(ok)
        self.assertEqual(issues, [])
        ok, issues = review.decide({"checks": [{"n": 1, "result": "pass"},
                                               {"n": 2, "result": "fail", "evidence": "human hand"}]}, 2)
        self.assertFalse(ok)
        self.assertEqual(issues, ["check 2: human hand"])
        ok, issues = review.decide({"checks": [{"n": 1, "result": "pass"}], "overall": "looks great"}, 3)
        self.assertFalse(ok, "skipped checks must fail, whatever the model says overall")


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.series = Path(self.tmp.name) / "show"
        (self.series / "episodes/E01/stills").mkdir(parents=True)
        (self.series / "show-bible.yaml").write_text((EXAMPLE / "show-bible.yaml").read_text())
        board = storyboard.normalise(storyboard.parse_structured(
            (EXAMPLE / "episodes/E01/script.md").read_text(), "E01"))
        (self.series / "episodes/E01/storyboard.json").write_text(storyboard.dumps(board))
        for s in board["shots"]:
            (self.series / f"episodes/E01/stills/{s['id']}.png").write_bytes(b"png")

    def tearDown(self):
        from mdk import spend
        spend.LEDGER = None
        self.tmp.cleanup()

    def test_reject_fresh_and_note(self):
        from mdk.pipeline import Episode, Halt
        ep = Episode(self.series, "E01")
        with self.assertRaises(Halt):
            ep.step_reject("2", None)
        ep.step_reject("2", "make the key bigger")
        self.assertEqual(ep.board()["shots"][1]["fix_note"], "make the key bigger")
        ep.step_reject("3", None, fresh=True)
        board = json.loads((self.series / "episodes/E01/storyboard.json").read_text())
        self.assertNotIn("fix_note", board["shots"][2])
        self.assertFalse((self.series / "episodes/E01/stills/03.png").exists())
        self.assertEqual(len(list((self.series / "episodes/E01/stills/_rejected").iterdir())), 2)

    def test_review_reruns_when_checklist_changes(self):
        # Regression (paid E2E): a still failed under an old rule set and was never re-checked
        # after the rules changed, because only the still's mtime was compared.
        from mdk import openrouter
        from mdk.pipeline import Episode
        ep = Episode(self.series, "E01", yes=True)
        calls = []

        def fake_chat(model, system, user, images=None, **kw):
            calls.append(1)
            n = user.count("\n", user.index("Checklist:"), user.index("For EVERY")) - 2
            return json.dumps({"checks": [{"n": i, "result": "pass"} for i in range(1, n + 1)]})
        with mock.patch.object(openrouter, "chat", side_effect=fake_chat), \
                mock.patch.object(openrouter, "text_pricing", return_value={"prompt": "0", "completion": "0"}), \
                mock.patch.object(ep.backend, "image_estimate", return_value=(0.0, "")), \
                mock.patch.object(ep, "refs_for", return_value=[]), \
                mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": "test"}), redirect_stdout(io.StringIO()):
            ep.step_review()
            self.assertEqual(len(calls), 6)
            report = json.loads(ep.review_path.read_text())
            self.assertTrue(all(r["pass"] for r in report.values()), report)
            ep.step_review()
            self.assertEqual(len(calls), 6, "nothing changed, so nothing is re-reviewed")
            ep.bible.add_rule("image", "The sea is always dark green.")
            ep.bible = Bible.load(self.series)
            ep.step_review()
            self.assertEqual(len(calls), 12, "a new rule must trigger a re-review of every still")


class SpendTests(unittest.TestCase):
    def tearDown(self):
        from mdk import spend
        spend.LEDGER = None

    def test_ledger_and_guard(self):
        from mdk import spend
        from mdk.pipeline import Episode, Halt
        with tempfile.TemporaryDirectory() as tmp:
            series = Path(tmp) / "show"
            series.mkdir()
            (series / "show-bible.yaml").write_text((EXAMPLE / "show-bible.yaml").read_text())
            ep = Episode(series, "E01", max_spend=1.0)
            self.assertEqual(spend.LEDGER, ep.dir / "spend.jsonl")
            self.assertIsNone(spend.usage_cost({"usage": {"prompt_tokens": 3}}))
            spend.record("openrouter", "image", "m", spend.usage_cost({"usage": {"cost": 0.4}}), estimated=False)
            spend.record("elevenlabs", "voice", "v", 0.3, estimated=True)
            spend.record("openrouter", "text", "m", None, estimated=False)
            self.assertAlmostEqual(spend.total(), 0.7)
            self.assertEqual(spend.summary(), {"openrouter": 0.4, "elevenlabs (estimated)": 0.3})
            ep.guard(0.3, "fits exactly")
            with self.assertRaises(Halt):
                ep.guard(0.31, "one cent over")
            Episode(series, "E01").guard(100.0, "no cap set")


class Ai84Tests(unittest.TestCase):
    VOICE = {"voice_id": "v1", "model_id": "eleven_v3", "stability": 0.5, "similarity_boost": 0.75,
             "use_speaker_boost": True}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "vo" / "narration.mp3"
        self.calls = []
        self.job = {"status": "done", "task_id": "task-1", "transcriptUrl": "https://cdn.test/a.srt"}
        for p in (mock.patch.dict("os.environ", {"AI84_API_KEY": "k"}), mock.patch("time.sleep"),
                  mock.patch.object(http, "request", side_effect=self.fake), redirect_stdout(io.StringIO())):
            p.__enter__()
            self.addCleanup(p.__exit__, None, None, None)

    def fake(self, method, url, **kw):
        self.calls.append((method, url, kw))
        if url.endswith("/v2/text-to-speech/async"):
            return {"job_id": "job-1", "task_id": "task-1", "credit_cost": 9}
        if "/async/job-1" in url:
            if self.job is None:
                raise http.HttpError(404, "Job not found", url)
            return {"job": self.job}
        return b"MP3" if url.endswith("/v1/task/task-1/audio") else b"1\n00:00:00,000 --> 00:00:01,000\nHi there\n"

    def paid(self):
        return [c for c in self.calls if c[2]["paid"]]

    def test_request_download_and_key_handling(self):
        srt = ai84.synthesize("Hi there", self.VOICE, self.out, 0.0)
        self.assertIn("Hi there", srt)
        self.assertEqual(self.out.read_bytes(), b"MP3")
        self.assertTrue(self.out.with_suffix(".srt").is_file())
        (_, _, create), = self.paid()
        self.assertEqual(create["retries"], 0, "a failed create may already be charged")
        self.assertEqual(create["body"]["voice_settings"],
                         {"stability": 0.5, "similarity": 0.75, "speaker_boost": True})
        for _, url, kw in self.calls:
            self.assertTrue(url.startswith(ai84.BASE + "/"), "the key only goes to AI84")
        self.assertFalse(self.out.with_suffix(".ai84-job.json").exists())

    def test_interrupted_job_is_resumed_not_paid_twice(self):
        self.job = {"status": "processing"}
        with mock.patch.object(ai84, "WAIT_SECONDS", 0), self.assertRaises(ai84.Ai84Error):
            ai84.synthesize("Hi there", self.VOICE, self.out, 0.0)
        self.job = {"status": "done", "task_id": "task-1", "transcriptUrl": None}
        self.assertIsNone(ai84.synthesize("Hi there", self.VOICE, self.out, 0.0))
        self.assertEqual(len(self.paid()), 1)
        ai84.synthesize("Different words", self.VOICE, self.out, 0.0)
        self.assertEqual(len(self.paid()), 2)

    def test_job_that_is_gone_is_forgotten(self):
        self.job = None
        with self.assertRaisesRegex(ai84.Ai84Error, "no longer has this job"):
            ai84.synthesize("Hi there", self.VOICE, self.out, 0.0)
        self.assertFalse(self.out.with_suffix(".ai84-job.json").exists())

    def test_job_without_a_task_downloads_the_signed_link_without_the_key(self):
        job = {"audioUrl": "https://cdn.test/a.mp3"}
        self.assertTrue(ai84._download(job, "audio"))
        self.assertNotIn("headers", self.calls[-1][2])
        with self.assertRaises(ai84.Ai84Error):
            ai84._download(job, "transcript")

    def test_dropped_connection_on_create_warns_about_the_charge(self):
        with mock.patch.object(http, "request", side_effect=TimeoutError("slow")), \
                self.assertRaisesRegex(ai84.Ai84Error, "may have been charged"):
            ai84.synthesize("Hi there", self.VOICE, self.out, 0.0)

    def test_speak_never_overwrites_its_own_srt_source(self):
        from contextlib import redirect_stderr
        from mdk.cli import main
        script = self.out.parent.parent / "s.srt"
        script.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n")
        with redirect_stderr(io.StringIO()):
            self.assertEqual(main(["speak", str(script), "--voice", "v1", "--yes", "--force"]), 2)
        self.assertEqual(self.calls, [])

    def test_estimate_reads_the_live_envelope_and_falls_back(self):
        with mock.patch.object(http, "request", return_value={"success": True, "data": {"cost": 1150}}):
            self.assertEqual(ai84.cost_usd(1000, "eleven_v4", 6.0)[0], 0.0069)
        with mock.patch.object(http, "request", side_effect=OSError):
            self.assertIn("guess", ai84.cost_usd(1000, "eleven_v4", 6.0)[1])

    def test_failed_job_is_forgotten(self):
        self.job = {"status": "failed", "errorMessage": "voice gone"}
        with self.assertRaisesRegex(ai84.Ai84Error, "voice gone"):
            ai84.synthesize("Hi there", self.VOICE, self.out, 0.0)
        self.assertFalse(self.out.with_suffix(".ai84-job.json").exists())

    def test_speak_command_needs_approval_and_dry_run_is_free(self):
        from contextlib import redirect_stderr
        from mdk.cli import main
        self.addCleanup(setattr, http, "_PAID_ALLOWED", True)
        script = self.out.parent.parent / "s.txt"
        script.write_text("Hi there")
        base = ["speak", str(script), "--voice", "v1"]
        with redirect_stderr(io.StringIO()), mock.patch("sys.stdin", io.StringIO()):
            self.assertEqual(main(base), 2)
            self.assertEqual(main(base + ["--dry-run"]), 0)
            self.assertEqual(self.paid(), [])
            self.assertEqual(main(base + ["--yes"]), 0)
            self.assertEqual(main(base + ["--yes"]), 2, "must not overwrite")
        self.assertEqual(len(self.paid()), 1)
        self.assertEqual(script.with_suffix(".mp3").read_bytes(), b"MP3")

    def test_episode_voice_uses_subtitles(self):
        from mdk import spend
        from mdk.pipeline import Episode
        self.addCleanup(setattr, spend, "LEDGER", None)
        series = self.out.parent.parent / "show"
        series.mkdir()
        text = (EXAMPLE / "show-bible.yaml").read_text()
        (series / "show-bible.yaml").write_text(text.replace("provider: elevenlabs", "provider: ai84")
                                                .replace("REPLACE_WITH_YOUR_ELEVENLABS_VOICE_ID", "v1"))
        ep = Episode(series, "E01", yes=True)
        ep._board = {"shots": [{"id": "01", "narration": "[soft] Hi"}, {"id": "02", "narration": "there"}]}
        with mock.patch.object(ffmpeg, "duration", return_value=1.0), \
                mock.patch.object(ffmpeg, "silences", return_value=""):
            ep.step_voice()
        self.assertEqual(ep.timings()["method"], "ai84-subtitles")
        self.assertAlmostEqual(sum(ep.timings()["durations"].values()), 1.0)
        self.assertEqual(list(spend.summary()), ["ai84 (estimated)"])

    def test_unknown_provider_is_rejected(self):
        text = (EXAMPLE / "show-bible.yaml").read_text().replace("provider: elevenlabs", "provider: ai48")
        with self.assertRaisesRegex(BibleError, "voice.provider"):
            Bible.from_text(text, EXAMPLE)


class DialogueTests(unittest.TestCase):
    LINES = ["The door opened. {mother} [angry] Where were you?", "{mother} Answer me! {ben} Nowhere.", "He lied."]

    def bible(self, provider="ai84"):
        text = (EXAMPLE / "show-bible.yaml").read_text().replace("provider: elevenlabs", f"provider: {provider}")
        b = Bible.from_text(text.replace("REPLACE_WITH_YOUR_ELEVENLABS_VOICE_ID", "narr"), EXAMPLE)
        b.data["characters"] += [{"id": "mother", "name": "Mama", "description": "d", "voice_id": "m1"},
                                 {"id": "ben", "description": "d", "voice_id": "b1"},
                                 {"id": "mute", "description": "d"}]
        return b

    def test_turns_join_across_lines(self):
        self.assertEqual(dialogue.turns(self.LINES), [
            ("narrator", "The door opened."), ("mother", "[angry] Where were you? Answer me!"),
            ("ben", "Nowhere."), ("narrator", "He lied.")])
        self.assertEqual(dialogue.turns(["{narrator} One.", "Two."]), [("narrator", "One. Two.")])

    def test_marks_never_reach_captions_or_counts(self):
        self.assertEqual(timing.strip_tags(self.LINES[1]), "Answer me! Nowhere.")
        self.assertEqual(timing.spoken_words("{ben} Hi there"), 2)
        self.assertEqual(timing.apply_pronunciations("{ben} ben", {"ben": "Behn"}), "{ben} Behn")

    def test_timing_from_the_gaps_between_turns(self):
        gaps = [(0.9, 1.1), (3.9, 4.1), (4.9, 5.1)]
        self.assertEqual(dialogue.turn_durations(gaps, 4, 7.0), [1.0, 3.0, 1.0, 2.0])
        self.assertEqual(dialogue.turn_durations(gaps + [(6.8, 7.0)], 4, 7.0), [1.0, 3.0, 1.0, 2.0], "tail silence")
        self.assertIsNone(dialogue.turn_durations(gaps, 3, 7.0))
        # Mother's one turn runs over lines 1 and 2 and is split at her pause at 3.0s.
        self.assertEqual(dialogue.line_durations(self.LINES, [1.0, 3.0, 1.0, 2.0], gaps + [(2.9, 3.1)]),
                         [3.0, 2.0, 2.0])

    def test_problems(self):
        self.assertEqual(dialogue.problems(self.LINES[0]), [])
        for bad in ("{ben Hi", "{} Hi", "{ben}", "{ben} [sad] {mother} Hi"):
            self.assertTrue(dialogue.problems(bad), bad)

    def test_request_body(self):
        body = ai84.dialogue_body(dialogue.turns(self.LINES), {"narrator": "n", "mother": "m", "ben": "b"},
                                  {"model_id": "eleven_v4", "similarity_boost": 0.7})
        self.assertEqual([(s["id"], s["voice_id"]) for s in body["speakers"]], [(1, "n"), (2, "m"), (3, "b")])
        self.assertEqual(body["speakers"][0]["voice_settings"], {"similarity": 0.7})
        self.assertEqual([x["speaker_id"] for x in body["inputs"]], [1, 2, 3, 1])
        with self.assertRaises(ai84.Ai84Error):
            ai84.dialogue_body([("a", "x")] * 101, {"a": "n"}, {})

    def test_storyboard_checks_and_marks_who_talks(self):
        def board(line, cast=()):
            return storyboard.normalise({"shots": [{"id": "1", "visual": "v", "narration": line, "characters": list(cast)}]})
        b = self.bible()
        good = board("{mother} Come in.", ["mother"])
        self.assertEqual(storyboard.validate(good, b), [])
        self.assertTrue(good["shots"][0]["speaks"])
        self.assertIn("Mama talks", b.motion_prompt(good["shots"][0]))
        self.assertFalse(board("{mother} Come in.")["shots"][0]["speaks"], "she is off screen")
        self.assertIn("no voice_id", storyboard.validate(board("{mute} Hi."), b)[0])
        self.assertIn("unknown speaker", storyboard.validate(board("{bob} Hi."), b)[0])
        self.assertIn("ai84", storyboard.validate(board("{mother} Hi."), self.bible("elevenlabs"))[0])
        self.assertIn("{mother}", storyboard.llm_prompts(b, "s", "E01")[1])

    def test_dropped_connection_reuses_the_same_uuid(self):
        sent, drop = [], [True]

        def fake(method, url, **kw):
            if method == "POST":
                sent.append(kw["body"]["client_task_uuid"])
                if drop.pop() if drop else False:
                    raise TimeoutError("slow")
                return {"task_id": "t", "credit_cost": 5}
            if "/text-to-dialogue/" in url:
                return {"task_id": "t", "status": "done"}
            return b"MP3" if url.endswith("/audio") else b"1\n00:00:00,000 --> 00:00:01,000\nHi\n"
        body = ai84.dialogue_body([("a", "Hi")], {"a": "v"}, {})
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ", {"AI84_API_KEY": "k"}), \
                mock.patch.object(http, "request", side_effect=fake):
            out = Path(tmp) / "a.mp3"
            with self.assertRaises(ai84.Ai84Error):
                ai84.synthesize_dialogue(body, out, 0.0)
            ai84.synthesize_dialogue(body, out, 0.0)
            self.assertEqual(out.read_bytes(), b"MP3")
            self.assertEqual(len(list(Path(tmp).glob("*.json"))), 0)
        self.assertEqual(len(sent), 2)
        self.assertEqual(len(set(sent)), 1)

    def test_episode_records_a_conversation(self):
        from mdk import spend
        from mdk.pipeline import Episode
        self.addCleanup(setattr, spend, "LEDGER", None)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "show-bible.yaml").write_text((EXAMPLE / "show-bible.yaml").read_text())
            ep = Episode(Path(tmp), "E01", yes=True)
            ep.bible = self.bible()
            ep._board = {"shots": [{"id": f"0{i}", "narration": x} for i, x in enumerate(self.LINES, 1)]}
            gaps = "".join(f"silence_start: {a}\nsilence_end: {a + 0.3} | x\n" for a in (0.85, 2.85, 3.85))

            ep.vo.parent.mkdir(parents=True)

            def record(body, out, usd):
                self.assertEqual(len(body["speakers"]), 3)
            before = ep.narration_hash()
            with mock.patch.object(ai84, "synthesize_dialogue", side_effect=record), \
                    mock.patch.object(ai84, "dialogue_cost_usd", return_value=(0.0, "")), \
                    mock.patch.object(ffmpeg, "duration", return_value=5.0), \
                    mock.patch.object(ffmpeg, "turn_gaps", return_value=gaps), \
                    mock.patch.object(ffmpeg, "silences", return_value=gaps.replace("0.85", "1.9", 1)), \
                    redirect_stdout(io.StringIO()):
                ep.step_voice()
            t = ep.timings()
            self.assertEqual(t["method"], "ai84-turns")
            self.assertEqual(list(t["durations"].values())[2], 1.0)
            self.assertAlmostEqual(sum(t["durations"].values()), 5.0)
            ep.bible.character("ben")["voice_id"] = "b2"
            self.assertNotEqual(ep.narration_hash(), before, "recasting a voice needs a new take")


class SrtTimingTests(unittest.TestCase):
    LINES = ["[weary] Twenty years.", "Gone, in a night."]

    def test_cut_between_cues_and_tag_split_over_cues(self):
        srt = "1\r\n00:00:00,000 --> 00:00:01,000\r\n[very\r\n\r\n2\r\n00:00:01,000 --> 00:00:02,000\r\n" \
              "weary] twenty years\r\n\r\n3\r\n00:00:03,000 --> 00:00:05,500\r\nGone in a night"
        self.assertEqual(timing.blocks_from_srt(timing.parse_srt(srt), self.LINES, 6.0), [2.5, 3.5])

    def test_cut_inside_a_cue_snaps_to_a_real_pause(self):
        cues = [(0.0, 4.6, "Twenty years. Gone, in a night.")]
        self.assertEqual(timing.blocks_from_srt(cues, self.LINES, 5.0), [2.2, 2.8])
        self.assertEqual(timing.blocks_from_srt(cues, self.LINES, 5.0, [(2.4, 2.6), (4.0, 4.2)]), [2.5, 2.5])

    def test_cut_between_cues_snaps_to_a_real_pause(self):
        cues = [(0.0, 2.2, "Twenty years."), (2.2, 5.0, "Gone, in a night.")]
        self.assertEqual(timing.blocks_from_srt(cues, self.LINES, 5.0, [(2.3, 2.7)]), [2.5, 2.5])

    def test_mismatch_returns_none(self):
        self.assertIsNone(timing.blocks_from_srt([(0, 4, "20 years. Gone, in a night.")], self.LINES, 5.0))
        self.assertIsNone(timing.blocks_from_srt([], self.LINES, 5.0))


class DryRunTests(unittest.TestCase):
    def tearDown(self):
        http._PAID_ALLOWED = True

    def test_paid_request_blocked(self):
        http.block_paid_calls()
        with self.assertRaises(http.PaidCallBlocked):
            http.request("POST", "https://example.invalid/x", body={}, paid=True)

    def test_full_dry_run_writes_nothing_and_pays_nothing(self):
        from mdk import cli, openrouter
        with tempfile.TemporaryDirectory() as tmp:
            series = Path(tmp) / "show"
            series.mkdir()
            (series / "show-bible.yaml").write_text((EXAMPLE / "show-bible.yaml").read_text())
            (series / "episodes/E01").mkdir(parents=True)
            (series / "episodes/E01/script.md").write_text((EXAMPLE / "episodes/E01/script.md").read_text())
            before = sorted(p.relative_to(series) for p in series.rglob("*"))
            pricing = {"prompt": "0.0000003", "completion": "0.0000025"}
            with mock.patch.object(openrouter, "video_models", return_value=VIDEO_MODELS), \
                    mock.patch.object(openrouter, "image_models", return_value=IMAGE_MODELS), \
                    mock.patch.object(openrouter, "image_endpoints",
                                      return_value=fixture("image_endpoints_gemini25.json")["endpoints"]), \
                    mock.patch.object(openrouter, "text_pricing", return_value=pricing), \
                    mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
                out = io.StringIO()
                with redirect_stdout(out):
                    code = cli.main(["run", str(series), "E01", "--dry-run"])
            self.assertEqual(code, 0, out.getvalue())
            self.assertIn("zero paid calls", out.getvalue())
            self.assertIn("TOTAL", out.getvalue())
            after = sorted(p.relative_to(series) for p in series.rglob("*"))
            self.assertEqual(before, after, "dry run must not create files")


if __name__ == "__main__":
    unittest.main()


class BlackBandTests(unittest.TestCase):
    """Image models sometimes paint cinema bars into a 9:16 still (seen in the paid test).
    Values below are the measured edge YMAX of the real test stills."""

    def test_parse_ymax_reads_last_value(self):
        from mdk import ffmpeg
        self.assertEqual(ffmpeg.parse_ymax("lavfi.signalstats.YMAX=19\nYMAX=17"), 17.0)
        self.assertIsNone(ffmpeg.parse_ymax("nothing"))

    def test_painted_bars_fail(self):
        from mdk import ffmpeg
        self.assertTrue(ffmpeg.has_black_bands({"top": 19, "bottom": 17, "left": 187, "right": 171}))  # letterbox
        self.assertTrue(ffmpeg.has_black_bands({"top": 80, "bottom": 90, "left": 12, "right": 14}))    # pillarbox

    def test_dark_scene_and_one_dark_edge_pass(self):
        from mdk import ffmpeg
        self.assertFalse(ffmpeg.has_black_bands({"top": 61, "bottom": 48, "left": 231, "right": 226}))  # night interior
        self.assertFalse(ffmpeg.has_black_bands({"top": 10, "bottom": 140, "left": 200, "right": 200})) # one dark edge only
        self.assertFalse(ffmpeg.has_black_bands({"top": None, "bottom": None}))

    def test_still_prompt_asks_for_full_frame(self):
        import mdk.bible as b
        self.assertIn("fills the whole frame edge to edge", open(b.__file__).read())


class RerollRefsTests(unittest.TestCase):
    def test_barred_still_is_not_reused_as_a_reference(self):
        from pathlib import Path
        from mdk.pipeline import reroll_refs
        prev, ref = Path("04.v1.png"), Path("moss.png")
        self.assertEqual(reroll_refs(prev, [ref], barred=False), [prev, ref])
        self.assertEqual(reroll_refs(prev, [ref], barred=True), [ref])


class StalenessTests(unittest.TestCase):
    """A changed still must re-make its clip, and a changed clip must re-assemble (paid test bug)."""

    def test_is_stale(self):
        import os, tempfile
        from pathlib import Path
        from mdk.pipeline import is_stale
        with tempfile.TemporaryDirectory() as d:
            out, inp = Path(d, "clip.mp4"), Path(d, "still.png")
            self.assertTrue(is_stale(out, [inp]))            # missing output
            out.write_bytes(b"x"); inp.write_bytes(b"y")
            os.utime(inp, (1000, 1000)); os.utime(out, (2000, 2000))
            self.assertFalse(is_stale(out, [inp]))           # output newer
            os.utime(inp, (3000, 3000))
            self.assertTrue(is_stale(out, [inp]))            # input changed after
            self.assertFalse(is_stale(out, [Path(d, "nope.png")]))  # missing input ignored
