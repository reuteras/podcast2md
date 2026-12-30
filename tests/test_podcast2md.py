"""Unit tests for the text handling in podcast2md (no audio, no network)."""

import contextlib
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import podcast2md as p


def seg(start, end, text):
    """Build a transcript segment like the ones transcribe_audio returns."""
    return {"start": start, "end": end, "text": text}


def filler(count, start=0.0):
    """Segments one second apart with no pauses and no section words."""
    return [
        seg(start + i, start + i + 1, f"Line {i} of the talk.") for i in range(count)
    ]


class TestIsUrl(unittest.TestCase):
    def test_urls_and_paths(self):
        self.assertTrue(p.is_url("https://example.com/ep.mp3"))
        self.assertTrue(p.is_url("http://example.com"))
        self.assertFalse(p.is_url("/tmp/a.mp3"))
        self.assertFalse(p.is_url("a.mp3"))
        self.assertFalse(p.is_url("C:\\a.mp3"))


class TestGetOutputFilename(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def test_output_without_extension_gets_md(self):
        out = os.path.join(self.dir, "out")
        self.assertEqual(p.get_output_filename("/x/a.mp3", out), out + ".md")

    def test_output_with_extension_is_kept(self):
        out = os.path.join(self.dir, "notes.txt")
        self.assertEqual(p.get_output_filename("/x/a.mp3", out), out)

    def test_output_directory_uses_input_name(self):
        self.assertEqual(
            p.get_output_filename("/x/a.mp3", self.dir),
            os.path.join(self.dir, "a.md"),
        )

    def test_no_output_uses_cwd(self):
        with mock.patch("os.getcwd", return_value=self.dir):
            self.assertEqual(
                p.get_output_filename("/x/ep 1.mp3"),
                os.path.join(self.dir, "ep 1.md"),
            )


class TestFormatParagraphs(unittest.TestCase):
    def test_joins_segments_and_collapses_whitespace(self):
        segments = [seg(0, 1, "  Hello   there. "), seg(1, 2, "\nGeneral  Kenobi! ")]
        self.assertEqual(
            p.format_paragraphs(segments), ["Hello there. General Kenobi!"]
        )

    def test_splits_long_text_near_500_characters(self):
        sentence = "This sentence is padded out to be a bit longer than usual."
        paragraphs = p.format_paragraphs([seg(i, i + 1, sentence) for i in range(60)])
        self.assertGreater(len(paragraphs), 1)
        # Each paragraph but the last is closed once adding a sentence
        # would pass 500 characters (separators not counted).
        for para in paragraphs[:-1]:
            self.assertLessEqual(len(para), 500 + len(paragraphs))
            self.assertGreaterEqual(len(para), 500 - len(sentence))
        self.assertEqual(" ".join(paragraphs), " ".join([sentence] * 60))

    def test_keeps_at_least_two_sentences(self):
        long = "x" * 600 + "."
        paragraphs = p.format_paragraphs(
            [seg(0, 1, long), seg(1, 2, long), seg(2, 3, "End.")]
        )
        self.assertEqual(paragraphs, [f"{long} {long}", "End."])

    def test_empty(self):
        self.assertEqual(p.format_paragraphs([]), [""])


class TestIdentifySections(unittest.TestCase):
    def test_chapters_as_dicts(self):
        chapters = [{"start": 0, "title": "Intro"}, {"start": 60, "title": "Main"}]
        self.assertEqual(
            p.identify_sections([], {"chapters": chapters}),
            [(0, "Intro"), (60, "Main")],
        )

    def test_chapters_as_objects(self):
        chapters = [SimpleNamespace(start=5, title="Only")]
        self.assertEqual(p.identify_sections([], {"chapters": chapters}), [(5, "Only")])

    def test_chapters_win_over_heuristic(self):
        segments = [*filler(11), seg(20, 21, "Chapter two.")]
        chapters = [{"start": 0, "title": "Intro"}]
        self.assertEqual(
            p.identify_sections(segments, {"chapters": chapters}), [(0, "Intro")]
        )

    def test_pause_and_section_word_starts_section(self):
        segments = [*filler(11), seg(20, 21, " Chapter two begins. ")]
        self.assertEqual(
            p.identify_sections(segments, {}), [(20, "Chapter two begins.")]
        )

    def test_section_word_without_pause_is_ignored(self):
        segments = [*filler(11), seg(11.5, 12, "Chapter two begins.")]
        self.assertEqual(p.identify_sections(segments, {}), [])

    def test_short_transcripts_are_not_split(self):
        segments = [*filler(9), seg(20, 21, "Chapter two begins.")]
        self.assertEqual(p.identify_sections(segments, {}), [])

    def test_section_words_match_whole_words_only(self):
        """No match for "act" in "Actually" or "part" in "particular"."""
        segments = [*filler(11), seg(20, 21, "Actually, that's a particular case.")]
        self.assertEqual(p.identify_sections(segments, {}), [])


class TestVaultFiles(unittest.TestCase):
    def test_lists_markdown_files_recursively(self):
        with tempfile.TemporaryDirectory() as vault:
            Path(vault, "sub").mkdir()
            Path(vault, "Windows Registry.md").touch()
            Path(vault, "sub", "Malware Analysis.markdown").touch()
            Path(vault, "image.png").touch()
            self.assertEqual(
                sorted(p.get_existing_vault_files(vault)),
                ["Malware Analysis", "Windows Registry"],
            )

    def test_missing_vault(self):
        self.assertEqual(p.get_existing_vault_files(None), [])
        self.assertEqual(p.get_existing_vault_files("/does/not/exist"), [])


class TestFindBestMatch(unittest.TestCase):
    def test_no_files(self):
        self.assertIsNone(p.find_best_match("Malware Analysis", []))

    def test_exact_match_ignores_case(self):
        self.assertEqual(
            p.find_best_match(
                "Malware Analysis", ["Malware Analysis Notes", "malware analysis"]
            ),
            "malware analysis",
        )

    def test_shortest_containing_file(self):
        self.assertEqual(
            p.find_best_match("Triage", ["DFIR Triage Process", "Triage Notes"]),
            "Triage Notes",
        )

    def test_shortest_file_with_any_word(self):
        self.assertEqual(
            p.find_best_match("Active Directory", ["Directory Services", "Active"]),
            "Active",
        )

    def test_no_match(self):
        self.assertIsNone(p.find_best_match("Triage", ["Registry"]))

    def test_exact_match_with_punctuation(self):
        files = ["SMSS", "Windows Process - SMSS notes", "Windows Process - SMSS"]
        self.assertEqual(
            p.find_best_match("Windows Process - SMSS", files), "Windows Process - SMSS"
        )

    def test_letters_outside_ascii_are_kept(self):
        self.assertEqual(p.find_best_match("Åtgärd", ["Ätgörd", "åtgärd"]), "åtgärd")
        # macOS can return file names with combining characters.
        self.assertEqual(p.find_best_match("Övik", ["O\u0308vik"]), "O\u0308vik")


class TestTextFormatting(unittest.TestCase):
    def test_off_returns_text(self):
        self.assertEqual(p.apply_text_formatting("smss.exe", False), "smss.exe")

    def test_formats_terms(self):
        self.assertEqual(
            p.apply_text_formatting("The kernel and the registry key.", True),
            "The *kernel* and the *registry key*.",
        )

    def test_formatting_is_applied_once(self):
        """Several patterns match the same word; the markup must not stack."""
        for text, expected in {
            "smss.exe": "**smss.exe**",
            "smss": "**smss.exe**",
            "LSASS": "**LSASS.exe**",
            "a DLL": "a ***DLL***",
        }.items():
            with self.subTest(text=text):
                self.assertEqual(p.apply_text_formatting(text, True), expected)

    def test_ordinary_words_are_left_alone(self):
        text = "The company offers services to every explorer."
        self.assertEqual(p.apply_text_formatting(text, True), text)
        self.assertEqual(
            p.apply_text_formatting("services.exe and explorer.exe", True),
            "**services.exe** and **explorer.exe**",
        )


class TestObsidianLinks(unittest.TestCase):
    def test_off_returns_text(self):
        self.assertEqual(p.add_obsidian_links("registry", False), "registry")

    def test_links_terms_and_keeps_case(self):
        self.assertEqual(
            p.add_obsidian_links("The Registry holds it.", True),
            "The [[Windows Registry|Registry]] holds it.",
        )

    def test_uses_vault_file(self):
        self.assertEqual(
            p.add_obsidian_links("Do triage.", True, ["Triage"]),
            "Do [[Triage|triage]].",
        )

    def test_links_are_not_nested(self):
        """The page name in a link can contain other terms."""
        self.assertEqual(
            p.add_obsidian_links("Persistence", True),
            "[[Malware Persistence Techniques|Persistence]]",
        )


class TestExternalReferences(unittest.TestCase):
    def test_off_returns_text(self):
        self.assertEqual(p.add_external_references("Windows", False), ("Windows", {}))

    def test_first_occurrence_only(self):
        text, refs = p.add_external_references("Windows and Windows again.", True)
        self.assertEqual(text, "Windows[^1] and Windows again.")
        self.assertEqual(refs, {"windows": 1})

    def test_numbers_continue_from_map(self):
        text, refs = p.add_external_references("Use Autopsy.", True, {"windows": 1})
        self.assertEqual(text, "Use Autopsy[^2].")
        self.assertEqual(refs, {"windows": 1, "autopsy": 2})

    def test_skips_obsidian_links(self):
        text, refs = p.add_external_references(
            "The [[Windows Registry|registry]] and registry.", True
        )
        self.assertEqual(text, "The [[Windows Registry|registry]] and registry[^1].")
        self.assertEqual(refs, {"registry": 1})


class TestPostProcess(unittest.TestCase):
    def test_all_off(self):
        self.assertEqual(p.post_process_transcript(["Windows."]), (["Windows."], {}))

    def test_footnote_numbers_shared_across_paragraphs(self):
        paragraphs, refs = p.post_process_transcript(
            ["Windows.", "Windows and Autopsy."], create_refs=True
        )
        self.assertEqual(paragraphs, ["Windows[^1].", "Windows[^1] and Autopsy[^2]."])
        self.assertEqual(refs, {"windows": 1, "autopsy": 2})


class TestSaveTranscriptMarkdown(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, "episode")
        quiet = mock.patch("builtins.print")
        quiet.start()
        self.addCleanup(quiet.stop)

    def save(self, segments, **kwargs):
        path = p.save_transcript_markdown(
            {"segments": segments}, "/x/a.mp3", output_path=self.out, **kwargs
        )
        self.assertEqual(path, self.out + ".md")
        return Path(path).read_text(encoding="utf-8")

    def test_plain_transcript(self):
        text = self.save([seg(0, 1, "Hello."), seg(1, 2, "Bye.")])
        self.assertEqual(text, "# Podcast Transcript\n\n## Content\n\nHello. Bye.\n\n")
        self.assertTrue(os.path.isdir(os.path.join(self.tmp.name, "images")))

    def test_other_images_are_left_alone(self):
        image = Path(self.tmp.name, "holiday.jpg")
        image.touch()
        self.save([seg(0, 1, "Hello.")])
        self.assertTrue(image.is_file())
        self.assertEqual(os.listdir(Path(self.tmp.name, "images")), [])

    def test_output_filename_without_folder(self):
        with contextlib.chdir(self.tmp.name):
            path = p.save_transcript_markdown(
                {"segments": [seg(0, 1, "Hello.")]}, "/x/a.mp3", output_path="ep.md"
            )
            self.assertEqual(path, "ep.md")
        self.assertIn("Hello.", Path(self.tmp.name, "ep.md").read_text("utf-8"))

    def cover(self, audio_dir):
        """Save a transcript for audio_dir/a.mp3, which has a cover image."""
        name = os.path.join("images", "a_cover.jpg")
        Path(audio_dir, "images").mkdir(parents=True)
        Path(audio_dir, name).write_bytes(b"cover")
        p.save_transcript_markdown(
            {"segments": [seg(0, 1, "Hello.")]},
            os.path.join(audio_dir, "a.mp3"),
            {"cover_image": name},
            self.out,
        )
        text = Path(self.out + ".md").read_text("utf-8")
        self.assertIn(f"![Podcast Cover]({name})", text)
        self.assertEqual(Path(self.tmp.name, name).read_bytes(), b"cover")

    def test_cover_follows_the_output_file(self):
        self.cover(os.path.join(self.tmp.name, "audio"))

    def test_cover_next_to_the_output_file_is_kept(self):
        self.cover(self.tmp.name)

    def test_metadata_and_sections(self):
        metadata = {
            "title": "Ep 1",
            "artist": "Host",
            "chapters": [{"start": 0, "title": "One"}, {"start": 2, "title": "Two"}],
        }
        segments = [seg(0, 1, "First."), seg(1, 2, "More."), seg(2, 3, "Second.")]
        text = self.save(segments, metadata=metadata, source_url="https://e.x/a.mp3")
        self.assertEqual(
            text,
            "# Podcast Transcript\n\n## Ep 1\n\n### Metadata\n\n"
            "- **Title**: Ep 1\n- **Artist**: Host\n"
            "- **Source URL**: https://e.x/a.mp3\n\n"
            "## Content\n\n### One\n\nFirst. More.\n\n### Two\n\nSecond.\n\n",
        )

    def test_references(self):
        text = self.save([seg(0, 1, "Windows and Autopsy.")], create_refs=True)
        self.assertIn("Windows[^1] and Autopsy[^2].", text)
        self.assertTrue(
            text.endswith(
                "## References\n\n[^1]: https://www.microsoft.com/windows/\n"
                "[^2]: https://www.autopsy.com/\n"
            )
        )

    def test_footnote_numbers_unique_across_sections(self):
        metadata = {
            "chapters": [{"start": 0, "title": "One"}, {"start": 1, "title": "Two"}]
        }
        segments = [seg(0, 1, "Windows."), seg(1, 2, "The registry.")]
        text = self.save(segments, metadata=metadata, create_refs=True)
        numbers = re.findall(r"^\[\^(\d+)\]:", text, re.MULTILINE)
        self.assertEqual(numbers, ["1", "2"])

    def test_repeated_term_reuses_its_footnote(self):
        metadata = {
            "chapters": [{"start": 0, "title": "One"}, {"start": 1, "title": "Two"}]
        }
        segments = [seg(0, 1, "Windows."), seg(1, 2, "Autopsy and Windows.")]
        text = self.save(segments, metadata=metadata, create_refs=True)
        self.assertIn("Autopsy[^2] and Windows[^1].", text)
        self.assertEqual(text.count("[^1]: "), 1)


if __name__ == "__main__":
    unittest.main()
