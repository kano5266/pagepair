import argparse
import json
import unittest
from unittest.mock import Mock, patch

import tempfile
from pathlib import Path

import numpy
import pymupdf
from babeldoc.docvision.base_doclayout import YoloBox, YoloResult

from pagepair import (
    algorithm_rows,
    letters_of,
    AnswerFailure,
    BATCH_MARKER,
    SINGLE_MARKER,
    OLLAMA_DEFAULT_OUTPUT,
    OLLAMA_MAX_OUTPUT,
    PagePairTranslator,
    Drawing,
    DrawnTranslator,
    OutputLimit,
    PaperLayout,
    TranslationFailure,
    Turns,
    decode_answer,
    parse_rows,
    parse_terms,
    reference_lines,
    letters,
    name_ordinary_characters,
    restore_links,
    runs_in,
    similarity,
    text_lines,
    untranslated,
    with_spaces,
    words_in,
)


class PlaceholderRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.translator = PagePairTranslator(argparse.Namespace(
            source="en", target="ja", model="fixture", provider="ollama", workers=1, ignore_cache=True,
        ))
        self.source = ["Compare {v1} with {v2}.", "Use {v3}."]
        self.prompt = BATCH_MARKER + json.dumps([
            {"id": index, "input": text} for index, text in enumerate(self.source)
        ])

    def test_retries_only_the_paragraph_with_missing_formula(self):
        translated = {"id": 1, "output": "{v3}を使う。"}
        call = Mock(side_effect=[
            {"translations": [{"id": 0, "output": "{v1}を比較する。"}, translated]},
            {"translations": [{"id": 0, "output": "{v1}を{v2}と比較する。"}]},
        ])
        self.translator.caller.complete = call
        result = json.loads(self.translator.do_llm_translate(self.prompt))
        self.assertEqual(result[1], translated)
        self.assertEqual(result[0]["output"], "{v1}を{v2}と比較する。")
        self.assertEqual(self.translator.retained_count, 0)
        self.assertEqual(call.call_count, 2)
        schema = call.call_args.args[1]
        self.assertEqual(schema["properties"]["translations"]["items"]["properties"]["id"]["enum"], [0])

    @patch("pagepair.send")
    def test_keeps_source_when_retry_still_loses_formula(self, send):
        self.translator.caller.complete = Mock(side_effect=[
            {"translations": [{"id": 0, "output": "比較する。"}, {"id": 1, "output": "{v3}を使う。"}]},
            {"translations": [{"id": 0, "output": "比較する。"}]},
            {"translations": [{"id": 0, "output": "{v1}を比較する。"}]},
        ])
        result = json.loads(self.translator.do_llm_translate(self.prompt))
        self.assertEqual(result[0]["output"], self.source[0])
        self.assertEqual(self.translator.retained_count, 1)
        self.assertEqual(send.call_args.args, ("warning",))

    def test_the_second_retry_is_told_what_was_wrong(self):
        call = Mock(side_effect=[
            {"translations": [{"id": 0, "output": "{v1}を比較する。{v2}は{v2}である。"}, {"id": 1, "output": "{v3}を使う。"}]},
            {"translations": [{"id": 0, "output": "{v1}を{v2}と比較する。{v2}は値である。"}]},
            {"translations": [{"id": 0, "output": "{v1}を{v2}と比較する。"}]},
        ])
        self.translator.caller.complete = call
        self.assertEqual(json.loads(self.translator.do_llm_translate(self.prompt))[0]["output"], "{v1}を{v2}と比較する。")
        self.assertNotIn("could not be used", call.call_args_list[1].args[0])
        self.assertIn("{v2} is there 2 times, not 1.", call.call_args.args[0])
        self.assertEqual(self.translator.retained_count, 0)

    def test_splits_a_truncated_batch(self):
        call = Mock(side_effect=[
            OutputLimit("limit"),
            {"translations": [{"id": 0, "output": "{v1}を{v2}と比較する。"}]},
            {"translations": [{"id": 1, "output": "{v3}を使う。"}]},
        ])
        self.translator.caller.complete = call
        result = json.loads(self.translator.do_llm_translate(self.prompt))
        self.assertEqual([row["id"] for row in result], [0, 1])
        self.assertEqual(result[1]["output"], "{v3}を使う。")
        for index, request in enumerate(call.call_args_list[1:]):
            ids = request.args[1]["properties"]["translations"]["items"]["properties"]["id"]["enum"]
            self.assertEqual(ids, [index])
        self.assertIsNone(self.translator.failure)
        self.assertEqual(self.translator.retained_count, 0)

    @patch("pagepair.send")
    def test_truncated_single_passage_does_not_discard_other_translations(self, send):
        self.translator.caller.complete = Mock(side_effect=[
            OutputLimit("limit"),
            OutputLimit("limit"),
            {"translations": [{"id": 1, "output": "{v3}を使う。"}]},
        ])
        result = json.loads(self.translator.do_llm_translate(self.prompt))
        self.assertEqual(result[0]["output"], self.source[0])
        self.assertEqual(result[1]["output"], "{v3}を使う。")
        self.assertIsNone(self.translator.failure)
        self.assertEqual(self.translator.retained_count, 1)
        self.assertIn("limit", send.call_args.kwargs["message"])

    def test_unusable_answer_is_asked_again_and_never_fails_the_job(self):
        call = Mock(return_value={"translations": [{"id": 999, "output": "比較する。"}]})
        self.translator.caller.complete = call
        with self.assertRaisesRegex(AnswerFailure, "unknown paragraph ID"):
            self.translator.do_llm_translate(self.prompt)
        self.assertEqual(call.call_count, 2)
        self.assertIn("could not be used", call.call_args.args[0])
        # BabelDOC's passage-by-passage calls must still be answered.
        self.assertIsNone(self.translator.failure)

    def test_second_answer_is_taken_after_an_unusable_one(self):
        good = {"translations": [{"id": 0, "output": "{v1}と{v2}を比較する。"}, {"id": 1, "output": "{v3}を使う。"}]}
        self.translator.caller.complete = Mock(side_effect=[{"translations": []}, good])
        self.assertEqual(json.loads(self.translator.do_llm_translate(self.prompt)), good["translations"])

    def test_reads_an_agent_answer_as_a_bare_array_or_with_words_round_it(self):
        rows = [{"id": 0, "output": "{v1}と{v2}を比較する。"}, {"id": 1, "output": "{v3}を使う。"}]
        for text in (
            json.dumps(rows, ensure_ascii=False),
            "```json\n" + json.dumps({"translations": rows}, ensure_ascii=False) + "\n```",
            "As cited in [12], here it is:\n" + json.dumps({"translations": rows}, ensure_ascii=False) + "\nDone.",
        ):
            with self.subTest(text=text[:20]):
                self.assertEqual(parse_rows(decode_answer(text), {0: "a", 1: "b"}), {0: rows[0]["output"], 1: rows[1]["output"]})
        with self.assertRaises(json.JSONDecodeError):
            decode_answer("I could not translate this.")

    def test_host_failure_still_fails_the_job(self):
        self.translator.caller.complete = Mock(side_effect=TranslationFailure("The host closed the translation connection."))
        with self.assertRaisesRegex(TranslationFailure, "closed"):
            self.translator.do_llm_translate(self.prompt)
        self.assertIsNotNone(self.translator.failure)

    @patch("pagepair.send")
    def test_passage_asked_alone_is_kept_once_and_not_asked_a_third_time(self, send):
        original = "Compare {v1} with {v2}."
        call = Mock(return_value={"translations": [{"id": 0, "output": "比較する。"}]})
        self.translator.caller.complete = call
        # raised, so BabelDOC keeps the source and never stores it as this passage's answer
        with self.assertRaises(AnswerFailure):
            self.translator.do_llm_translate(SINGLE_MARKER + original)
        asked = call.call_count
        self.assertEqual(self.translator.retained_count, 1)
        self.assertEqual(self.translator.validated_count, 0)
        with self.assertRaises(AnswerFailure):
            self.translator.do_llm_translate(SINGLE_MARKER + original)
        self.assertEqual(call.call_count, asked)
        self.assertEqual(self.translator.retained_count, 1)
        self.assertEqual(send.call_count, 1)

    def test_retries_if_model_adds_or_reverses_an_arrow(self):
        for original, bad, corrected in (
            ("Push {v1} onto {v2}.", "{v1} → {v2} にプッシュする。", "{v1}を{v2}にプッシュする。"),
            ("The path A → B exists.", "経路A ← Bが存在する。", "経路A → Bが存在する。"),
        ):
            with self.subTest(original=original):
                call = Mock(side_effect=[
                    {"translations": [{"id": 0, "output": bad}]},
                    {"translations": [{"id": 0, "output": corrected}]},
                ])
                self.translator.caller.complete = call
                self.assertEqual(self.translator.do_translate(original), corrected)
                self.assertEqual(call.call_count, 2)

    def test_sends_a_split_path_as_one_marker_and_restores_the_fragments_in_order(self):
        original = {"id": 9, "input": "From {v1} use the UCP {v2}{v3} or UBP {v4}.", "layout_label": "text"}
        prompt = "Causal paths" + BATCH_MARKER + json.dumps([original])
        call = Mock(return_value={
            "translations": [{"id": 9, "output": "{v1}からはUBP {v4}またはUCP {v5}を使う。"}],
        })
        self.translator.caller.complete = call
        output = json.loads(self.translator.do_llm_translate(prompt))
        self.assertEqual(output, [{"id": 9, "output": "{v1}からはUBP {v4}またはUCP {v2}{v3}を使う。"}])
        model_rows, _ = json.JSONDecoder().raw_decode(call.call_args.args[0].split(BATCH_MARKER, 1)[1])
        self.assertEqual(model_rows, [{**original, "input": "From {v1} use the UCP {v5} or UBP {v4}."}])

    def test_retries_a_split_path_if_the_model_returns_fragments_out_of_order(self):
        call = Mock(side_effect=[
            {"translations": [{"id": 0, "output": "経路は{v2}{v1}。"}]},
            {"translations": [{"id": 0, "output": "経路は{v3}。"}]},
        ])
        self.translator.caller.complete = call
        prompt = "Translate the paragraph." + SINGLE_MARKER + "The path is {v1}{v2}."
        self.assertEqual(self.translator.do_llm_translate(prompt), "経路は{v1}{v2}。")
        retry = call.call_args.args[0].rsplit("\n", 1)[1]
        self.assertEqual(json.loads(retry)["required_placeholders"], ["{v3}"])

    def test_leaves_separate_formulas_independent(self):
        call = Mock(return_value={"translations": [{"id": 0, "output": "{v2}、{v1}の順。"}]})
        self.translator.caller.complete = call
        self.assertEqual(self.translator.do_translate("Compare {v1} and {v2}."), "{v2}、{v1}の順。")
        self.assertIn("Compare {v1} and {v2}.", call.call_args.args[0])

    def test_splits_large_ollama_batch_before_sending_and_preserves_prompt_context(self):
        inputs = [
            {"id": number, "input": str(number) + "界" * 820, "layout": "body"}
            for number in (9, 2, 7, 1)
        ]
        outputs = [{"id": row["id"], "output": "翻訳"} for row in inputs]
        context = "Glossary for both batches"
        suffix = "\nKeep the original row IDs."
        prompt = context + BATCH_MARKER + json.dumps(inputs, ensure_ascii=False) + suffix
        call = Mock(side_effect=[{"translations": outputs[:2]}, {"translations": outputs[2:]}])
        self.translator.caller.complete = call

        self.assertEqual(json.loads(self.translator.do_llm_translate(prompt)), outputs)
        self.assertEqual(call.call_count, 2)
        for request, batch in zip(call.call_args_list, (inputs[:2], inputs[2:]), strict=True):
            sent, schema, output_tokens = request.args
            supplied, end = json.JSONDecoder().raw_decode(sent.split(BATCH_MARKER, 1)[1])
            self.assertEqual(supplied, batch)
            self.assertTrue(sent.startswith(context))
            self.assertTrue(sent.split(BATCH_MARKER, 1)[1][end:].startswith(suffix))
            self.assertEqual(schema["properties"]["translations"]["items"]["properties"]["id"]["enum"],
                             [row["id"] for row in batch])
            self.assertEqual(output_tokens, OLLAMA_DEFAULT_OUTPUT)

    def test_host_keeps_the_full_batch(self):
        self.translator.caller.args.provider = "host"
        inputs = [{"id": number, "input": "a" * 4000} for number in (0, 1)]
        outputs = [{"id": number, "output": "翻訳"} for number in (0, 1)]
        call = Mock(return_value={"translations": outputs})
        self.translator.caller.complete = call
        prompt = BATCH_MARKER + json.dumps(inputs)
        self.assertEqual(json.loads(self.translator.do_llm_translate(prompt)), outputs)
        self.assertEqual(call.call_count, 1)
        self.assertTrue(call.call_args.args[0].startswith(prompt))

    def test_single_passage_can_receive_a_larger_bounded_budget(self):
        call = Mock(return_value={"translations": [{"id": 0, "output": "翻訳"}]})
        self.translator.caller.complete = call
        for source, cap_expected in (("a" * 7200, False), ("a" * 20000, True)):
            with self.subTest(length=len(source)):
                self.assertEqual(self.translator.do_translate(source), "翻訳")
                budget = call.call_args.args[2]
                self.assertGreater(budget, OLLAMA_DEFAULT_OUTPUT)
                self.assertLessEqual(budget, OLLAMA_MAX_OUTPUT)
                self.assertEqual(budget == OLLAMA_MAX_OUTPUT, cap_expected)

    def test_retries_a_capped_single_passage_with_more_output_room(self):
        call = Mock(side_effect=[
            OutputLimit("limit"),
            {"translations": [{"id": 0, "output": "翻訳"}]},
        ])
        self.translator.caller.complete = call
        self.assertEqual(self.translator.do_translate("Translate this."), "翻訳")
        self.assertEqual([request.args[2] for request in call.call_args_list],
                         [OLLAMA_DEFAULT_OUTPUT, OLLAMA_MAX_OUTPUT])



class LinkTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        source = pymupdf.open()
        for _ in range(3):
            self.written(source.new_page(width=612, height=792))
        source[0].insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(72, 100, 120, 112), "page": 2, "to": pymupdf.Point(72, 700)})
        source[0].insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(72, 130, 200, 142), "uri": "https://example.org/paper"})
        source[1].insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(72, 100, 120, 112), "page": 0, "to": pymupdf.Point(72, 72)})
        source.save(self.root / "source.pdf")

    def tearDown(self):
        self.folder.cleanup()

    WORDS = {(72, 110): "Vaswani", (72, 140): "example.org/paper"}

    def written(self, page, words=None):
        for place, text in (words or self.WORDS).items():
            page.insert_text(place, text, fontsize=11)

    def made(self, pages, words=None):
        document = pymupdf.open()
        for _ in range(pages):
            self.written(document.new_page(width=612, height=792), words)
        document.save(self.root / "made.pdf")
        return self.root / "made.pdf"

    def links(self, path):
        with pymupdf.open(path) as document:
            return [[(link["kind"], link.get("page"), link.get("uri"), tuple(round(v) for v in link["from"])) for link in page.get_links()]
                    for page in document]

    def test_puts_every_link_back_on_a_whole_paper(self):
        count = restore_links(self.root / "source.pdf", self.made(3), self.root / "out.pdf", lambda page: True)
        self.assertEqual(count, (3, 0))
        self.assertEqual(self.links(self.root / "out.pdf"), self.links(self.root / "source.pdf"))

    def test_maps_pages_and_drops_links_to_pages_left_out(self):
        # pages 1 and 2 translated: the link to page 3 has nowhere to go, the link back to page 1 and the address stay
        count = restore_links(self.root / "source.pdf", self.made(2), self.root / "out.pdf", lambda page: page in (1, 2))
        self.assertEqual(count, (2, 1))
        out = self.links(self.root / "out.pdf")
        self.assertEqual([link[0] for link in out[0]], [pymupdf.LINK_URI])
        self.assertEqual([(link[0], link[1]) for link in out[1]], [(pymupdf.LINK_GOTO, 0)])

    def test_writes_the_pdf_without_links_when_the_pages_cannot_be_matched(self):
        count = restore_links(self.root / "source.pdf", self.made(2), self.root / "out.pdf", lambda page: True)
        self.assertEqual(count, (0, 0))
        self.assertEqual(self.links(self.root / "out.pdf"), [[], []])

    def paper(self, name, words, *links, colour=(0, 0, 0), one_target=False):
        """A page of these words, with a link over the first of each of `links`, or over the one at a height given."""
        document = pymupdf.open()
        page = document.new_page(width=612, height=792)
        for place, text in words.items():
            page.insert_text(place, text, fontsize=11, fontname="japan", color=colour)
        for number, words in enumerate(links):
            number = 0 if one_target else number
            words, height = words if isinstance(words, tuple) else (words, 0)
            place = next(found for found in page.search_for(words) if found.y1 > height)
            page.insert_link({"kind": pymupdf.LINK_URI, "from": place, "uri": f"https://example.org/{number}"})
        document.save(self.root / name)
        return self.root / name

    def lies_over(self, source, made, became={}):
        """What the links of the translated page lie over, by their targets."""
        restore_links(source, made, self.root / "out.pdf", lambda page: True, became)
        over = {}
        with pymupdf.open(self.root / "out.pdf") as document:
            for link in document[0].get_links():
                over.setdefault(link["uri"][-1], []).append((words_in(letters(document[0]), link["from"]), round(link["from"].y0 / 100)))
        return over

    def test_leaves_out_a_link_whose_words_became_others(self):
        words = {(72, 110): "Brown et al.", (72, 140): "example.org/paper"}
        count = restore_links(self.root / "source.pdf", self.made(3, words), self.root / "out.pdf", lambda page: True)
        self.assertEqual(count, (1, 2))
        self.assertEqual([[link[0] for link in page] for page in self.links(self.root / "out.pdf")], [[pymupdf.LINK_URI], [], []])

    def test_a_link_goes_where_its_words_went(self):
        source = self.paper("s.pdf", {(72, 110): "as Vaswani found"}, "Vaswani")
        made = self.paper("m.pdf", {(72, 410): "これは Vaswani が示した"})
        self.assertEqual(self.lies_over(source, made), {"0": [("Vaswani", 4)]})

    def test_a_year_the_page_has_twice_is_told_by_its_neighbour(self):
        source = self.paper("s.pdf", {(72, 110): "Peters,", (140, 110): "2018a", (72, 310): "Howard, 2018a"}, "2018a")
        for words, over in (
            ({(72, 110): "Peters,", (140, 110): "2018a", (72, 310): "Howard, 2018a"}, {"0": [("2018a", 1)]}),
            ({(72, 110): "Howard,", (140, 110): "2018a", (72, 310): "Peters, 2018a"}, {"0": [("2018a", 3)]}),
            ({(72, 110): "Peters,", (140, 110): "2018b"}, {}),
        ):
            with self.subTest(words=words):
                self.assertEqual(self.lies_over(source, self.paper("m.pdf", words)), over)

    def test_words_nothing_tells_apart_keep_their_order_or_are_left_out(self):
        source = self.paper("s.pdf", {(72, 110): "[6]", (72, 310): "[6]"}, "[6]", ("[6]", 200))
        made = self.paper("m.pdf", {(172, 210): "[6]", (172, 510): "[6]"})
        self.assertEqual(self.lies_over(source, made), {"0": [("6", 2)], "1": [("6", 5)]})
        self.assertEqual(self.lies_over(source, self.paper("m.pdf", {(172, 210): "[6]"})), {})

    def test_words_of_another_colour_are_not_the_link_s(self):
        source = self.paper("s.pdf", {(72, 110): "17.6"}, "17.6", colour=(0, 0, 1))
        self.assertEqual(self.lies_over(source, self.paper("m.pdf", {(172, 210): "17.6"})), {})
        self.assertEqual(self.lies_over(source, self.paper("m.pdf", {(172, 210): "17.6"}, colour=(0, 0, 1))), {"0": [("176", 2)]})

    def test_translated_words_are_found_by_the_run_s_answer(self):
        source = self.paper("s.pdf", {(72, 110): "3 Citation", (72, 125): "Commands"}, "3 Citation", "Commands", one_target=True)
        made = self.paper("m.pdf", {(72, 210): "3 引用", (72, 225): "コマンド"})
        self.assertEqual(self.lies_over(source, made), {})
        self.assertEqual(self.lies_over(source, made, {"3CitationCommands": {"3引用コマンド"}})["0"], [("3引用", 2), ("コマンド", 2)])

    def test_a_run_longer_than_the_link_is_not_its_own(self):
        source = self.paper("s.pdf", {(72, 110): "2.1 Title 2.2 Text 2.3 Math"}, "2.2 Text")
        made = self.paper("m.pdf", {(72, 210): "2.1 題名 2.2 本文 2.3 数式"})
        self.assertEqual(self.lies_over(source, made, {"21Title22Text23Math": {"21題名22本文23数式"}}), {})

    def test_the_translator_keeps_what_each_run_became(self):
        translator = PagePairTranslator(argparse.Namespace(source="en", target="ja", model="fixture", provider="ollama", workers=1, ignore_cache=True))
        translator.caller.complete = Mock(return_value={"translations": [{"id": 0, "output": "<style id='1'>3 引用</style> {v1}<style id='3'>5</style>"}]})
        translator.llm_translate(BATCH_MARKER + json.dumps([{"id": 0, "input": "<style id='1'>3 Citation </style>{v1}<style id='3'>5</style>"}]))
        self.assertEqual(translator.became, {"3Citation": {"3引用"}, "5": {"5"}})

    def test_a_run_left_as_it_was_has_a_space_of_its_own(self):
        passage = "See <style id='1'>Peters et al.</style>, <style id='3'>2018</style> and <style id='5'>a tree</style>."
        self.assertEqual(with_spaces(passage, "<style id='1'>Peters et al.</style>, <style id='3'>2018</style>と<style id='5'>木</style>を見よ。"),
                         "<style id='1'>Peters\u00a0et al.</style>, <style id='3'>2018</style>と<style id='5'>木</style>を見よ。")
        self.assertEqual(with_spaces(passage, passage), passage)   # BabelDOC leaves a passage that came back as it went

    def test_a_passage_set_in_one_way_is_a_run_itself(self):
        self.assertEqual(runs_in("3 Citation Commands"), {None: "3CitationCommands"})
        self.assertEqual(runs_in("3 Citation Commands<style id='1'>7</style>"), {"1": "7", None: "3CitationCommands"})
        self.assertEqual(runs_in("See<style id='1'>7</style>below"), {"1": "7"})

    def test_an_address_with_no_scheme_stays_one(self):
        source = self.paper("s.pdf", {(72, 110): "www.ctan.org"}, "www.ctan.org")
        with pymupdf.open(source) as document:
            document.xref_set_key(document[0].get_links()[0]["xref"], "A/URI", "(www.ctan.org)")
            document.save(self.root / "bare.pdf")
        made = self.paper("m.pdf", {(72, 210): "www.ctan.org"})
        self.assertEqual(restore_links(self.root / "bare.pdf", made, self.root / "out.pdf", lambda page: True), (1, 0))
        with pymupdf.open(self.root / "out.pdf") as document:
            self.assertEqual(document.xref_get_key(document[0].get_links()[0]["xref"], "A/URI"), ("string", "www.ctan.org"))


class PaperTests(unittest.TestCase):
    """What stays as in the paper."""

    ENTRIES = ["[1] A. One. A first title. 2017.", "[2] B. Two. A second title.", "In Proceedings, pages 1-9, 2018."]

    def lines(self, *pages):
        document = pymupdf.open()
        for page_lines in pages:
            page = document.new_page(width=612, height=792)
            for number, (text, size, font) in enumerate(page_lines):
                page.insert_text((72, 80 + 20 * number), text, fontsize=size, fontname=font)
        return [line[4] for line in reference_lines(text_lines(document))]

    def test_a_reference_list_runs_to_the_next_heading_or_the_end(self):
        body, entries = [("We follow One (2017).", 10, "helv")], [(entry, 9, "helv") for entry in self.ENTRIES]
        appendix = [("A Proofs", 12, "hebo"), ("Shown in 2019.", 10, "helv")]
        for heading in ("References", "7. REFERENCES", "R EFERENCES", "Bibliography"):
            with self.subTest(heading=heading):
                head = [(heading, 12, "hebo")]
                self.assertEqual(self.lines(body + head + entries), self.ENTRIES)
                self.assertEqual(self.lines(body + head, entries + appendix), self.ENTRIES)
        self.assertEqual(self.lines(body + [("参考文献", 12, "japan")] + entries), self.ENTRIES)
        self.assertEqual(self.lines(body + appendix), [])

    def test_a_section_about_references_is_no_list(self):
        prose = [(f"How a reference is written, line {number}.", 10, "helv") for number in range(30)]
        self.assertEqual(self.lines([("Bibliography", 12, "hebo")] + prose), [])

    def layout(self, *boxes):
        names = dict(enumerate(("title", "plain text", "abandon", "figure", "figure_caption", "table", "table_caption", "table_footnote", "isolate_formula")))
        number = {name: key for key, name in names.items()}
        return YoloResult(names, boxes=[YoloBox(xyxy=numpy.array(place, "float32"), conf=numpy.float32(conf), cls=numpy.float32(number[name]))
                                        for name, conf, place in boxes])

    def classes(self, layout):
        return [(layout.names[int(box.cls)], tuple(int(value) for value in box.xyxy)) for box in layout.boxes]

    def test_tables_figures_and_references_are_equations_to_babeldoc(self):
        table, caption, text = (72, 100, 300, 200), (72, 210, 300, 230), (72, 240, 300, 300)
        layout = PaperLayout.as_in_the_paper(
            self.layout(("table", 0.9, table), ("table_caption", 0.8, caption), ("plain text", 0.7, text), ("figure", 0.6, (320, 100, 500, 200))),
            [pymupdf.Rect(320, 300, 500, 312), pymupdf.Rect(80, 212, 290, 224)],   # an entry, and a caption among them
        )
        self.assertEqual(self.classes(layout), [
            ("isolate_formula", (320, 300, 500, 312)), ("isolate_formula", table), ("table_caption", caption),
            ("plain text", text), ("isolate_formula", (320, 100, 500, 200)),
        ])

    def test_the_authors_stay_and_the_title_does_not(self):
        page = pymupdf.open().new_page()
        for y, size, words in (60, 8, "RESEARCH ARTICLE"), (100, 20, "A Title"), (130, 10, "Ann Author"), (145, 10, "A University"), (200, 12, "Abstract"), (220, 10, "We"):
            page.insert_text((72, y), words, fontsize=size)
        lines = list(text_lines(page.parent))
        boxes = [("title", 0.9, (70, 50, 200, 64)), ("title", 0.8, (70, 80, 300, 106)), ("title", 0.7, (70, 118, 200, 134)),
                 ("plain text", 0.6, (70, 135, 200, 150)), ("title", 0.5, (70, 186, 200, 204)), ("plain text", 0.4, (70, 208, 300, 400))]
        named = lambda lines: [name for name, _ in self.classes(PaperLayout.with_its_authors(self.layout(*boxes), lines))]
        self.assertEqual(named(lines), ["title", "title", "isolate_formula", "isolate_formula", "title", "plain text"])
        self.assertEqual(named([line for line in lines if line[4] != "Abstract"]), [name for name, *_ in boxes])

    def test_a_text_found_twice_is_one_place_with_both_its_ends(self):
        def places(*boxes):
            return [(name, tuple(round(edge) for edge in place)) for name, place in self.classes(PaperLayout.found_once(self.layout(*boxes)))]

        line, short, moved = (70, 482, 447, 496), (70, 482, 436, 496), (90, 482, 460, 496)
        self.assertEqual(places(("plain text", 0.8, line), ("plain text", 0.3, short)), [("plain text", line)])
        self.assertEqual(places(("plain text", 0.8, short), ("plain text", 0.3, line)), [("plain text", line)])
        self.assertEqual(places(("plain text", 0.8, line), ("plain text", 0.3, moved)), [("plain text", (70, 482, 460, 496))])
        for other in (("plain text", 0.3, (70, 482, 447, 501)), ("title", 0.3, short)):   # another text, and another kind
            self.assertEqual(len(places(("plain text", 0.8, line), other)), 2)

    def test_a_paragraph_cut_at_a_tall_fraction_is_one(self):
        def boxes(second_line=72, last_word="and it goes on to the edge"):
            page = pymupdf.open().new_page()
            for x, y, words, size in ((72, 100, "The words of a paragraph that fills its column", 10), (72, 114, "which ends in", 10),
                                      (180, 114, last_word, 10), (188 if last_word == "short" else 270, 118, "j", 6), (second_line, 130, "The same paragraph goes on here with no indent", 10),
                                      (72, 144, "and one more line", 10)):
                page.insert_text((x, y), words, fontsize=size)
            edge = max(letter.x1 for letter in letters_of(page) if letter.y < 116)
            layout = self.layout(("plain text", 0.8, (72, 90, edge, 118.5)), ("plain text", 0.6, (72, 121, edge, 148)))
            return len(PaperLayout.whole_paragraphs(layout, letters_of(page)).boxes)

        self.assertEqual(boxes(), 1)
        self.assertEqual(boxes(second_line=84), 2)           # indented: another paragraph
        self.assertEqual(boxes(last_word="short"), 2)        # its last line does not fill the column

    def test_a_line_keeps_the_spaces_the_pdf_has_not(self):
        paper = pymupdf.open()
        page = paper.new_page()
        page.insert_text((72, 100), "We introduce a model")
        contents = page.get_contents()[0]
        paper.update_stream(contents, b"BT /helv 11 Tf 72 700 Td [(W)80(e)-654(introduce)-655(a)-654(model)]TJ ET")
        self.assertEqual([line[4] for line in text_lines(paper)], ["We introduce a model"])

    def test_running_text_surer_than_the_figure_round_it_is_translated(self):
        boxes = ("plain text", 0.9, (80, 110, 290, 190)), ("figure", 0.3, (72, 100, 300, 200))
        self.assertEqual([name for name, _ in self.classes(PaperLayout.as_in_the_paper(self.layout(*boxes), []))], ["plain text", "figure"])


class PageTests(unittest.TestCase):
    def test_a_glyph_is_named_by_its_ordinary_character(self):
        paper = pymupdf.open()
        page = paper.new_page()
        names = {"<0001>": "<0020>", "<0002>": "<F99C>", "<0003>": "<2F08>", "<0004>": "<2F9F4>", "<0005>": "<20BB7>",
                 "<0006>": "<2E9F>", "<0007>": "<D842DFB7>", "<0008>": "<006600660069>"}
        table = b"\n8 beginbfchar\n" + "\n".join(f"{glyph} {code}" for glyph, code in names.items()).encode() + b"\nendbfchar\n"
        tables, fonts = [], ""
        for name in ("ABCDEF+Source Han Serif JP Regular", "ABCDEF+Arial"):
            tables.append(paper.get_new_xref())
            paper.update_object(tables[-1], "<<>>")
            paper.update_stream(tables[-1], table, new=True)
            font = paper.get_new_xref()
            paper.update_object(font, f"<</Type/Font/Subtype/Type0/BaseFont/{name.replace(' ', '#20')}/Encoding/Identity-H"
                                      f"/ToUnicode {tables[-1]} 0 R>>")
            fonts += f"/F{font} {font} 0 R"
        paper.xref_set_key(page.xref, "Resources", f"<</Font<<{fonts}>>>>")
        name_ordinary_characters(paper)
        named = paper.xref_stream(tables[0])
        for line in (b"<0001><0020>", b"<0002><5217>", b"<0003><4eba>", b"<0004><5db2>", b"<0005><d842dfb7>",
                     b"<0006><6bcd>", b"<0007><d842dfb7>", b"<0008><006600660069>"):
            self.assertIn(line, named)
        self.assertEqual(paper.xref_stream(tables[1]), table)


class AlgorithmTests(unittest.TestCase):
    STEPS = [
        (None, "Algorithm 1: Swapping words", ""), (None, "Input: Source text x", ""), ("1", "y = Tokenize(x)", "// Tokenize x"),
        ("2", "for each word w in x do", ""), ("3", "    Choose a substitute s", ""), (None, "    from the table at random", ""),
        ("4", "    s = 0", ""), ("5", "return y", ""),
    ]

    def page(self, steps):
        page = pymupdf.open().new_page()
        for index, (number, step, comment) in enumerate(steps):
            y = 100 + 12 * index
            if number:
                page.insert_text((60, y), number, fontsize=7)
            page.insert_text((72 + 4 * (len(step) - len(step.lstrip())), y), step.lstrip(), fontsize=10)
            page.insert_text((350, y), comment, fontsize=10, fontname="cour")
        return letters_of(page)

    def boxes(self, letters, place=(58, 90, 500, 200), name="plain text"):
        names = dict(enumerate(["plain text", "isolate_formula", "table", "abandon"]))
        number = {name: number for number, name in names.items()}[name]
        layout = PaperLayout.step_by_step(YoloResult(names, boxes=[YoloBox(xyxy=place, conf=numpy.float32(1), cls=number)]), letters)
        said = lambda box: "".join(letter.text for letter in letters if box.xyxy[0] <= (letter.x0 + letter.x1) / 2 <= box.xyxy[2]
                                   and box.xyxy[1] <= letter.y - 2 <= box.xyxy[3])
        return [[said(box) for box in layout.boxes if names[int(box.cls)] == name] for name in ("plain text", "isolate_formula")]

    def test_each_step_and_comment_is_a_passage_of_its_own(self):
        for name in ("plain text", "table"):
            translated, left = self.boxes(self.page(self.STEPS), name=name)
            self.assertEqual(translated, ["Algorithm1:Swappingwords", "Input:Sourcetextx", "//Tokenizex", "foreachwordwinxdo",
                                          "Chooseasubstitutesfromthetableatrandom"])
            self.assertEqual(left, ["1", "y=Tokenize(x)", "2", "3", "4", "s=0", "5", "returny"])

    def test_a_line_left_alone_does_not_reach_the_step_under_it(self):
        names = dict(enumerate(["plain text", "isolate_formula"]))
        whole = YoloBox(xyxy=(58, 90, 500, 200), conf=numpy.float32(1), cls=0)
        boxes = PaperLayout.step_by_step(YoloResult(names, boxes=[whole]), self.page(self.STEPS)).boxes
        # a page 842 high, its places counted from the foot and in whole points, as BabelDOC has them
        feet = [int(842 - box.xyxy[3] - 1) for box in boxes if names[int(box.cls)] == "isolate_formula"]
        tops = [int(842 - box.xyxy[1] + 1) for box in boxes if names[int(box.cls)] == "plain text"]
        under = [(foot, top) for foot in feet for top in tops if abs(foot - top) < 4]
        self.assertTrue(under)
        for foot, top in under:
            self.assertGreaterEqual(foot, top)

    def test_a_break_on_a_steps_line_stays(self):
        steps = [*self.STEPS[:-1], ("5", "replace s with w in y break", ""), ("6", "return y", "")]
        translated, left = self.boxes(self.page(steps))
        self.assertEqual((translated[-1], left[-4:]), ("replaceswithwiny", ["5", "break", "6", "returny"]))

    def test_steps_outside_the_place_go_with_it(self):
        translated, left = self.boxes(self.page(self.STEPS), (58, 115, 500, 175))
        self.assertIn("Algorithm1:Swappingwords", translated)
        self.assertEqual(left[-1], "returny")

    def test_a_manuscript_with_numbered_lines_is_running_text(self):
        lines = [(str(n), "for this reason the method is run again" if n in (3, 9) else "the method is run on every text", "") for n in range(1, 21)]
        letters = self.page(lines)
        self.assertEqual(algorithm_rows(letters, (58, 90, 500, 340)), [])

    def test_a_program_stays(self):
        page = pymupdf.open().new_page()
        for index, line in enumerate(["def swap(text):", "    for word in text:", "        text = pick(word)", "    return text"]):
            page.insert_text((72, 100 + 12 * index), line, fontsize=9, fontname="cour")
        translated, left = self.boxes(letters_of(page), (70, 90, 400, 140))
        self.assertEqual((translated, len(left)), ([], 1))


class TermTests(unittest.TestCase):
    PAPER = "The self-attention layer.\nSelf-attention is an attention\nmechanism."

    def translator(self, target="ja", ignore_cache=True):
        return PagePairTranslator(argparse.Namespace(
            source="en", target=target, model="fixture-terms", provider="host", workers=1, ignore_cache=ignore_cache))

    def test_reads_the_list_without_what_the_paper_lacks_or_what_comes_twice(self):
        rows = [("self-attention", "自己注意"), ("Self-Attention", "セルフアテンション"), ("attention mechanism", "注意機構"), ("dropout", "ドロップアウト")]
        raw = {"terms": [{"source": source, "target": target} for source, target in rows]}
        expected = [("self-attention", "自己注意"), ("attention mechanism", "注意機構")]
        self.assertEqual(parse_terms(raw, self.PAPER), expected)
        self.assertEqual(parse_terms(decode_answer("Here:\n" + json.dumps(raw)), self.PAPER), expected)
        with self.assertRaises(AnswerFailure):
            parse_terms({"translations": []}, self.PAPER)

    def test_one_list_is_asked_for_and_every_request_holds_it(self):
        translator = self.translator()
        translator.caller.complete = Mock(return_value={"terms": [{"source": "self-attention", "target": "自己注意"}]})
        translator.learn_terms(self.PAPER)
        self.assertEqual(translator.caller.complete.call_count, 1)
        self.assertIn("- self-attention: 自己注意", translator.rules)
        self.assertIn("である", translator.rules)
        ask = translator.caller.complete = Mock(return_value={"translations": [{"id": 0, "output": "{v1}"}]})
        translator.do_translate("{v1}")
        translator.retry_passage(0, "{v1}")
        for call in ask.call_args_list:
            self.assertTrue(call.args[0].startswith(translator.rules))
        self.assertNotIn("である", self.translator("zh-CN").rules)

    def test_each_language_has_its_name_and_examples(self):
        for target, name, example in (("ko-KR", "into Korean", "유일한 서베이"), ("zh-TW", "into Traditional Chinese", "唯一涵蓋兩個領域的綜述")):
            rules = self.translator(target).rules
            self.assertIn(name, rules)
            self.assertIn(example, rules)
        self.assertIn("(으)로", self.translator("ko-KR").rules)
        self.assertNotIn("(으)로", self.translator("zh-TW").rules)

    def test_a_run_started_again_has_the_same_list(self):
        from babeldoc.translator.cache import clean_test_db, init_test_db, init_db, _TranslationCache
        database = init_test_db()
        try:
            first, second = self.translator(ignore_cache=False), self.translator(ignore_cache=False)
            first.caller.complete = Mock(return_value={"terms": [{"source": "self-attention", "target": "自己注意"}]})
            second.caller.complete = Mock(side_effect=AssertionError("asked again"))
            first.learn_terms(self.PAPER)
            second.learn_terms(self.PAPER)
            self.assertEqual(first.rules, second.rules)
        finally:
            clean_test_db(database)
            from babeldoc.translator.cache import db
            _TranslationCache.bind(db, bind_refs=False, bind_backrefs=False)

    @patch("pagepair.send")
    def test_the_paper_is_translated_without_a_list_no_answer_gave(self, send):
        translator = self.translator()
        translator.caller.complete = Mock(return_value={"translations": []})
        translator.learn_terms(self.PAPER)
        self.assertEqual(send.call_args.args, ("warning",))
        self.assertIsNone(translator.failure)


class SecondRequestTests(unittest.TestCase):
    def test_a_passage_asked_for_again_has_its_batch_s_answer(self):
        translator = PagePairTranslator(argparse.Namespace(
            source="en", target="zh-CN", model="fixture", provider="host", workers=1, ignore_cache=True))
        source = ["There is minimal difference", "https://example.org"]
        translator.caller.complete = Mock(return_value={"translations": [{"id": 0, "output": "差异很小"}, {"id": 1, "output": source[1]}]})
        translator.llm_translate(BATCH_MARKER + json.dumps([{"id": number, "input": text} for number, text in enumerate(source)]))
        self.assertEqual(translator.llm_translate("Rules" + SINGLE_MARKER + source[0] + "\n"), "差异很小")
        with self.assertRaisesRegex(AnswerFailure, "as in the paper"):   # BabelDOC then leaves it where it is
            translator.llm_translate("Rules" + SINGLE_MARKER + source[1])
        self.assertEqual(translator.caller.complete.call_count, 1)


class LanguageTests(unittest.TestCase):
    """Running text that came back in the paper's language."""

    PROSE = "The method first sets each {v1} to an empty set, and then it looks for a sink of every {v2} in the graph."
    JAPANESE = "この手法はまず各{v1}を空集合とし、次にグラフの各{v2}のシンクを探す。"
    SHORT = "Use {v3} here."

    def translator(self, *replies, ignore_cache=True):
        translator = PagePairTranslator(argparse.Namespace(
            source="en", target="ja", model="fixture-language", provider="host", workers=1, ignore_cache=ignore_cache))
        translator.caller.complete = Mock(side_effect=[
            {"translations": [{"id": number, "output": output} for number, output in reply.items()]} for reply in replies])
        return translator

    def batch(self, *passages):
        return "Rules" + BATCH_MARKER + json.dumps([{"id": number, "input": text} for number, text in enumerate(passages)])

    def outputs(self, translator, *passages):
        return [row["output"] for row in json.loads(translator.llm_translate(self.batch(*passages)))]

    def kept_answers(self):
        """The cache, in memory."""
        kept = {}
        for name, does in (("get", lambda _, asked: kept.get(asked)), ("set", lambda _, asked, given: kept.update({asked: given}))):
            patcher = patch(f"babeldoc.translator.cache.TranslationCache.{name}", does)
            patcher.start()
            self.addCleanup(patcher.stop)
        return kept

    def test_running_text_is_told_from_what_stays(self):
        english = "The method begins by setting each {v1} to the empty set and goes on to find a sink for each {v2}."
        chinese = "该方法首先将每个{v1}设为空集，然后寻找图中每个{v2}的汇点。"
        reference = "Mandar Joshi, Eunsol Choi, Daniel S Weld, and Luke Zettlemoyer. 2017. Triviaqa: A large scale distantly supervised challenge dataset for reading comprehension."
        address = "<style id='1'>13</style>https://example.org/2018/06/cloud- now-offers-preemptible-pricing-and-global- availability.html and more at example.org"
        for target, passage, answer, wrong in (
            ("ja", self.PROSE, self.PROSE, True),
            ("ja", self.PROSE, english, True),
            ("ja", self.PROSE, chinese, True),
            ("ja", self.PROSE, self.JAPANESE, False),
            ("zh-CN", self.PROSE, chinese, False),
            ("zh-CN", self.PROSE, self.PROSE, True),
            ("de", self.PROSE, self.PROSE, True),
            ("de", self.PROSE, "Das Verfahren setzt zuerst jedes {v1} auf die leere Menge und sucht dann eine Senke für jedes {v2} im Graphen.", False),
            ("ja", "// The area under the curve", "// 曲線下面積", False),
            ("ja", reference, reference, False),
            ("ja", address, address, False),
            ("ja", self.SHORT, self.SHORT, False),
        ):
            with self.subTest(target=target, passage=passage[:20], answer=answer[:20]):
                self.assertEqual(untranslated(passage, answer, target), wrong)

    def test_a_passage_left_in_english_is_asked_for_again_alone(self):
        translator = self.translator({0: self.PROSE, 1: "ここで{v3}を使う。"}, {0: self.JAPANESE})
        self.assertEqual(self.outputs(translator, self.PROSE, self.SHORT), [self.JAPANESE, "ここで{v3}を使う。"])
        self.assertEqual(translator.caller.complete.call_count, 2)
        self.assertNotIn(self.SHORT, translator.caller.complete.call_args.args[0])
        self.assertEqual(translator.retained_count, 0)

    @patch("pagepair.send")
    def test_one_still_in_english_is_counted_and_not_asked_for_again(self, send):
        translator = self.translator(*[{0: self.PROSE}] * 3)
        self.assertEqual(self.outputs(translator, self.PROSE), [self.PROSE])
        with self.assertRaises(AnswerFailure):   # BabelDOC then leaves it where it is
            translator.llm_translate("Rules" + SINGLE_MARKER + self.PROSE)
        self.assertEqual(translator.caller.complete.call_count, 3)
        self.assertEqual((translator.retained_count, translator.validated_count), (1, 0))
        self.assertEqual(send.call_args.args, ("warning",))

    @patch("pagepair.send")
    def test_what_stayed_as_it_was_is_no_answer_to_the_next_run(self, send):
        for passage, bad, good in ((self.PROSE, self.PROSE, self.JAPANESE), (self.SHORT, "ここで使う。", "ここで{v3}を使う。")):
            with self.subTest(passage=passage):
                kept = self.kept_answers()
                first = self.translator({0: bad, 1: "はい。"}, {0: bad}, {0: bad}, ignore_cache=False)
                self.assertEqual(self.outputs(first, passage, "Yes."), [passage, "はい。"])
                self.assertEqual([[row["output"] for row in json.loads(answer)] for answer in kept.values()], [["はい。"]])
                second = self.translator({0: good}, ignore_cache=False)
                self.assertEqual(self.outputs(second, passage, "Yes."), [good, "はい。"])
                self.assertNotIn("Yes.", second.caller.complete.call_args.args[0])
                third = self.translator(ignore_cache=False)
                self.assertEqual(self.outputs(third, passage, "Yes."), [good, "はい。"])

    def test_english_an_earlier_version_kept_is_asked_for_again(self):
        kept = self.kept_answers()
        kept[self.batch(self.PROSE)] = json.dumps([{"id": 0, "output": self.PROSE}])
        self.assertEqual(self.outputs(self.translator({0: self.JAPANESE}, ignore_cache=False), self.PROSE), [self.JAPANESE])
        kept["Rules" + SINGLE_MARKER + self.PROSE] = self.PROSE
        translator = self.translator({0: self.JAPANESE}, ignore_cache=False)
        self.assertEqual(translator.llm_translate("Rules" + SINGLE_MARKER + self.PROSE), self.JAPANESE)
        self.assertEqual(set(kept.values()), {json.dumps([{"id": 0, "output": self.JAPANESE}], ensure_ascii=False), self.JAPANESE})

    @patch("pagepair.send")
    def test_english_an_earlier_version_kept_is_no_answer_when_it_stays_so(self, send):
        kept, alone = self.kept_answers(), "Rules" + SINGLE_MARKER + self.PROSE
        kept[alone] = self.PROSE
        with self.assertRaises(AnswerFailure):
            self.translator({0: self.PROSE}, {0: self.PROSE}, ignore_cache=False).llm_translate(alone)
        self.assertEqual(self.translator({0: self.JAPANESE}, ignore_cache=False).llm_translate(alone), self.JAPANESE)


class DrawingTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.paper = Path(self.folder.name) / "paper.pdf"
        with pymupdf.open() as paper:
            for words in ("the first page", "a second page of words", "the third page here", "and the fourth of them"):
                paper.new_page().insert_text((72, 72), words)
            paper.save(self.paper)
        self.drawing = Drawing(self.paper, {}, self.folder.name, argparse.Namespace(source="en", target="ja"))

    def settled(self):
        self.drawing.asked_at -= 60

    def test_a_passage_is_found_on_its_page(self):
        self.drawing.asked(["a second {v1} page of words", "<style id='1'>and the fourth</style> of them", "{v2}"])
        self.assertEqual(list(self.drawing.pages.values()), [1, 3, 3])

    def test_the_page_read_and_those_after_it_come_first(self):
        self.drawing.reading = 2
        self.drawing.asked(["the first page", "a second page", "the third page", "the fourth"])
        asked = sorted((["the first page"], ["a second page"], ["the third page"], ["the fourth"]), key=self.drawing.order)
        self.assertEqual([one[0] for one in asked], ["the third page", "the fourth", "the first page", "a second page"])
        self.drawing.wanted = {"a second page"}   # what a drawing under way lacks
        self.assertEqual(min(asked, key=self.drawing.order), ["a second page"])

    def test_pages_with_all_their_answers_are_drawn_together(self):
        self.assertIsNone(self.drawing.next_pages())
        self.drawing.asked(["the first page", "a second page", "the third page"])
        self.assertEqual(self.drawing.next_pages(), range(0, 1))
        self.settled()
        self.assertEqual(self.drawing.next_pages(), range(0, 1))
        self.drawing.answered({"the first page": "1", "a second page": "2"})
        self.assertEqual(self.drawing.next_pages(), range(0, 2))
        self.drawing.drawn.update((0, 1))
        self.assertEqual(self.drawing.next_pages(), range(2, 3))
        self.drawing.answered({"the third page": "3"})
        self.assertEqual(self.drawing.next_pages(), range(2, 4))

    def test_a_page_is_not_taken_for_ready_before_its_passages_are_asked_for(self):
        self.drawing.asked(["the first page"])
        self.drawing.answered({"the first page": "1"})
        self.assertEqual(self.drawing.next_pages(), range(0, 1))
        self.settled()
        self.assertEqual(self.drawing.next_pages(), range(0, 4))

    def test_requests_out_at_once_are_the_places_there_are_and_the_first_by_order(self):
        import threading
        turns, asked, going = Turns(1, lambda passages: passages[0]), [], threading.Event()

        def ask(number):
            turns([number], lambda: (asked.append(number), going.wait(5)))

        threads = [threading.Thread(target=ask, args=(number,)) for number in (5, 3, 1, 2)]
        for count, thread in enumerate(threads):
            thread.start()
            while len(turns.waiting) + len(asked) <= count:
                pass
        self.assertEqual(asked, [5])
        going.set()
        for thread in threads:
            thread.join(5)
        self.assertEqual(asked, [5, 1, 2, 3])

    def test_a_drawing_waits_for_the_answers_it_lacks(self):
        import threading
        pipe, answers, changed = Mock(), {"one": "一"}, threading.Condition()
        translator = DrawnTranslator(argparse.Namespace(source="en", target="ja", model="", provider="host", workers=1, ignore_cache=True), pipe, answers, changed)

        def told(message):
            self.assertEqual(message, ("wanted", ["two"]))
            threading.Thread(target=self.tell, args=(answers, changed, {"two": "二", "left": "left"})).start()

        pipe.send.side_effect = told
        made = translator.llm_translate(BATCH_MARKER + json.dumps([{"id": 4, "input": "one "}, {"id": 7, "input": "two"}]))
        self.assertEqual(json.loads(made), [{"id": 4, "output": "一"}, {"id": 7, "output": "二"}])
        self.assertEqual(translator.llm_translate("Rules" + SINGLE_MARKER + "one\n"), "一")
        with self.assertRaises(AnswerFailure):
            translator.llm_translate("Rules" + SINGLE_MARKER + "left")

    @staticmethod
    def tell(answers, changed, more):
        with changed:
            answers.update(more)
            changed.notify_all()


class WarmupTests(unittest.TestCase):
    def warm_up(self, file):
        from pagepair import assets, warm_up
        events = []
        names = ("get_doclayout_onnx_model_path_async", "get_font_and_metadata_async", "get_cmap_file_path_async")
        with patch.multiple(assets, **{name: file for name in names}), patch("pagepair.send", lambda event, **values: events.append((event, values))):
            return warm_up(), events

    def test_every_file_is_counted(self):
        async def file(name=None, client=None):
            return name

        code, events = self.warm_up(file)
        self.assertEqual((code, events[-1]), (0, ("finish", {})))
        self.assertEqual(events[-2][1]["percent"], 100)

    def test_no_server_is_said_plainly(self):
        async def file(name=None, client=None):
            raise SystemExit(1)

        code, events = self.warm_up(file)
        self.assertEqual((code, events[-1][0]), (1, "error"))
        self.assertIn("Check the internet connection", events[-1][1]["message"])
        self.assertEqual(events[-1][1]["reason"], "connection")

    def test_a_full_disk_is_not_taken_for_the_connection(self):
        async def file(name=None, client=None):
            raise OSError(28, "No space left on device")

        self.assertIn("No space left", self.warm_up(file)[1][-1][1]["message"])


class SimilarityTests(unittest.TestCase):
    def test_a_scanned_page_is_told_as_scikit_image_tells_it(self):
        # structural_similarity of scikit-image 0.26.0 for these pictures
        noise = numpy.random.default_rng(7).integers(0, 256, (2, 60, 41), numpy.uint8)
        page = numpy.full((60, 41), 255, numpy.uint8)
        page[20:30, 5:30] = 0
        self.assertAlmostEqual(similarity(*noise), 0.01767331667361636, 12)
        self.assertAlmostEqual(similarity(page, noise[0]), 0.0017664912497166072, 12)
        self.assertAlmostEqual(similarity(page, page), 1, 12)


class HostTests(unittest.TestCase):
    def test_replies_reach_their_own_requests_in_any_order(self):
        import io
        import os
        import threading
        from pagepair import Caller
        read, write = os.pipe()
        asked, lock, three = [], threading.Lock(), threading.Event()

        def sent(event, **values):
            with lock:
                asked.append(values["id"])
                if len(asked) == 3:
                    three.set()

        caller = Caller(argparse.Namespace(provider="host"))
        answers = {}

        def ask(number):
            answers[number] = caller.complete(f"request {number}", {}, 0)

        with patch("pagepair.send", sent), patch("pagepair.sys.stdin", os.fdopen(read)):
            threads = [threading.Thread(target=ask, args=(n,)) for n in range(3)]
            for thread in threads:
                thread.start()
            self.assertTrue(three.wait(5))
            with os.fdopen(write, "w") as host:
                # the last asked is answered first
                for identifier in reversed(asked):
                    host.write(json.dumps({"id": identifier, "text": json.dumps([{"id": 0, "output": identifier}])}) + "\n")
                    host.flush()
            for thread in threads:
                thread.join(5)
        self.assertEqual(sorted(answer[0]["output"] for answer in answers.values()), sorted(asked))
        self.assertEqual(len(answers), 3)

    def test_a_closed_host_fails_every_waiting_request(self):
        import os
        from pagepair import Caller
        read, write = os.pipe()
        os.close(write)
        caller = Caller(argparse.Namespace(provider="host"))
        with patch("pagepair.send"), patch("pagepair.sys.stdin", os.fdopen(read)):
            with self.assertRaisesRegex(TranslationFailure, "closed"):
                caller.complete("request", {}, 0)
            with self.assertRaisesRegex(TranslationFailure, "closed"):
                caller.complete("request", {}, 0)


if __name__ == "__main__":
    unittest.main()
