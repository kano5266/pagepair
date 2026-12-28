#!/usr/bin/env python3
"""replay.py <run folder> <out.pdf> [--target zh-CN] [other options of pagepair]: a paper translated again from the answers kept of
an earlier run, asking no model.

The folder holds source.pdf and raw/, a pair of files for each conversation
(what was asked, what was answered). Answers are found by passage, so the prompt and the batches may have changed since. A
passage the run never sent comes back in English and is counted, and the list of terms is the run's own, or empty. What was
asked is written to <out.pdf>.asked, a prompt a line. With --read N the host reads page N from the start and
takes a third of a second to answer, and the pages drawn early are kept in <out.pdf>.pages. Run it with the Python that has BabelDOC."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

BATCH, SINGLE = "\n## Here is the input:\n", "\nNow translate the following text:\n"


def passages(prompt):
    if BATCH in prompt:
        return [(row["id"], row["input"]) for row in json.JSONDecoder().raw_decode(prompt.split(BATCH, 1)[1].lstrip())[0]]
    if SINGLE in prompt:
        return [(0, prompt.split(SINGLE, 1)[1].split("\n\nInstead of plain text")[0])]
    return []


def answer(text):
    return json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip()).strip())


def recorded(raw):
    batches, alone, terms = {}, {}, []
    for asked in sorted(raw.glob("*.asked.jsonl")):
        prompts = []
        for line in asked.read_text().splitlines():
            message = json.loads(line)
            if message.get("type") == "user":
                content = message["message"]["content"]
                prompts.append(content if isinstance(content, str) else "".join(part.get("text", "") for part in content))
        lines = (json.loads(line) for line in asked.with_name(asked.name.replace(".asked", "")).read_text().splitlines())
        for prompt, reply in zip(prompts, [line["result"] for line in lines if line.get("type") == "result" and "result" in line]):
            try:
                value = answer(reply)
            except ValueError:
                continue
            if isinstance(value, dict) and "terms" in value:
                terms = value["terms"]
                continue
            outputs = {row["id"]: row["output"] for row in (value["translations"] if isinstance(value, dict) else value)}
            for number, source in passages(prompt):
                if number in outputs:
                    (batches if BATCH in prompt else alone).setdefault(source.strip(), outputs[number])
    return {**alone, **batches}, terms


def main():
    folder, output, *options = Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:]
    answers, terms = recorded(folder / "raw")
    if "--target" not in options:
        settings = folder / "settings.txt"
        chinese = settings.is_file() and "language: zh" in settings.read_text()
        options += ["--target", "zh-CN" if chinese else "ja"]
    read = None
    if "--read" in options:
        at = options.index("--read")
        read = int(options[at + 1])
        del options[at:at + 2]
    drawn = Path(str(output) + ".pages")
    shutil.rmtree(drawn, ignore_errors=True)
    output.unlink(missing_ok=True)
    worker = subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name("pagepair.py")), str(folder / "source.pdf"), str(output), "--provider", "host",
         "--workers", "8", "--ignore-cache", "--model", "replay", *options],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    if read:
        drawn.mkdir()
        worker.stdin.write(json.dumps({"page": read}) + "\n")
        worker.stdin.flush()
    requests, missing = 0, []
    with open(str(output) + ".asked", "w") as log:
        for line in worker.stdout:
            event = json.loads(line)
            if event["event"] == "model_request":
                requests += 1
                log.write(json.dumps(event["prompt"], ensure_ascii=False) + "\n")
                sources = passages(event["prompt"])
                missing += [source for _, source in sources if source.strip() not in answers]
                rows = [{"id": number, "output": answers.get(source.strip(), source)} for number, source in sources]
                reply = {"translations": rows} if sources else {"terms": terms}
                if read:
                    time.sleep(1 / 3)
                worker.stdin.write(json.dumps({"id": event["id"], "text": json.dumps(reply, ensure_ascii=False)}) + "\n")
                worker.stdin.flush()
            elif event["event"] == "pages":
                shutil.copy(event["file"], drawn)
            elif event["event"] != "progress":
                print(json.dumps(event, ensure_ascii=False))
    print(f"{requests} requests, {len(missing)} passages the run never sent" + "".join(f"\n  {source[:100]!r}" for source in missing))
    return worker.wait()


if __name__ == "__main__":
    sys.exit(main())
