# PagePair

PagePair translates a paper's PDF and keeps its layout: the columns, figures, tables, formulas and links stay where they were.

```sh
pagepair paper.pdf paper.ja.pdf --target ja --model qwen4:latest
```

The translation is made by a model in [Ollama](https://ollama.com) on your computer. Another program can also run PagePair and answer with a model of its own: [HOST.md](HOST.md).

The layout is the work of [BabelDOC](https://github.com/funstory-ai/BabelDOC), which finds the parts of a page and writes the translated PDF. PagePair asks the model, checks each answer, and puts back the links that BabelDOC removes.

## Install

PagePair needs a Mac with Apple silicon and macOS 15 or later. With [Homebrew](https://brew.sh):

```sh
brew install kano5266/tap/pagepair
pagepair --warmup
```

Or with [uv](https://docs.astral.sh/uv/), from the list of packages in the [latest release](https://github.com/kano5266/pagepair/releases/latest):

```sh
uv venv --python 3.12 pagepair
uv pip sync --python pagepair/bin/python --require-hashes pagepair-<version>.txt
pagepair/bin/pagepair --warmup
```

Either takes about 330 MB with its Python. `--warmup` fetches BabelDOC's layout model and fonts, another 350 MB in `~/.cache/babeldoc`. Without it the first paper fetches them.

`pip install .` with Python 3.12 or 3.13 also installs it, with every package BabelDOC asks for, about 700 MB. Intel Macs, Linux and Windows are not tested.

## Use

- `--target` is the language to translate into. Japanese (`ja`), Simplified Chinese (`zh-CN`), Traditional Chinese (`zh-TW`) and Korean (`ko-KR`) have rules of their own. Other languages are translated by the general rules. A small model follows these rules less closely than a large one.
- `--source` is the paper's language, English (`en`) when not given.
- `--model` names a model you have in Ollama, and `--ollama-url` another Ollama than this computer's.
- `--pages 1-3` translates a range.
- `--workers 4` sends up to 4 requests at once, 8 at most.
- `--ignore-cache` asks the model for everything again.

The output file must be new. Answers are kept in BabelDOC's cache, so a run that was stopped goes on from where it was.

When a model changes a formula or a style mark, or leaves running text untranslated, PagePair asks again for that paragraph. If the answer is still wrong, the paragraph stays in the paper's language, and the last line counts such paragraphs (`retained`). It is not kept as an answer, so the next run asks for it again.

## What it does to a paper

Some of a paper stays as it is:

- Tables and figures, whose captions are translated. BabelDOC joins the cells of a row into one line, so a translated row cannot be put back over its columns.
- The authors' names, places and addresses, between the paper's title and a heading that begins with Abstract. A first page with no such heading has them translated.
- The reference list, from a heading that names it (References, Bibliography, Literature Cited, Works Cited) to the next heading or the end. A list with no heading is not found and is translated.
- A program's listing, and in an algorithm the step numbers, the keywords and the steps that are only a formula.

PagePair takes them from the page: it tells BabelDOC that these places are displayed equations, which BabelDOC leaves alone and never sends.

An algorithm is translated step by step, each step and each comment on its own line. It is known by its numbered steps or a heading such as "Algorithm 1", and by keywords at the start of its lines. A comment that goes on to a second line under its step stays as it is.

A link goes with its words to where they are now. One whose place is not sure is left out, since it would lead somewhere else.

PagePair needs a PDF whose text can be selected, so not a plain scan.

## Work on it

```sh
python3.12 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python -m unittest
```

`replay.py <run folder> <out.pdf>` translates a paper again from the answers kept of an earlier run and asks no model: a folder with `source.pdf` and `raw/`, a pair of files for each conversation. With `--read N` it also keeps the pages a host would be shown early.

`release.sh` makes what a release holds, from `uv.lock`: the package, the list uv installs from, and the Homebrew formula.

## Licence

PagePair is licensed under the GNU Affero General Public License, version 3 only ([LICENSE](LICENSE)), as BabelDOC is under the AGPL. The packages it installs, the fonts and the layout model come from their own makers, under their own licences.
