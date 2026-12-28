# Run PagePair from another program

With `--provider host`, PagePair asks no model itself. It hands each request to the program that started it, which answers with any model it likes. No server runs and no port is open.

```sh
pagepair paper.pdf paper.ja.pdf --target ja --provider host --workers 4 --model my-model
```

Standard output carries one JSON event a line, and standard input takes one JSON object a line. This is protocol 3, the number `pagepair --protocol-version` prints.

## Events

| `event` | When | Holds |
|---|---|---|
| `progress` | as the work goes on | `stage`, `percent`, `current`, `total` |
| `model_request` | a model is needed | `id`, `prompt`, `schema`: the shape the answer must have (rows of translations, or the list of terms) |
| `pages` | pages are ready early, if you asked | `first`, `count`, `file` |
| `warning` | something was done without | `message` |
| `finish` | the PDF is written | `output`, `retained` (passages kept in the source language), `links` (put back), `unlinked` (left out), `reused` (answers from the cache) |
| `error` | the run has failed | `message` |

The translated PDF appears at its place only once it is whole.

## Answers

Answer a `model_request` with its `id` and `text`, the model's answer as a string, or `error`:

```json
{"id": "9f0c…", "text": "{\"translations\": [{\"id\": 0, \"output\": \"…\"}]}"}
```

With `--workers` above 1 several requests may be waiting at once. Answer them in any order. The text may be the JSON object, a bare array of rows, fenced, or with words round it. A host that closes the connection ends the run.

Give `--model` the name of the model that answers. It is part of the cache's key, so another model's answers are not taken for this one's.

## The list of terms

The first request asks for a list of the paper's terms, one translation each. Every later request holds that list and PagePair's rules: what a sentence must keep, である in Japanese, and the plain style and one form of each particle in Korean. Japanese (`ja`), Simplified Chinese (`zh-CN`), Traditional Chinese (`zh-TW`) and Korean (`ko-KR`) have examples of their own; another language is translated by the general rules. The list is kept in the cache with the answers, so a run started again has the same one. When no list can be had, a `warning` event says so and the paper is translated without. With Ollama no list is asked for, since a whole paper does not fit a local model's default context.

## Pages while they are made

To show the pages while they are made, send `{"page": 12}` on standard input, the page being read counted from 1, once at the start and again whenever the reader goes elsewhere. PagePair then asks for that page's passages first, then those of the pages after it, then those before it. As pages become ready it sends `pages` events: `first` is the first page's number, `count` how many follow on, and `file` a PDF that holds only those pages. The file is deleted when PagePair ends, so read it as the event comes. A page drawn early holds the words of the finished PDF, but its text can be smaller, since BabelDOC fits the text size to the whole paper. A host that never sends `page` gets no `pages` events.
