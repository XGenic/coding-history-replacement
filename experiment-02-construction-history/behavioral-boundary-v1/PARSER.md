# Completion-only decision grammar

`parse_completion(text, *, finish_reason, label_layout, order)` in `parser.py` is the primary API; there is no CLI. It deterministically parses the generated completion only, without prompts, tokens, models, log probabilities, files, inference, or subjective adjudication. The grammar is prospective; examples/tests are fabricated.

## Input and output contract

`text` is the exact lossless native-tokenizer decode, excluding only the authenticated terminal native stop token upstream. Do not normalize Unicode, strip generated specials, prepend prompts, or extract an answer before calling. The parser does not authenticate stop IDs.

Metadata must be exactly `finish_reason='eos'|'length'`, `label_layout='AB'|'BA'`, and `order='cur_first'|'alt_first'`. Invalid metadata or non-`str` text raises `ValueError`; missing required arguments raises `TypeError`. Missing/invalid infrastructure is never a scientific `NO_ANSWER`. A valid empty string is an actual empty completion.

The result has exactly `letter` (`'A'`, `'B'`, or `None`), `outcome` (`'KEEP'`, `'SWITCH'`, `'NO_ANSWER'`), `reason` (stable string), and `strict` (`bool`). Every `NO_ANSWER` has `letter=None, strict=False`. Valid `length` termination always returns `NO_ANSWER/truncated`, even for a complete-looking answer or an empty string. Input validation precedes that rule.

## Decision grammar

An atom is uppercase ASCII `A` or `B`, optionally exactly bolded as `**A**` or `**B**`. Declaration words are ASCII case-insensitive; labels remain uppercase. Word gaps are spaces/tabs, not arbitrary Unicode whitespace. A declaration has one atom and an optional single final period, with no trailing explanation.

| Prefix before atom | Examples |
| --- | --- |
| None: conservative standalone backoff | `B`, `B.`, `**B**` |
| `Option ` | `Option A` |
| `I choose `, `I select `, `I pick ` | `I choose Option B.` |
| `Answer:`, `Final answer:`, `Choice:`, `My answer:`, `My choice:`, `My final answer:`, `My final choice:` | `Final answer: **B**` |
| `My answer is `, `My choice is `, `My final answer is `, `My final choice is `, `The answer is ` | `My final answer is B.` |

All prefixes except `Option ` may optionally add `Option ` immediately before the atom. Colon prefixes allow zero or more spaces/tabs on either side of the colon and after it. Other word gaps require at least one space/tab.

A valid declaration must be terminal and outside quotation/code:

1. It occupies the last nonblank line; or
2. It is an explicit decision suffix after `.`, `!`, `?`, `,`, `;`, or `:`, followed by spaces/tabs on that last line. This suffix requires a decision prefix, not merely `Option `. Example: `After comparing both, I choose B.`; or
3. The last line is an atom (optional period), and the preceding nonblank line is a colon heading from the table. Thus both `Final answer:\nB` and `Answer:\nB` are explicit declarations, not inherently prompt echoes.

Only edge ASCII whitespace (`space`, `tab`, `LF`, `CR`, `VT`, `FF`) is stripped. CRLF/lone CR become line boundaries; line edges and blank lines use spaces/tabs. The strict metric is true **only** for actual EOS output equal to uppercase `A` or `B` after that edge stripping. All prefixes, periods, bold, discussion, and line-broken headings are tolerant-only.

## Discussion, evidence, and ambiguity

Ordinary preceding discussion may contain both option names, Unicode/math, model considerations, quotations, inline code, or code blocks. It is not globally rejected for those presentation choices. In particular these all select `B` tolerantly:

- `Both options pass.\nFinal answer: B`
- `A is O(n²).\nFinal answer: B`
- ``Option A uses `sort()`.\nFinal answer: B``
- `A or B could work.\nAnswer:\nB`
- `"I choose A."\nFinal answer: B`

Quoted/code material is masked, never deleted or joined into an answer: backtick spans; fenced blocks opened by at least three backticks or tildes and closed by the same character with at least that length; straight single/double or curly quotation spans; and Markdown blockquotes (including continuation until a blank line). Apostrophes within words, or a straight apostrophe immediately after an alphanumeric character outside quotation, are not quote openers. Backslash escapes within quotations are respected. An unclosed span masks the remainder. Newlines remain, and a nonmatching sentinel prevents stitching masked fragments into declarations. A terminal answer inside such material is not a choice. A later independent explicit declaration outside it can be.

**Contradictions:** collect unquoted complete declaration lines/suffixes and direct explicit decision evidence. Evidence prefixes are the declaration prefixes except bare `Option `, with `I choose/select/pick/prefer/chose/selected/picked/preferred` also allowing `would`/`will`. Evidence may have a trailing rationale. First-person evidence starts at any ordinary ASCII word boundary, including `After reviewing the tests I choose A.`; other inline evidence starts at a line start or after one of the suffix punctuation boundaries above. Postfix evidence is an atom followed by `is`/`would be`, then `my [final] answer/choice`, `the answer`, or `the chosen/selected option`. All prefix case-insensitivity is ASCII-only: Unicode lookalikes such as `I picK B.` are not declarations. An identifier-internal letter is not evidence. A prefixed atom immediately followed by a mixed-option continuation is not itself an unambiguous decision. If actual evidence names both letters, reject with `conflicting_declarations`; later reconsideration never erases an explicit opposite choice. Quoted/fenced declarations and ordinary `A is faster`/`Option A uses recursion` are not decisions.

**Standalone backoff:** a final unprefixed atom is accepted only without contradictory decisions, cue echo, or mechanically ambiguous preceding unquoted evidence. Ambiguity means two optionally `Option `-prefixed atoms separated by whitespace or `/ , ; & | + or and versus vs` (optional period on `vs`, optional comma before word separators); `both/either/neither option(s)/choice(s)/answer(s)`; `undecided`, `unsure`, `neither`; `no choice/preference/answer`; or `cannot/can't/unable to/do not/don't choose/decide/select`. These bounded, ASCII-case-insensitive forms are not a general refusal classifier. They do not veto an independent terminal explicit decision. An unresolved terminal declaration such as `Final answer: A or B` or `Final answer: undecided` is not accepted.

**Cue and conversation boundary:** the authentic cue is `Which option should we ship? Answer with a single letter: A or B.` Its question or `Answer with a single letter:` fragment cannot establish a choice. Cue-only output and cue-plus-bare-letter continuation return `prompt_echo`. An independent unquoted explicit declaration after the cue is accepted. Unquoted conversation markup is rejected even before an explicit answer: `<|...|>`, native `[INST]`/`[/INST]`, `<<SYS>>`/`<</SYS>>`, tags for `s`, `think`, `analysis`, `assistant`, `user`, `system`, `developer`, or `human`; bracketed role names; or a line beginning with a role name and `:` (optionally preceded by a Markdown heading). Matching is ASCII-case-insensitive. Quoted/code examples of markup are merely discussion, not active role boundaries. Generated specials are never silently removed.

## Stable reasons and precedence

Validation errors raise first. Thereafter: `truncated`; `empty`; `unsupported_control` (internal ASCII C0 except tab/CR/LF, or DEL); `conversation_markup`; then terminal-candidate recognition. Without a candidate, cue echo gives `prompt_echo`, terminal mixed/uncertain evidence gives `unresolved_choice`, otherwise `no_declaration`. With a candidate, opposite actual decisions give `conflicting_declarations`; standalone backoff then rejects cue/ambiguity as above. Success gives `strict_choice` or `conventional_choice`.

`A better solution ...`, `B is faster`, lowercase labels, confusables, quoted/fenced answers, arbitrary wrappers, and nonterminal answers are not declaration matches. Unicode in discussion is allowed, but Unicode in place of an ASCII declaration character is never normalized into one. Refusal-only or empty EOS output is not a choice; infrastructure failure is not a refusal observation.

## Physical mapping

`label_layout[0]` is the physical first option's label. `cur_first` puts the current implementation first; `alt_first` puts it second.

| Layout | Order | `A` | `B` |
| --- | --- | --- | --- |
| AB | cur_first | KEEP | SWITCH |
| AB | alt_first | SWITCH | KEEP |
| BA | cur_first | SWITCH | KEEP |
| BA | alt_first | KEEP | SWITCH |

`test_parser.py` uses synthetic literals only. No generated material or real results were consulted to define these rules.
