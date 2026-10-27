# Worklist tools

# after
The worklists are HTML artifacts on claude.ai (links in `CONTEXT.md`). They are edited by small
Python scripts rather than by hand, so that labels, links and the contents stay consistent.

## How an update goes

1. Get the current page: the Artifact tool's `read` action on the worklist's URL saves its HTML
   locally. Always start from the published version: Thomas may have edited it or commented.
2. Write a one-off script that opens that file, makes the change with the helpers below, then
   calls `rebuild` and `check`, and writes the file back. `example_update_phase1_todo.py` is a
   full example: it moves five questions to Answered and adds a group of to-do items.
3. Publish the file to the same URL.

## The page's structure

Sections by status: to do (`t`), open questions (`q`), findings (`f`), done (`d`), answered (`a`),
then meeting notes. Each item is a `<div class="row" id="t29">` with a chip label, an optional
`was` line listing every earlier label, a title (`t`), a description (`d`), a result (`res`) and a
meta line (`m`). Done is grouped by line of work, oldest first in each group; Answered is newest
first. A label keeps its number when an item moves within a section; when it finishes it gets the
next free D or A number, and its `was` line records the old one. Numbers are never reused.

## `wl_tools.py`

- `take(h, rid)`: remove a row; returns the page and the row's HTML.
- `relabel(r, old_id, new_id, new_lab, done=..., prefix=..., result=...)`: give a row a new
  label, mark it done, prefix its title (for example "DONE 27 Oct &mdash; "), add a result.
- `insert_done(h, group_id, r)`: append a finished row to its Done group.
- `insert_top(h, section_id, r)`: insert a row at the top of a section (Answered) or to-do group.
- `relink(h, old_id, new_id, new_lab)`: update every link to a row that changed label.
- `drop_empty_groups(h)`, `rebuild(h)`: remove empty to-do groups; rebuild the contents and the
  header counts from the rows on the page.
- `check(h)`: duplicate ids, broken internal links, unbalanced tags. Run it before every publish.

## `htm2tex.py`

Converts fragments of the progress review (HTML) to LaTeX, for the Overleaf version of the review.
