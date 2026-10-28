# -*- coding: utf-8 -*-
"""Helpers for the reorganised worklist: move a row between sections with a new label, and
rebuild the contents, header counts and empty to-do groups from the page itself."""
import html as H
import re


def block(s, i):
    depth = 0
    for m in re.finditer(r"<div\b|</div>", s[i:]):
        depth += -1 if m.group(0) == "</div>" else 1
        if depth == 0:
            return s[i:i + m.end()]
    raise ValueError("unbalanced")


def row_span(h, rid):
    i = h.index(f'id="{rid}">')
    j = h.rfind('<div class="row', 0, i)
    r = block(h, j)
    return j, j + len(r), r


def take(h, rid):
    """Remove a row (and the blank lines around it); return (page, row html)."""
    j, k, r = row_span(h, rid)
    h = h[:j].rstrip(" ") + h[k:].lstrip("\n")
    return h, r


def relabel(r, old_id, new_id, new_lab, *, done=False, prefix="", result=""):
    r = r.replace(f'id="{old_id}">', f'id="{new_id}">', 1)
    r = re.sub(r'<span class="chip ([^"]+)">[^<]*</span>',
               (lambda m: f'<span class="chip {"c-done" if done else m.group(1)}">{new_lab}</span>'), r, count=1)
    if done:
        r = r.replace('<div class="row"', '<div class="row done"', 1)
    if prefix:
        r = r.replace('<div class="t">', '<div class="t">' + prefix, 1)
    if result:
        t_end = r.index("</div>", r.index('<div class="t">')) + len("</div>")
        r = r[:t_end] + '\n      <div class="res"><p>' + result + "</p></div>" + r[t_end:]
    return r


def insert_top(h, section_id, r):
    """Insert a row at the top of the first rows container of a section (or of a to-do group h3)."""
    i = h.index(f'id="{section_id}"')
    k = h.index('<div class="rows">', i) + len('<div class="rows">')
    return h[:k] + "\n\n    " + r + "\n" + h[k:]


def insert_done(h, group_id, r):
    """Append a finished row at the end of its Done group (the groups read oldest first)."""
    i = h.index(f'<h3 id="{group_id}">')
    k = h.index('<div class="rows">', i)
    end = k + len(block(h, k))
    close = h.rfind("</div>", k, end)
    return h[:close].rstrip() + "\n\n    " + r + "\n\n  " + h[close:]


def relink(h, old_id, new_id, new_lab):
    h = re.sub(rf'<a href="#{old_id}">[^<]*</a>', f'<a href="#{new_id}">{new_lab}</a>', h)
    return h.replace(f'href="#{old_id}"', f'href="#{new_id}"')


def _plain(x):
    return H.unescape(re.sub(r"<[^>]+>", "", x)).strip()


def _short(t):
    t = re.sub(r"^(DONE|CLOSED|DECIDED|MERGED|SUPERSEDED|ANSWERED)[^—]*—\s*", "", t)
    t = re.sub(r"\s+—\s+C-\d+$", "", t)
    return H.escape(t if len(t) <= 96 else t[:93].rsplit(" ", 1)[0] + "…")


def _rows(seg):
    out = []
    for m in re.finditer(r'<div class="row[^"]*" id="([a-z]+\d+)">\s*<span class="chip [^"]+">([A-Z]+\d+)</span>.*?<div class="t">(.*?)</div>', seg, re.S):
        out.append((m.group(1), m.group(2), _plain(m.group(3))))
    return out


def drop_empty_groups(h):
    # tempered tokens: each part must stay inside one heading and one note, or the match can run
    # from the first group's heading to a later empty group and swallow everything between
    for m in list(re.finditer(r'\n  <h3 id="(todo-[a-z0-9]+)">(?:(?!</h3>).)*</h3>\n  <p class="hnote">(?:(?!</p>).)*</p>\n  <div class="rows">\s*</div>\n', h, re.S)):
        h = h.replace(m.group(0), "\n", 1)
    return h


def rebuild(h):
    """Contents, header counts, from the rows actually on the page."""
    def sect(sid):
        i = h.index(f'<section id="{sid}"')
        return h[i:h.index("</section>", i)]
    todo = sect("todo")
    groups = [(m.group(1), _plain(m.group(2)), todo[m.end():]) for m in re.finditer(r'<h3 id="(todo-[a-z0-9]+)">(.*?)</h3>', todo)]
    gl = []
    n_todo = 0
    for k, (gid, gname, rest) in enumerate(groups):
        seg = rest[:rest.index('<h3 id="todo-')] if '<h3 id="todo-' in rest else rest
        rs = _rows(seg)
        n_todo += len(rs)
        gl.append(f'<li class="tg"><a href="#{gid}">{gname}</a><ol>' +
                  "".join(f'<li><a href="#{i}"><b>{l}</b> {_short(t)}</a></li>' for i, l, t in rs) + "</ol></li>")
    q, f, d, a = (_rows(sect(s)) for s in ("questions", "brief", "done", "answered"))
    flat = lambda rs: "".join(f'<li><a href="#{i}"><b>{l}</b> {_short(t)}</a></li>' for i, l, t in rs)
    done = sect("done")
    dgroups = [(m.group(1), _plain(m.group(2)), done[m.end():]) for m in re.finditer(r'<h3 id="(done-[a-z0-9]+)">(.*?)</h3>', done)]
    dl = []
    for gid, gname, rest in dgroups:
        seg = rest[:rest.index('<h3 id="done-')] if '<h3 id="done-' in rest else rest
        rs = _rows(seg)
        dl.append(f'<li class="tg"><a href="#{gid}">{H.escape(gname)}</a> <span class="cnt">{len(rs)}</span><ol>' + flat(rs) + "</ol></li>")
    tlabs = sorted(int(l[1:]) for i, l, t in _rows(todo))
    nmeet = len(re.findall(r'<details class="intro"><summary><span class="chip c-key">Notes', h))
    span = lambda rs, p: f"{p}{min(int(l[len(p):]) for _, l, _ in rs)} to {p}{max(int(l[len(p):]) for _, l, _ in rs)}" if rs else "none"
    nread = len(re.findall(r'<details class="intro"', sect("reading"))) if '<section id="reading"' in h else 0
    reading = f'\n    <li><a href="#reading">Reading the findings</a> <span class="cnt">{nread} short introductions</span></li>' if nread else ""
    ftitle = _plain(re.search(r"<h2>(.*?)</h2>", sect("brief"), re.S).group(1))    
    toc = f'''<ol class="toc-top">
    <li><a href="#now">Where things stand</a></li>
    <li><a href="#todo">To do</a> <span class="cnt">{n_todo} items, in priority order (labels keep their number when items move)</span>
      <details open><summary>show the items</summary><ul class="toc-items">{"".join(gl)}</ul></details></li>
    <li><a href="#questions">Open questions</a> <span class="cnt">{len(q)}: what would change a conclusion if it turned out badly</span>
      <details><summary>show the questions</summary><ol class="toc-items flat">{flat(q)}</ol></details></li>{reading}
    <li><a href="#brief">{ftitle}</a> <span class="cnt">{len(f)}, {span(f, "F")}</span>
      <details><summary>show the findings</summary><ol class="toc-items flat">{flat(f)}</ol></details></li>
    <li><a href="#done">Done</a> <span class="cnt">{len(d)}, grouped by line of work, oldest first in each group, each with its result</span>
      <details><summary>show the groups</summary><ul class="toc-items">{"".join(dl)}</ul></details></li>
    <li><a href="#answered">Answered questions</a> <span class="cnt">{len(a)}, newest at the top</span></li>
    <li><a href="#meetings">Meeting notes</a> <span class="cnt">{nmeet} meetings and reviews, what was said</span></li>
  </ol>'''
    i = h.index('<ol class="toc-top">'); j = h.index("</ol>\n  <p class=\"hnote\">Numbering", i)
    h = h[:i] + toc + h[j + len("</ol>"):]
    stats = f'''<div class="strip">
    <div class="stat o"><span class="n">{n_todo}</span><span class="l">To do<br>open items</span></div>
    <div class="stat c"><span class="n">{len(q)}</span><span class="l">Open<br>questions</span></div>
    <div class="stat s"><span class="n">{len(f)}</span><span class="l">Findings<br>{span(f, "F").replace(" to ", "&ndash;")}</span></div>
    <div class="stat d"><span class="n">{len(d)}</span><span class="l">Done<br>with results</span></div>
    <div class="stat"><span class="n">{len(a)}</span><span class="l">Questions<br>answered</span></div>
  </div>'''
    h = re.sub(r'<div class="strip">.*?\n  </div>', stats, h, count=1, flags=re.S)
    return h


def check(h):
    ids = re.findall(r'\bid="([^"]+)"', h)
    dup = {x for x in ids if ids.count(x) > 1}
    assert not dup, dup
    broken = sorted({x for x in re.findall(r'href="#([^"]+)"', h) if x not in set(ids)})
    assert not broken, broken
    assert h.count("<div") == h.count("</div>"), (h.count("<div"), h.count("</div>"))
    for tg in ("p", "li", "a", "td", "tr", "table", "strong", "ol", "ul", "details", "section"):
        assert len(re.findall(r"<%s[ >]" % tg, h)) == len(re.findall(r"</%s>" % tg, h)), tg
