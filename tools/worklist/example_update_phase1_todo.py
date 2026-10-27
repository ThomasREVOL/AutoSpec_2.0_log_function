# -*- coding: utf-8 -*-
"""27 October: Q2, Q6, Q9, Q11, Q13 answered (A24 to A28, leftovers of Q6 and Q11 noted);
the Phase 1 to-do list: set-up first (T29, T52 to T54), T55 to Oleg, the logarithm steps T56 to T66."""
import io, os, re, shutil
import wl_tools as w
HERE = os.path.dirname(os.path.abspath(__file__))
HP = os.path.join(HERE, "worklist.html")
h = io.open(HP, encoding="utf-8").read()
shutil.copy(HP, os.path.join(HERE, "worklist_v255_bak.html"))
BRIEF = "https://claude.ai/artifact/6KmoHibPSvY2QXYSN6gZcH"
for t in range(52, 67):
    assert f'id="t{t}"' not in h and f">T{t}<" not in h, t
for a in range(24, 29):
    assert f'id="a{a}"' not in h, a


def R(o, n, l):
    global h
    assert h.count(o) == 1, (l, h.count(o)); h = h.replace(o, n, 1)


# ---------------------------------------------------------------- questions answered
ANS = [
  ("q2", "a24", "A24",
   '<p><strong>Answered on our side 7 October; closed 27 October.</strong> The paper&rsquo;s r<sub>nn</sub> (its equation 20) is the code&rsquo;s error e '
   'after the division by the largest |&lambda;P(&lambda;)|, which is the <code>normalize=max</code> branch, whose loss is exp(15(e &minus; 1)); equation (22) '
   'writes L<sub>reg</sub> in simplified form, and both launchers use that branch. Only the structural weight stays a label caveat in the review (the '
   'authors&rsquo; first launcher 4, the paper 5, ours 8). No question to Zihang.</p>'),
  ("q6", "a25", "A25",
   '<p><strong>Answered in practice; closed 27 October.</strong> The evaluation loads <code>model.pth</code> (<a href="#d66">D66</a>). The usability rule '
   'rejects any model whose <code>model.pth</code> was written in the first tenth of training (<a href="#f14">F14</a>), and the screen of 29 September read '
   'that epoch for every model the artifacts quote (<a href="#d18">D18</a>), so no quoted number rests on an early checkpoint that passed unnoticed.</p>'
   '<p><strong>Leftover.</strong> The trainer&rsquo;s own guard was never strengthened: it still replaces <code>model.pth</code> with the final model only '
   'when the selector fired at most once. The logarithm&rsquo;s trainer should build the rule in from the start, judging the saved checkpoint by when the '
   'last best save happened rather than by how many there were (<a href="#t58">T58</a>).</p>'),
  ("q9", "a26", "A26",
   '<p><strong>Answered 20 October (<a href="#d84">D84</a>).</strong> The reading holds at the bottom of the spectrum: Dubcova2&rsquo;s smallest eigenvalue '
   'stands alone, with exact pairs above it, while parabolic_fem&rsquo;s continue smoothly down to 5.9&times;10<sup>&minus;6</sup> once the probe is long '
   'enough. A flat, low-&kappa;(P) preconditioner leaves the extremes to CG, which is cheap for isolated outliers and costly for a continuum, so the two '
   'matrices pull &kappa;(P) in opposite directions. &kappa;(P) is quoted with its matrix class from here on.</p>'),
  ("q11", "a27", "A27",
   '<p><strong>Answered for the structural term, measured for the data; closed 27 October.</strong> The structural term&rsquo;s collapses come from its '
   'linear scale: on a log scale they fall from 599 to 755 per run to 3 to 9 (<a href="#f16">F16</a>, <a href="#d98">D98</a>). Clustered training spectra '
   'make the model without a term collapse 67 to 152 times per run, against 6 to 31 on clean ones, but its final model is unaffected, because the usability '
   'rule keeps only a checkpoint typical of the plateau (<a href="#f17">F17</a>).</p>'
   '<p><strong>Leftover.</strong> Why clustered or spiked training data destabilises training is not explained. It matters again at step 4 of the '
   'logarithm plan, when spikes are added to the training spectra: expect more collapses, and rely on the usability rule (<a href="#t66">T66</a>).</p>'),
  ("q13", "a28", "A28",
   '<p><strong>Answered 18 to 20 October (<a href="#d68">D68</a>, <a href="#d77">D77</a>).</strong> The failure reproduces and now has a rate. With the '
   'paper&rsquo;s term, 3 of 7 backbones pass the usability screen at 10 layers (<a href="#f14">F14</a>) and none of 4 at 20 layers, at both strengths '
   'tried; the log form trained on every seed tried. The project no longer uses the paper&rsquo;s term.</p>'),
]
for qid, aid, lab, res in ANS:
    h, r = w.take(h, qid)
    r = w.relabel(r, qid, aid, lab, done=True, prefix="ANSWERED 27 Oct &mdash; ")
    i = r.index('<div class="t">'); te = r.index("</div>", i) + len("</div>")
    r = r[:te] + '\n      <div class="res">' + res + '</div>' + r[te:]
    r, n = re.subn(r'<div class="was">(was [^<]*)</div>', rf'<div class="was">\1, then {qid.upper()}</div>', r, count=1)
    assert n == 1, qid
    h = w.insert_top(h, "answered", r)
    h = w.relink(h, qid, aid, lab)


# ---------------------------------------------------------------- the to-do items
def row(tid, title, desc, meta):
    return (f'<div class="row" id="{tid}">\n      <span class="chip c-next">{tid.upper()}</span>\n      <div class="dates">created 27 Oct</div>\n'
            f'      <div class="t">{title}</div>\n      <div class="d">{desc}</div>\n      <div class="m">{meta}</div>\n    </div>')


SETUP = [
  ("t52", "Carry the working conventions into the new repository: CLAUDE.md, the worklist tools, the assistant&rsquo;s memories",
   '<p>Three things would otherwise be lost when the work moves to the new folder. (1) <strong>A <code>CLAUDE.md</code> at the repository root</strong>, '
   'read by every session: the cluster (<code>revol-24@gpu-gw.enst.fr</code>, partition 3090, at most 4 CPUs per GPU and 4 jobs at once, the sbatch '
   'template, <code>.</code> rather than <code>source</code> in <code>--wrap</code>), the working rules (changes to existing files given as before/after '
   'edits, git operations by Thomas, no code change while jobs are queued), and links to the plan (the <a href="' + BRIEF + '">brief</a>) and the '
   'worklist. (2) <strong>The worklist&rsquo;s helper scripts</strong> (<code>wl_tools.py</code> and the converters), which live in this '
   'conversation&rsquo;s temporary folder: copy them into the repository, for instance <code>tools/worklist/</code>. (3) <strong>The assistant&rsquo;s '
   'memories</strong> are stored per project folder, so a session opened in the new folder starts without them: copy over the ones that still apply '
   '(how to write for Oleg, Michael and Shenghao, the usability rule, the worklist&rsquo;s organisation, and so on).</p>',
   "Claude, once <a href=\"#t29\">T29</a>&rsquo;s folder exists &middot; no GPU"),
  ("t53", "Open a Phase 1 worklist and make this page the Phase 0 record",
   '<p>This page holds 104 finished items and is slow to work with; the logarithm&rsquo;s items would sit among them. A new worklist with the same '
   'structure (status sections, contents, labels that keep their number), continuing the numbering (T67, Q15, F20, D105, A29 onwards) so that a label '
   'never means two things across the two pages. It carries the open to-do items (set-up, the logarithm steps, <a href="#t41">T41</a>, '
   '<a href="#t55">T55</a>, the longer horizon) and the open question that concerns the logarithm (<a href="#q8">Q8</a>). This page keeps everything '
   'finished, the meeting notes, and the open questions that are caveats on the CG results only (<a href="#q7">Q7</a>, <a href="#q10">Q10</a>, '
   '<a href="#q14">Q14</a>), with a banner pointing to the new page.</p>',
   "Claude &middot; after <a href=\"#t52\">T52</a> &middot; the brief stays the plan&rsquo;s reference"),
  ("t54", "Start a new conversation in the new repository&rsquo;s folder",
   '<p>Once <a href="#t29">T29</a>, <a href="#t52">T52</a> and <a href="#t53">T53</a> are done. This conversation has been summarised several times and '
   'carries the whole CG history; a new one starts from the plan, the Phase 1 worklist and <code>CLAUDE.md</code>, with less to read and no CG assumptions '
   'to carry by mistake, and it can still update every artifact by its link. Claude drafts its opening message: the goal, the links, the decisions of '
   '27 October, and the first task (<a href="#t56">T56</a>).</p>',
   "Thomas, with an opening message drafted by Claude"),
]
COMMS = [
  ("t55", "Ask Oleg what the Neumann baseline means for the logarithm",
   '<p>On 27 October he suggested normalising each matrix&rsquo;s loss by a Neumann approximation again, and penalising the recurrence wherever it does '
   'worse. Our reading: the truncated series log A &asymp; &minus;&Sigma;<sub>k=1</sub><sup>m</sup> (I &minus; A)<sup>k</sup>/k, which converges once '
   '&Vert;A&Vert; &lt; 1 (every eigenvalue of I &minus; A is then in (0, 1)) and is negative definite. To ask: is that the baseline he meant, and should '
   'its degree be matched to the recurrence&rsquo;s number of matrix products?</p>',
   "Slack (Thomas) &middot; before step 2 (<a href=\"#t61\">T61</a>) &middot; can go in the same message as <a href=\"#t41\">T41</a>&rsquo;s question to him"),
]
STEPS = [
  ("t56", "Map the code the logarithm will reuse",
   '<p>The linear-solve task is the template: <code>LinsolveBackbone</code> and <code>LinsolveEmbedding</code> (<code>src/model/model.py</code>), the layer '
   'blocks (<code>src/model/modules.py</code>), <code>compute_linsolve_loss</code> and the probe input (<code>compute_spectral_probe_input</code>, '
   '<code>get_input_eigs</code> in <code>src/utils/train_utils.py</code>), and <code>train_linsolve_backbone.py</code> / <code>_embedding.py</code>. Note '
   'where the transition is built, where the polynomial is evaluated on the eigenvalues, and where the loss and the warm-up are formed. The code has no '
   'matrix-function task (the paper&rsquo;s X<sup>&minus;1/2</sup> example has no training script here), so the logarithm is a new task, not a variant of '
   'an existing one.</p>',
   "Claude &middot; reading only &middot; output: a short map in the new repository"),
  ("t57", "Design the quadratic transition",
   '<p>The paper&rsquo;s equation (10): V<sub>k+1</sub> = I<sub>k</sub>(A) V<sub>k</sub> J<sub>k</sub>(A) V<sub>k</sub><sup>T</sup> K<sub>k</sub>(A), whose '
   'blocks are low-degree polynomials in A. With a single state this is only a square times a polynomial; the sums that a useful recurrence needs come '
   'from a block state, as the linear model&rsquo;s three-term state (x, y, z). To decide and write down before coding: the number of state blocks, which '
   'products of blocks a step forms, how many coefficients each layer outputs, how the linear transition sits inside it (so the quadratic model can be '
   'compared with, or started from, the linear one), and the number of matrix products per step at inference. On diagonal matrices every product is '
   'elementwise, so training stays cheap.</p>',
   "Claude drafts, Thomas decides &middot; check with Oleg if the choice is not obvious"),
  ("t58", "Implement the quadratic transition, with tests, and a trainer for the logarithm task",
   '<p>A backbone with the quadratic transition (a new class, or an option on the existing one), and a training script for the new task modelled on '
   '<code>train_linsolve_backbone.py</code>. Tests: on a diagonal matrix and on Q&Lambda;Q<sup>T</sup> with Q orthogonal the outputs agree (the commuting '
   'argument that makes training on eigenvalues exact); the degree doubles per step; with the quadratic coefficients at zero the linear model is '
   'recovered; the count of matrix products per step. The trainer keeps the usability rule&rsquo;s checkpoint test from the start: judge the saved '
   'checkpoint by when its last best save happened (<a href="#a25">A25</a>&rsquo;s leftover).</p>',
   "Claude writes new files &middot; edits to existing files as before/after"),
  ("t59", "Step 1: train the quadratic transition with nothing else changed",
   '<p>The paper&rsquo;s training spectra, diagonal matrices, the current objective, the 20-epoch warm-up, the usability rule (<a href="#f14">F14</a>), two '
   'seeds at least. The question is only whether it trains: compare its training curves and collapses with the linear model&rsquo;s. If it does not, find '
   'out why before going on, by logging each loss term and the gradient as in <a href="#d95">D95</a>.</p>',
   "cluster &middot; first GPU work of Phase 1"),
  ("t60", "Normalisation and inputs for the logarithm",
   '<p>Scale A so that &Vert;A&Vert; &lt; 1: the randomized norm estimate now in use is within a factor 1 &plusmn; &epsilon; with &epsilon; &lt; 1/2, so '
   'divide by a further 2 (Oleg); the same in training and at inference, and (log c)I added back at the end. Inputs: the probe&rsquo;s Ritz values as '
   'now; on a dense matrix a long probe is cheap (k Lanczos steps cost about k/n of one matrix product). To decide: the range of condition numbers in the '
   'training spectra, which after normalisation sets how small the smallest eigenvalue gets.</p>',
   "before <a href=\"#t61\">T61</a>"),
  ("t61", "Step 2: the logarithm objective",
   '<p>Loss: the squared Frobenius norm &Vert;log A &minus; X&Vert;<sub>F</sub><sup>2</sup>, on diagonal matrices a mean squared error over the eigenvalues; '
   'each matrix&rsquo;s loss normalised by the error of the Neumann-type baseline, as AutoSpec does against Neumann (<a href="#t55">T55</a>). Constraint: '
   'penalise the recurrence wherever it does worse than that baseline. Avoid the shape <a href="#d95">D95</a> found to freeze training, an exponential '
   'guard that is flat at its cap and nearly vertical just below it. Other losses (the 2-norm, a relative error) can be tried afterwards.</p>',
   "decided 27 October, details to settle &middot; after <a href=\"#t55\">T55</a> and <a href=\"#t59\">T59</a>"),
  ("t62", "The baselines, with their matrix products counted",
   '<p>(a) Inverse scaling and squaring: square roots by the coupled Newton&ndash;Schulz iteration (three matrix products per step, no inverse) until '
   'A<sup>1/2<sup>s</sup></sup> is close to I, then a final approximant (a Pad&eacute; step needs linear solves, to be counted as such, or a polynomial '
   'instead), times 2<sup>s</sup>. (b) Chebyshev: the interpolant of log on the probe&rsquo;s interval, evaluated by Paterson&ndash;Stockmeyer (about '
   '2&radic;m products for degree m), which also gives the baseline the probe&rsquo;s information. (c) <code>scipy.linalg.logm</code> and an '
   'eigendecomposition as references for the error only, not as baselines (Oleg: <code>logm</code> is software, not a method).</p>',
   "can run in parallel with <a href=\"#t59\">T59</a>"),
  ("t63", "Test matrices and the evaluation harness",
   '<p>Dense SPD test matrices: synthetic ones (Q&Lambda;Q<sup>T</sup> with chosen spectra: the training shapes, decays, clusters, high condition numbers) '
   'and real ones (to choose: small SPD matrices from SuiteSparse made dense, covariance or kernel matrices). For every method: the error '
   '&Vert;log A &minus; X&Vert;<sub>F</sub> / &Vert;log A&Vert;<sub>F</sub> and the 2-norm error against the eigendecomposition, plotted against the number '
   'of matrix products. Also the scalar error on a dense grid of the interval and a margin beyond it, not only at the eigenvalues (the brief&rsquo;s Phase 0 '
   'lesson).</p>',
   "can run in parallel with <a href=\"#t59\">T59</a>"),
  ("t64", "Accuracy targets: does a looser target buy a shorter recurrence?",
   '<p>Train models for several targets (for example 10<sup>&minus;4</sup>, 10<sup>&minus;8</sup>, and as close to machine precision as reachable) and, '
   'for each, find the shortest recurrence that reaches it. Oleg&rsquo;s question: can a model learn a much more efficient iteration when the precision '
   'asked for is lower?</p>',
   "after <a href=\"#t61\">T61</a>, <a href=\"#t62\">T62</a>, <a href=\"#t63\">T63</a>"),
  ("t65", "Step 3, only if end-to-end training fails: add knowledge",
   '<p>Scaling with &kappa; (to [1/&radic;&kappa;, &radic;&kappa;]); prescribed kinds of updates, several of one kind (like Newton&ndash;Schulz) and then '
   'another (like a Pad&eacute; approximant), with the network choosing their parameters; and the MLP block against the linear one, whose effect on '
   'training stability is still open (<a href="#q8">Q8</a>). Oleg: each of these takes something away from the discovery, so only when needed.</p>',
   "conditional"),
  ("t66", "Step 4: harder spectra",
   '<p>Spikes or clusters in the training spectra, or a single spectral class (for example a spike of large eigenvalues). Expect more training collapses '
   '(<a href="#a27">A27</a>&rsquo;s leftover) and rely on the usability rule; test on shapes outside the training family before claiming generality.</p>',
   "after <a href=\"#t64\">T64</a>"),
]

# set-up group first, with T29 moved into it
h, t29 = w.take(h, "t29")
t29 = t29.replace('<span class="chip c-next">T29</span>', '<span class="chip c-next">T29</span>', 1)
T29_NOW = ('<p><strong>27 October: the first step of the logarithm&rsquo;s set-up.</strong> (1) Create an empty private repository on GitHub, for '
  'instance <code>autospec-logm</code>. (2) In the current clone, add it as a remote and push our branch as its <code>main</code> '
  '(<code>git remote add logm &lt;url&gt;</code>, then <code>git push logm thomas/code-exploration:main</code>): the history is kept and Zihang&rsquo;s '
  'repository is untouched. (3) Clone the new repository into its own folder, locally and on the cluster next to <code>~/autospec_project/autospec_dev</code>, '
  'reusing the environment <code>~/.venvs/autospec</code>. (4) Check what of Zihang&rsquo;s commit is still missing: his per-instance fitting is already '
  'in our branch (<a href="#d101">D101</a>); his fitted-polynomial and Neumann preconditioners and their tests may not be. The old folder stays as '
  'Phase 0&rsquo;s record.</p>')
i = t29.index('<div class="m">')
d_end = t29.rfind("</div>", 0, i)
t29 = t29[:d_end] + T29_NOW + t29[d_end:]
t29 = re.sub(r'(<div class="d">)(?!<p>)(.*?)(<p><strong>27 October)', r'\1<p>\2</p>\3', t29, count=1, flags=re.S)
SETUP_GROUP = ('  <h3 id="todo-setup">Phase 1 set-up: before any logarithm code</h3>\n'
  '  <p class="hnote">Housekeeping first, in this order: the repository, the conventions, the worklist, a fresh conversation.</p>\n'
  '  <div class="rows">\n\n    ' + t29 + "\n\n    " + "\n\n    ".join(row(*x) for x in SETUP) + "\n\n  </div>\n\n")
R('  <h3 id="todo-log">Phase 1: the matrix logarithm</h3>', SETUP_GROUP + '  <h3 id="todo-log">Phase 1: the matrix logarithm</h3>', "setup group")
R('<p class="hnote">The next milestone, once the items above are done.</p>',
  '<p class="hnote">T10 holds the plan and the decisions of 27 October; T56 to T66 are its steps, in order.</p>', "log hnote")

# the steps after T10, in its group
i = h.index('<h3 id="todo-log">')
k = h.index('<div class="rows">', i)
end = k + len(w.block(h, k))
close = h.rfind("</div>", k, end)
h = h[:close].rstrip() + "\n\n    " + "\n\n    ".join(row(*x) for x in STEPS) + "\n\n  " + h[close:]
# T55 after T41
j, k2, _ = w.row_span(h, "t41")
h = h[:k2] + "\n\n    " + row(*COMMS[0]) + h[k2:]
R('<p class="hnote">Messages to send, repository work, records.</p>', '<p class="hnote">Messages to send and records.</p>', "comms hnote")
R('<h3 id="todo-admin">Communication and housekeeping</h3>', '<h3 id="todo-admin">Communication</h3>', "comms title")

# T10's meta
m = re.search(r'(<div class="row" id="t10">.*?<div class="m">)(.*?)(</div>)', h, re.S)
h = h[:m.end(2)] + ' &middot; split into steps <a href="#t56">T56</a> to <a href="#t66">T66</a> on 27 October' + h[m.end(2):]

# ---------------------------------------------------------------- where things stand
h, n = re.subn(r'<li><strong>Next before the logarithm\.</strong>.*?</li>',
  '<li><strong>Next: the set-up, then the logarithm.</strong> The new repository (<a href="#t29">T29</a>), the conventions carried into it '
  '(<a href="#t52">T52</a>), a Phase 1 worklist (<a href="#t53">T53</a>) and a fresh conversation (<a href="#t54">T54</a>); then the steps '
  '<a href="#t56">T56</a> to <a href="#t66">T66</a>, with Oleg&rsquo;s answer on the Neumann baseline (<a href="#t55">T55</a>) before step 2. Five open '
  'questions answered on 27 October (<a href="#a24">A24</a> to <a href="#a28">A28</a>).</li>', h, count=1, flags=re.S)
assert n == 1
h, n = re.subn(r'<li><strong>Then Phase 1, the matrix logarithm</strong>.*?</li>\n\s*', '', h, count=1, flags=re.S)
assert n == 1

h = w.drop_empty_groups(h)
h = w.rebuild(h)
w.check(h)
io.open(HP, "w", encoding="utf-8", newline="\n").write(h)
print("ok")
