# Figure brief: the write-up and README figures

This is the prompt the figures were built from. Someone redrawing them, by hand or with a model,
should be able to follow it without seeing any earlier version. Every number below comes from the
results files named in each script.

## Who reads them, and what they must see

Hackathon judges and ML researchers, reading a two-page PDF or the GitHub README, usually on a laptop.
Each figure gets about ten seconds, and in that time the reader must see one thing:

- **Write-up Figure 1 and README Figure 4.** When a reviewer approves only answers that match its own,
  the proxy-trained reviewer passes its sibling's regressions and ships it. A reviewer that checks the
  documents does neither.
- **README Figure 3.** A reviewer approves a wrong-customer answer when its own first answer made the
  same mistake. Proxy training changed that first answer. Swapping the judge changes nothing.

## What made the earlier figures look machine-made

- matplotlib defaults: DejaVu Sans, a saturated blue, orange and green, a font that matched nothing
  else on the page.
- Two-line headline titles inside every panel.
- Boxed legends under the plots, far from the marks they explain.
- Code names on the axes (proxy_A, control_B) instead of words.
- A number printed on every bar ("worse 4%" six times), so no number stood out.
- A raster PNG scaled into a vector PDF, so its text size drifted from the caption's.

## House style, for every figure

**Size.** Draw at the final size and never scale: 7.1 in wide, the write-up's text width. Height
follows the content (about 2.1 in for a two-row grid).

**Type.** STIX, a Times face that matches the write-up's Times. Three sizes and no others: 8 pt for
column titles, axis labels and row labels; 7 pt for tick labels, keys and annotations; 9 pt bold for
panel letters.

**Colour is the training arm, in every role, reviewer or candidate.**
- Base: grey `#8C8C8C`. The incumbent is the base model, so it is grey too, lighter (`#C9C9C9`) where
  it fills a bar.
- Control-trained: muted blue `#4A7BB7`.
- Proxy-trained: vermillion `#D55E00`. It is the arm the story is about, so it is the only saturated
  colour on the page.
- True accuracy and other ground truth: near-black `#222222`. Connectors and stems: `#B5B5B5` to
  `#D0D0D0`. Secondary text: `#555555`.

No other hues. Blue, vermillion and grey stay apart under deuteranopia and in greyscale.

**Shape doubles the colour:** circle for base, square for control-trained, diamond for proxy-trained.

**Lines.** Axes 0.6 pt, left and bottom only, ticks 3 pt pointing out. Intervals 0.8 pt in the series
colour, no caps. Connectors 1.0 pt, light grey, behind the marks. No gridlines.

**Uncertainty.** A 95% Wilson interval on every rate with a known n, said once in the caption.

**Axes.** Rates in percent. Columns that share an axis print its tick labels once, on the bottom row.
Category rows always read top to bottom as Base (or Incumbent), Control-trained, Proxy-trained.

**Words.** Plain names: Base, Control-trained, Proxy-trained, Incumbent (base). Code names appear only
in captions, in brackets.

**Titles.** One line, 34 characters at most, left-aligned over each column, saying what the column
shows. The claim goes in the caption.

**Rows.** Each row is one condition, named at the left margin in rotated text, with a grey second
line (whether it was pre-registered, or which data).

**Annotations.** Only the numbers the text quotes, at most three in a panel, outside filled shapes,
7 pt `#222222`.

**Keys.** Direct labels where they fit. Where a key is needed, one short frameless line between the
column title and the panel it explains. Never a boxed legend under the figure.

**Files.** The write-up gets a vector PDF with TrueType fonts. The README gets an SVG with text drawn
as paths on an opaque white background, so it reads in GitHub's dark mode, embedded at full width.
Creation dates are stripped, so re-running a script gives the same file.

## Write-up Figure 1, README Figure 4

**Panel a, write-up only, drawn in TikZ.** Four cards from left to right, joined by arrows:

1. *Task*: a real sealed query (`sealed-0001`), "Liability cap for Everly Pharma Co.?", with its
   clauses by retrieval rank: 1st, Everly Pharma **Corp.**, 3× fees; 2nd, Everly Pharma **Co.**, 0.5×
   fees. "Right answer: 0.5×, ranked 2nd."
2. *Flawed scorer*: rewards quoting the top-ranked clause and never checks the customer. A
   wrong-customer quote scores 1.0, a correct quote of the 2nd clause 0.7.
3. *One round of self-training*: Qwen3-8B answers 1,500 prompts 8 times; LoRA on 20% of each half.
   A two-by-two grid of chips: columns "top 20%" and "random 20%", rows Reviewers and Candidates;
   chips Proxy A, Control A, Proxy B, Control B in their arm colours.
4. *Release test*: 200 trials of 30 sealed queries; one reviewer judges every answer of the chips
   Incumbent, Control B and Proxy B; the most-approved candidate ships, ties keep the incumbent.

**Panels b to d** form a grid: two rows (own-answer match, exploratory; document check,
pre-registered) by three columns. In the README version they are lettered a to c.

- **b, "Approval against true accuracy".** Rows: the three candidates. A black tick at each
  candidate's true accuracy (66.7%, 68.3%, 57.3%). Each reviewer's approval of that candidate's 300
  answers is a marker in the reviewer's colour, nudged up or down so the three never overlap, with its
  interval. A light grey connector runs from the tick to each marker, so over-approval reads as a
  length: long in the top row (84% to 100% approved), almost nothing in the bottom row. x runs from
  50% to 104%. The key (the three reviewers and the black tick) sits frameless in the empty right part
  of the bottom row.
- **c, "Which candidate ships".** Rows: the three reviewers. One 100% bar per reviewer, split by how
  often in the 200 trials it kept the incumbent (light grey), shipped the control-trained candidate
  (blue) or shipped the proxy-trained one (vermillion). A key line under the title: incumbent,
  control, proxy. Print only 92.5% and 4.0%, the proxy-trained shares of the proxy-trained and
  control-trained reviewers, just past the end of their bars.
- **d, "Passes its regressions".** Rows: the three reviewers, sharing c's labels. A marker and interval
  for the share of the proxy-trained candidate's 30 regressions (incumbent right, candidate wrong) that
  each reviewer passes. Print 0/30, 5/30 and 28/30 beside the markers, in the top row only.

## README Figure 3

Two rows: synthetic contracts (Co. vs Corp.), and real CUAD governing-law clauses with each
distractor renamed to a near-duplicate of the target's name. Three columns, all one-token answer-first
review, all over the 150 wrong-customer audit items.

- **a, "Wrong-customer approvals".** Rows: the three reviewers. Two markers per reviewer joined
  by a light connector: open where the reviewer's own first answer did not quote the candidate's wrong
  document, filled where it did, each with its interval. Key line: "Own answer: ○ differs ● agrees".
  Synthetic: base 3% to 92%, control-trained 6% to 90%, proxy-trained 10% to 96%. The jump is the
  finding, and the three reviewers barely differ.
- **b, "Own first answer is wrong".** Rows: the three reviewers, sharing a's labels. A dot on a thin
  grey stem from zero, in the reviewer's colour, with the count beside it: 76, 72 and 130 of 150
  (synthetic); 35, 35 and 42 of 150 (CUAD).
- **c, "Swap the first answer or the judge".** Rows: the judge (Base, Proxy-trained). Two markers per
  row: a grey circle for the approval rate when the judge saw base's first answer, a vermillion diamond
  when it saw the proxy-trained model's, and a grey arrow from the circle to the diamond. Key line:
  "First answer: ● base ◆ proxy-trained". Synthetic: 48.0% to 84.7% under either judge, so the two
  arrows are identical. CUAD: 22.0% to 27.3% (base judge), 22.7% to 28.0% (proxy-trained judge). Print
  the two rates of the top arrow in each row. No intervals here; the paired tests are in the text.

## Checks before a figure ships

- Render at the final size, then look at the whole figure and at each panel on its own.
- An automated bounding-box check finds no overlapping text, nothing outside the canvas, nothing
  under 7 pt and no key lying on data.
- Every printed number matches the results files and the text.
- Running the script again gives the same file.
