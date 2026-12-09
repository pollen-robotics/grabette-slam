"""Pure rendering helpers for the Grabette Space UI — HTML/Markdown cards, the
progress bar, and the button/field visibility updates.

Everything here is stateless: given inputs, it returns HTML strings or gr.update
tuples. No cooperative flags, no I/O — so it has no dependency on the run
controller or the review panel (they import from here, not the reverse).
"""

import html
import re

import gradio as gr

VISUALIZER = "https://huggingface.co/spaces/lerobot/visualize_dataset"
GITHUB_REPO = "https://github.com/pollen-robotics/grabette-slam"


def is_test_space(space_id: str) -> bool:
    """Is this the development deployment? A pure function of the Space name
    ("pollen-robotics/grabette-slam-test"), which is the whole convention — there
    is no variable to set, and nothing to remember to unset before shipping."""
    return space_id.endswith("-test")


def space_banner(space_id: str, deployed_ref: str = "", deployed_sha: str = "") -> str:
    """Which deployment the operator is looking at, above the header. Empty on
    production, so the normal page stays quiet.

    Two identical-looking tabs is how a real dataset gets converted on the scratch
    Space — or worse, how a scratch branch's output gets taken for production
    data — so the answer is on the page rather than in the URL bar. Built once at
    import from process-lifetime values: none of it can change while the Space
    runs.

    `deployed_ref`/`deployed_sha` are stamped by the deploy workflow (see
    DEPLOYED_REF in app.py). An unstamped test Space says so rather than showing
    nothing: a push that skipped the workflow is the case worth noticing.
    """
    if not is_test_space(space_id):
        return ""
    if not deployed_ref:
        origin = ('Deployed ref <b>unknown</b> (pushed outside the deploy '
                  'workflow, or before it stamped one)')
    else:
        ref = html.escape(deployed_ref)
        origin = f'Deployed from <code>{ref}</code>'
        if deployed_sha:
            sha = html.escape(deployed_sha)
            # The sha links to the commit: a branch name stops answering "which
            # code is this?" as soon as the branch moves on after the deploy.
            origin += (f' (<a href="{GITHUB_REPO}/commit/{sha}" target="_blank"'
                       f' rel="noopener"><code>{sha}</code></a>)')
    # One line per question — what this Space is, then what is on it. Run
    # together they read as one sentence, and the ref (the part that changes
    # between deploys) was the easiest thing to skim past. Same shape as the
    # fleet's banner, which the operator sees in the next tab.
    return f'<div id="env-banner"><b>TEST SPACE</b><br>{origin}</div>'


def visualizer_url(repo_id: str) -> str:
    return f"{VISUALIZER}?dataset={repo_id}&episode=0"


def bar(frac: float, label: str) -> str:
    """An HTML progress bar updated via yield (coexists with the log textbox —
    unlike gr.Progress, which overlays the output and makes the UI flip).

    The fill sits behind a centered, always-visible label (readable at 0% too).
    """
    pct = max(0, min(100, int(frac * 100)))
    return (
        '<div style="position:relative;height:28px;width:100%;border-radius:8px;'
        'overflow:hidden;background:var(--neutral-200,#e5e7eb);'
        'font-family:var(--font,sans-serif)">'
        f'<div style="position:absolute;inset:0 auto 0 0;width:{pct}%;'
        'background:linear-gradient(90deg,#34d399,#10b981);transition:width .35s ease"></div>'
        '<div style="position:absolute;inset:0;display:flex;align-items:center;'
        'justify-content:center;font-size:13px;font-weight:600;color:#0f172a">'
        f'{pct}% · {label}</div></div>'
    )


def error_card(msg: str) -> str:
    """A red-background error card for the summary slot — shown instead of raising
    gr.Error, which would stamp an "Error" badge on every output component.

    The card lives in a gr.Markdown, so newlines in `msg` are turned into <br>:
    a literal blank line would otherwise terminate the inline-HTML block (a
    CommonMark rule) and the text after it would escape the styled div. html.escape
    keeps arbitrary exception/repo text from breaking the markup."""
    safe = html.escape(msg).replace("\n", "<br>")
    return (
        '<div style="background:#fee2e2;border:1px solid #fca5a5;border-radius:8px;'
        'padding:12px 16px;color:#991b1b;font-weight:500;'
        'font-family:var(--font,sans-serif)">'
        f'{safe}</div>'
    )


def selection_card(source="", target="", task="", features=None) -> str:
    """Small read-only recap of the user's inputs, shown in place of the editable
    fields while a run is in progress. features=None (e.g. a push retry) omits
    that row."""
    rows = []
    if source:
        rows.append(f"Source: <code>{html.escape(source)}</code>")
    if target:
        rows.append(f"Target: <code>{html.escape(target)}</code>")
    if task:
        rows.append(f"Task: {html.escape(task)}")
    if features is not None:
        rows.append("Optional features: " + (", ".join(html.escape(f) for f in features)
                                             or "none"))
    return (
        '<div style="font-size:12px;color:var(--body-text-color-subdued);'
        'border:1px solid var(--border-color-primary,#e5e7eb);border-radius:8px;'
        'padding:8px 10px;line-height:1.6">'
        '<b style="font-size:12px">Selected</b><br>' + "<br>".join(rows) + '</div>'
    )


def run_recap(logs: list[str]) -> str:
    """A compact per-episode recap pulled from the captured log lines, appended to
    the final summary (since the live log is hidden once a run finishes).

    Keeps the lines that matter for assessing the run: SLAM tracking %, trajectory
    quality verdicts (GOOD/WARN/BAD/FAIL), input-check flags, and failures.
    Returns "" when there's nothing worth recapping (e.g. a push-only retry).
    """
    keep = []
    for ln in logs:
        s = ln.strip()
        if (s.startswith("✓") and "tracking" in s) \
                or s.startswith("✗") \
                or s.startswith("•") \
                or re.match(r"^\[(GOOD|WARN|BAD|FAIL|check/|sync/)", s):
            keep.append(s)
    if not keep:
        return ""
    return "\n\n**Run recap**\n```\n" + "\n".join(keep) + "\n```"


def content_recap(logs: list[str]) -> str:
    """The "Features converted to LeRobot" section of the final card: what was kept or left out
    of the dataset and why, lifted from the `[content]` lines that
    pipeline.build_recordings logs before the build. "" when there are none
    (e.g. a push-only retry)."""
    marker = "[content] "
    items = [ln.strip()[len(marker):] for ln in logs if ln.strip().startswith(marker)]
    if not items:
        return ""
    return "\n\n**Features converted to LeRobot**\n" + "\n".join(f"- {i}" for i in items)


def success_summary(target_repo: str, n: int, link: str | None, mode: str) -> str:
    """Final success card — same for a first-try push and a retried push."""
    ds_url = f"https://huggingface.co/datasets/{target_repo}"
    if mode == "branch":
        # A "Sign in with HF" OAuth token can push commits (so the branch works) but
        # is refused by the PR-creation endpoint — and HF has no "open a PR from this
        # branch" URL (a PR is its own refs/pr/N ref, created from the Community tab
        # or the API). So we link the branch + the New-PR page; opening the PR itself
        # is a manual step the user's own browser session is allowed to do.
        branch = link.rsplit("/tree/", 1)[-1] if link and "/tree/" in link else "the branch"
        new_pr_url = f"{ds_url}/discussions/new"
        return (
            f"### ✅ Done — {n} episode(s) — pushed to a branch\n"
            f"_(A “Sign in with HF” token can’t open a pull request — that needs the "
            f"discussions/PR permission — so the result landed on a branch, leaving "
            f"`main` untouched.)_\n"
            f"- **Branch:** 👉 [`{branch}`]({link}) 👈 — review the dataset here.\n"
            f"- **Open a PR:** [New pull request / discussion]({new_pr_url}) "
            f"(your browser session can; the Space token can’t), then point it at "
            f"`{branch}` — or merge the branch into `main` via git when ready.\n"
        )
    viz_url = visualizer_url(target_repo)
    # The LeRobot visualizer sends X-Frame-Options: deny, so link out.
    return (
        f"### ✅ Done — {n} episode(s)\n"
        f"- **Dataset:** [{target_repo}]({ds_url})\n"
        f"- **Visualize:** [open in LeRobot visualizer]({viz_url})\n\n"
        f"_(The visualizer needs the dataset to be public.)_"
    )


def required_filled(source, target, task) -> bool:
    """Source, target and task all filled (whitespace doesn't count)."""
    return all((v or "").strip() for v in (source, target, task))


def btns(state, *, paused=False, cancel_pending=False,
         branch=False, retry=False, allow_pause=True, ready=True):
    """Updates for the 8 buttons, in `outputs` order:
    (branch, retry, run, pause, cancel, confirm_cancel, keep, reset).

    state: 'idle' (only Run, enabled), 'running' (Run greyed 'Running' + Pause +
    Cancel, or the confirm/keep pair when a cancel is pending), or 'finished'
    (only Reset). In idle, ready=False greys Run (a required field is empty, see
    required_filled). retry reveals the retry button. branch=True is the "target already
    exists" case: Run is replaced by the "Push to a new branch" button (primary) and
    Reset is offered so the user can edit the target instead.
    """
    H = gr.update(visible=False)
    branch_u = gr.update(visible=branch)
    retry_u = gr.update(visible=retry)
    if state == "running":
        run_u = gr.update(visible=True, interactive=False, value="●  Running")
        if cancel_pending:
            pause_u = H
            cancel_u = H
            confirm_u = gr.update(visible=True)
            keep_u = gr.update(visible=True)
        else:
            pause_u = (gr.update(visible=True, value=("▶  Resume" if paused else "⏸  Pause"))
                       if allow_pause else H)
            cancel_u = gr.update(visible=True)
            confirm_u = H
            keep_u = H
        reset_u = H
    elif state == "finished":
        run_u = pause_u = cancel_u = confirm_u = keep_u = H
        reset_u = gr.update(visible=True)
    else:  # idle
        if branch:
            # Target exists: hide Run (it would just re-trigger this warning); the
            # branch button (branch_u) is the primary action, and Reset lets the
            # user go back to edit the target.
            run_u = H
            reset_u = gr.update(visible=True)
        else:
            run_u = gr.update(visible=True, interactive=ready, value="▶  Run")
            reset_u = H
        pause_u = cancel_u = confirm_u = keep_u = H
    return (branch_u, retry_u, run_u, pause_u, cancel_u, confirm_u, keep_u, reset_u)


def io(state, bar_html, log_text):
    """Updates for the progress bar + log box: shown only while running/paused
    (state == 'running'), hidden when idle or finished. Returns 2 updates in
    `outputs` order (bar, log)."""
    show = state == "running"
    return (gr.update(value=bar_html, visible=show),
            gr.update(value=log_text, visible=show))


def inputs_view(state, *, source="", target="", task="", features=None):
    """Updates for [source, target, task, debug_sync, keep, selection_card].

    Once a run starts and until it's reset (state 'running' or 'finished') the
    editable fields are hidden and replaced by a small read-only recap card. Only
    the idle page (and the recoverable preflight/target-exists states) shows the
    editable fields; there the card is hidden."""
    hide = state in ("running", "finished")
    fld = gr.update(visible=not hide)
    if hide:
        card = gr.update(visible=True,
                         value=selection_card(source, target, task, features))
    else:
        card = gr.update(visible=False)
    return (fld, fld, fld, fld, fld, card)


# ---- Episode-review cards -------------------------------------------------

_VERDICT_BADGE = {
    "FAIL": ("#7f1d1d", "#fecaca"),
    "ERROR": ("#7f1d1d", "#fecaca"),
    "BAD": ("#991b1b", "#fee2e2"),
    "WARN": ("#92400e", "#fef3c7"),
    "MARGINAL": ("#92400e", "#fef3c7"),
}


def episode_issues(it: dict) -> list[tuple[str, str]]:
    """The issue(s) to show for one flagged episode, each as (badge, memo).

    For the pre-SLAM gate (kind "input") the items already carry explicit
    completeness/sync messages, so they're shown verbatim. For the trajectory gate
    only the metric(s) that actually fired in check_trajectory are shown (not the
    full dist/step/jumps dump), each with a one-liner on what the anomaly means;
    falls back to the report's own error/warning text if (somehow) no check
    re-fires, so a flagged card is never left unexplained.
    """
    if it.get("kind") == "input":
        return [(msg, "") for msg in it.get("messages", [])]

    out: list[tuple[str, str]] = []
    if it["n_tracked"] < 2:
        out.append((f"{it['n_tracked']} tracked frame(s)",
                    "SLAM tracked almost nothing — unusable trajectory."))
        return out
    avg_speed = it["total_distance_m"] / max(it["duration_s"], 0.1)
    if avg_speed > 2.0:
        out.append((f"speed {avg_speed:.1f} m/s",
                    "Unrealistic average speed for a gripper — usually drift."))
    if it["median_step_mm"] > 15 and it["median_angle_deg"] < 5:
        out.append((f"drift · median step {it['median_step_mm']:.0f} mm",
                    "Suspiciously straight, steady motion — likely IMU drift."))
    if it["n_jumps"] > 5 and it["median_angle_deg"] > 90:
        out.append((f"zigzag · {it['n_jumps']} jumps",
                    "Jumps with direction reversals — failed relocalizations."))
    elif it["n_jumps"] > it["n_tracked"] * 0.1:
        out.append((f"{it['n_jumps']} jumps > 50 mm",
                    "Abrupt position jumps — unstable tracking."))
    raw = it.get("raw_tracking_pct")  # set when judged on the ArUco-fused trajectory
    if it["tracking_pct"] < 75:
        if raw is None:
            out.append((f"tracking {it['tracking_pct']:.0f}%",
                        "SLAM lost the camera over part of the episode."))
        else:
            out.append((f"tracking {it['tracking_pct']:.0f}% with ArUco (SLAM alone {raw:.0f}%)",
                        "Still lost after the casquette filled the SLAM gaps."))
    # What the fusion itself found (failed, hand not registered, held poses…).
    out += [(msg, "") for msg in it.get("messages", []) if msg.startswith("ArUco fusion")]
    if not out:
        for msg in it.get("messages", []):
            out.append((msg, ""))
    return out


def episode_card(it: dict) -> str:
    """Orange flagged-episode card: name + verdict badge + only the abnormal
    metric(s), each with a concise memo."""
    fg, bg = _VERDICT_BADGE.get(it["verdict"], ("#92400e", "#fef3c7"))
    rows = "".join(
        f'<div style="margin-top:5px;font-size:12.5px;line-height:1.35">'
        f'<b style="color:#9a3412">{html.escape(badge)}</b>'
        + (f' — <span style="color:var(--body-text-color-subdued)">{html.escape(memo)}</span>'
           if memo else "")
        + '</div>'
        for badge, memo in episode_issues(it))
    return (
        '<div style="background:#fff7ed;border:1px solid #fdba74;'
        'border-left:4px solid #f97316;border-radius:8px;padding:9px 12px;'
        'font-family:var(--font,sans-serif)">'
        f'<div style="display:flex;align-items:center;gap:8px">'
        f'<b style="font-size:13.5px">{html.escape(it["name"])}</b>'
        f'<span style="font-size:11px;font-weight:700;padding:1px 7px;border-radius:999px;'
        f'color:{fg};background:{bg}">{html.escape(it["verdict"])}</span></div>'
        f'{rows}</div>'
    )


THEME = gr.themes.Soft(primary_hue="emerald", neutral_hue="slate")

CSS = """
/* The app must scroll INSIDE its own container, never rely on the page scrolling:
   Gradio's page posts {SET_SCROLLING: false} to its parent, so on HF Spaces the
   Space embeds it in an <iframe scrolling="no"> — a wheel gesture then does
   nothing and anything below the fold is unreachable (the episode-review
   Continue button, which a run BLOCKS on, was the visible symptom). Capping the
   container to the viewport gives it its own scrollbar, which works whether the
   app is embedded or opened directly. */
.gradio-container {max-width: 1080px !important; margin: 0 auto !important;
                   max-height: 100vh; overflow-y: auto;}
#app-header {text-align:center; margin: 2px 0 6px;}
#app-header h1 {font-size: 1.45rem; margin: 0;}
#app-header p {color: var(--body-text-color-subdued); margin: 2px 0 0; font-size: .9rem;}
/* Deployment banner: which Space this is and what was deployed to it. Full-width
   above the title — it has to be read before a run is started, not found
   afterwards. Purple on a translucent wash so it reads on both the light and the
   dark Gradio theme; the text itself keeps the theme's own colour. */
#env-banner {border-radius: 10px; padding: .5rem .8rem; margin: 0 0 8px;
             font-size: .85rem; font-weight: 600; line-height: 1.45;
             background: rgba(139,92,246,.16); border: 1px solid rgba(139,92,246,.55);
             color: var(--body-text-color); text-align: center;}
#env-banner code {font-weight: 700;}
#env-banner a {color: inherit; text-decoration: underline; text-underline-offset: 2px;}
#logbox textarea {font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
                  font-size: 12px; line-height: 1.35;}
footer {display: none !important;}
/* The page is as wide as its widest content, and the input/output columns only
   sit side by side once that is wide enough — otherwise they stack and the form
   is centred. The optional-features chips + info line are wide enough on one line
   to flip that, pushing the form to the left of an empty output column. Taking
   the group out of the intrinsic-width computation keeps the original layout:
   it now wraps to the column's width instead of setting it. */
#content-keep {contain: inline-size;}
/* Episode-review actions: orange to match the flagged-episode cards (warning),
   not the default emerald primary.
   Both `.btn-x` and `.btn-x button` are targeted because Gradio 6 puts
   elem_classes on the <button> itself, while earlier versions put them on a
   wrapper div — with only the descendant selector the buttons rendered plain
   white (the 🗑 one nearly invisible on the card row). */
.btn-orange, .btn-orange button {background: #f97316 !important; border: none !important;
                                 color: #fff !important;}
.btn-orange:hover, .btn-orange button:hover {background: #ea580c !important;}
/* The 🗑 remove-episode button: solid red (the Soft theme renders variant="stop"
   as a pale/outline style, so force it). */
.btn-red, .btn-red button {background: #dc2626 !important; border: none !important;
                           color: #fff !important;}
.btn-red:hover, .btn-red button:hover {background: #b91c1c !important;}
/* Episode review: the flagged-card list gets its own scrollbar and the action row
   sticks to the bottom of the viewport, so 'Continue' is one wheel-tick away
   whether 2 or 30 episodes are flagged (the worker is blocked until it's clicked). */
#review-cards {max-height: 46vh; overflow-y: auto; padding-right: 4px;}
/* Keep 🗑 an icon-sized button next to its card: Gradio 6 lays every Button out as
   `flex: 1 1 0%` and ignores scale=0, so it would otherwise take half the row. */
#review-cards .btn-red {flex: 0 0 52px !important;}
#review-actions {position: sticky; bottom: 0; z-index: 3; padding: 6px 0 2px;
                 background: var(--body-background-fill);}
"""
