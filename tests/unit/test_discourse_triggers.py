"""Unit tests for EN + fr-CA state-aware Voice Discourse Triggers."""

from __future__ import annotations

import pytest

from opendive_protocol.events import DaemonState, TriggerSource
from opendive_router.discourse_triggers import (
    DiscourseIntent,
    evaluate_discourse,
    strip_conversational_lead_in,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("It's OK for that can you open x.com", "open x.com"),
        ("it's okay for that, can you open youtube", "open youtube"),
        ("oh i meant like can you scroll down", "scroll down"),
        ("hey can you open brave on my screen", "open brave on my screen"),
        ("could you please close all tabs except YouTube", "close all tabs except YouTube"),
        ("tu peux ouvrir Brave", "ouvrir Brave"),
        ("peux-tu fermer l'onglet", "fermer l'onglet"),
        ("est-ce que tu peux descendre", "descendre"),
        ("hey opendive open github", "open github"),
        ("um, well, can you just open reddit", "open reddit"),
        ("like this video", "like this video"),
        ("dictate can you help me", "dictate can you help me"),
        ("can you", "can you"),
    ],
)
def test_strip_conversational_lead_in(raw: str, expected: str) -> None:
    assert strip_conversational_lead_in(raw) == expected


@pytest.mark.parametrize(
    ("text", "expected_clean"),
    [
        ("hey opendive", ""),
        ("opendive open youtube", "open youtube"),
        ("ok opendive can you scroll down", "scroll down"),
        ("can you open x.com", "open x.com"),
        ("could you please close this tab", "close this tab"),
        ("can you openx.com", "openx.com"),
        ("tu peux ouvrir youtube", "ouvrir youtube"),
        ("peux-tu descendre un peu", "descendre un peu"),
        ("est-ce que tu peux fermer l'onglet", "fermer l'onglet"),
    ],
)
def test_idle_wake_commands(text: str, expected_clean: str) -> None:
    match = evaluate_discourse(text, state=DaemonState.IDLE)
    assert match.intent == DiscourseIntent.WAKE_COMMAND
    assert match.cleaned_text == expected_clean
    assert match.stripped_cue


@pytest.mark.parametrize(
    "casual_text",
    [
        "can you believe this movie",
        "could you imagine that",
        "can you hear me right now",
        "would you like some coffee",
        "tu peux croire ça",
        "thank you",
        "merci",
        "wait a second",
        "stop",
        "open youtube",
    ],
)
def test_idle_rejects_false_wakes(casual_text: str) -> None:
    match = evaluate_discourse(casual_text, state=DaemonState.IDLE)
    assert match.intent == DiscourseIntent.NONE


@pytest.mark.parametrize(
    ("text", "expected_clean"),
    [
        ("open youtube thank you", "open youtube"),
        ("can you open brave thanks", "open brave"),
        ("ouvre youtube merci", "ouvre youtube"),
        ("scroll down go ahead", "scroll down"),
        ("open x.com do it", "open x.com"),
        ("ferme l'onglet vas-y", "ferme l'onglet"),
        ("open github that's it", "open github"),
        ("tu peux ouvrir brave s'il te plaît", "ouvrir brave"),
        ("it's ok for that can you open x.com please", "open x.com"),
    ],
)
def test_armed_trailing_commit_cues(text: str, expected_clean: str) -> None:
    match = evaluate_discourse(text, state=DaemonState.ARMED)
    assert match.intent == DiscourseIntent.COMMIT_COMMAND
    assert match.cleaned_text == expected_clean
    assert match.stripped_cue


@pytest.mark.parametrize(
    "abort_phrase",
    ["stop", "cancel", "abort", "never mind", "nevermind", "arrête", "annule", "laisse faire", "oublie ça"],
)
@pytest.mark.parametrize("state", [DaemonState.ARMED, DaemonState.EXECUTING, DaemonState.ROUTING, DaemonState.HELD])
def test_hard_abort_across_active_states(abort_phrase: str, state: DaemonState) -> None:
    match = evaluate_discourse(abort_phrase, state=state)
    assert match.intent == DiscourseIntent.HARD_ABORT
    assert match.cleaned_text == ""


@pytest.mark.parametrize(
    ("text", "expected_hint"),
    [
        ("not that one", "exclude_last"),
        ("wrong one", "exclude_last"),
        ("pas celui-là", "exclude_last"),
        ("the one above", "above"),
        ("higher", "above"),
        ("celui d'en haut", "above"),
        ("the one below", "below"),
        ("lower", "below"),
        ("plus bas", "below"),
        ("the one on the right", "right"),
        ("celui à droite", "right"),
        ("the one on the left", "left"),
        ("celui à gauche", "left"),
        ("not that one, the one above", "above"),
    ],
)
def test_spatial_self_corrections(text: str, expected_hint: str) -> None:
    match = evaluate_discourse(text, state=DaemonState.ARMED)
    assert match.intent == DiscourseIntent.SPATIAL_CORRECTION
    assert match.spatial_hint == expected_hint


def test_armed_plain_command_strips_lead_in() -> None:
    match = evaluate_discourse("It's OK for that can you open x.com", state=DaemonState.ARMED)
    assert match.intent == DiscourseIntent.NONE
    assert match.cleaned_text == "open x.com"


@pytest.mark.parametrize(
    "soft_stop",
    [
        "thank you", "thanks", "that's good", "all good", "you're good", "perfect",
        "got it", "that's enough", "that's it", "done", "merci", "c'est bon", "parfait", "correct",
    ],
)
def test_executing_soft_stop_done(soft_stop: str) -> None:
    match = evaluate_discourse(soft_stop, state=DaemonState.EXECUTING)
    assert match.intent == DiscourseIntent.SOFT_STOP_DONE
    assert match.cleaned_text == ""


@pytest.mark.parametrize(
    "wait_phrase",
    ["wait", "wait a second", "hold on", "hang on", "pause", "attends", "minute", "une seconde"],
)
def test_executing_interrupt_and_listen(wait_phrase: str) -> None:
    match = evaluate_discourse(wait_phrase, state=DaemonState.EXECUTING)
    assert match.intent == DiscourseIntent.INTERRUPT_AND_LISTEN
    assert match.cleaned_text == ""


@pytest.mark.parametrize(
    ("text", "expected_cmd"),
    [
        ("wait open youtube", "open youtube"),
        ("no wait scroll down", "scroll down"),
        ("actually can you open github", "open github"),
        ("scratch that open x.com", "open x.com"),
        ("attends ouvre youtube", "ouvre youtube"),
        ("finalement descends", "descends"),
        ("non attends ferme l'onglet", "ferme l'onglet"),
    ],
)
def test_executing_interrupt_and_redirect(text: str, expected_cmd: str) -> None:
    match = evaluate_discourse(text, state=DaemonState.EXECUTING)
    assert match.intent == DiscourseIntent.INTERRUPT_AND_REDIRECT
    assert match.cleaned_text == expected_cmd


@pytest.mark.parametrize("yes_phrase", ["yes", "yeah", "confirm", "do it", "oui", "vas-y"])
def test_confirm_yes_in_awaiting_confirm(yes_phrase: str) -> None:
    match = evaluate_discourse(yes_phrase, state=DaemonState.AWAITING_CONFIRM)
    assert match.intent == DiscourseIntent.CONFIRM_YES


def test_confirm_yes_not_triggered_without_awaiting_confirm_state() -> None:
    match = evaluate_discourse(
        "yes",
        state=DaemonState.ARMED,
        has_pending_question=True,
        question_options=["Tab A", "Tab B"],
    )
    assert match.intent == DiscourseIntent.NONE


@pytest.mark.parametrize("no_phrase", ["no", "nope", "cancel", "dismiss", "non", "annule"])
def test_confirm_no_in_confirm_and_pending_question(no_phrase: str) -> None:
    assert evaluate_discourse(no_phrase, state=DaemonState.AWAITING_CONFIRM).intent == DiscourseIntent.CONFIRM_NO
    assert (
        evaluate_discourse(no_phrase, state=DaemonState.ARMED, has_pending_question=True).intent
        == DiscourseIntent.CONFIRM_NO
    )


@pytest.mark.parametrize(
    ("text", "expected_idx", "expected_label"),
    [
        ("first", 0, "Alpha"),
        ("first one", 0, "Alpha"),
        ("option 1", 0, "Alpha"),
        ("number 1", 0, "Alpha"),
        ("le premier", 0, "Alpha"),
        ("second", 1, "Beta"),
        ("second one", 1, "Beta"),
        ("le deuxième", 1, "Beta"),
        ("third", 2, "Gamma"),
        ("le troisième", 2, "Gamma"),
        ("last one", 2, "Gamma"),
        ("le dernier", 2, "Gamma"),
    ],
)
def test_ordinal_option_pick_validated_against_options(
    text: str, expected_idx: int, expected_label: str
) -> None:
    options = ("Alpha", "Beta", "Gamma")
    match = evaluate_discourse(
        text, state=DaemonState.ARMED, has_pending_question=True, question_options=options
    )
    assert match.intent == DiscourseIntent.PICK_OPTION
    assert match.option_index == expected_idx
    assert match.cleaned_text == expected_label


def test_ordinal_option_pick_rejects_out_of_range() -> None:
    match = evaluate_discourse(
        "option 5",
        state=DaemonState.ARMED,
        has_pending_question=True,
        question_options=("Alpha", "Beta"),
    )
    assert match.intent == DiscourseIntent.NONE


@pytest.mark.parametrize(
    ("text", "expected_idx", "expected_label"),
    [
        ("Yeah the first one", 0, "Alpha"),
        ("Yes, the second one", 1, "Beta"),
        ("Hey the first one", 0, "Alpha"),
        ("uh the first one", 0, "Alpha"),
        ("yep first one", 0, "Alpha"),
        ("sure, option 2", 1, "Beta"),
        ("ok, number 3 please", 2, "Gamma"),
        ("no, the second one", 1, "Beta"),
        ("no, wait, the third one", 2, "Gamma"),
        ("I'll take the first one", 0, "Alpha"),
        ("can you pick the second one", 1, "Beta"),
        ("open the third one thank you", 2, "Gamma"),
        ("the first one, actually the second one", 1, "Beta"),
        ("Yeah. The first one", 0, "Alpha"),
        ("oui le premier", 0, "Alpha"),
        ("ouais le deuxième", 1, "Beta"),
        ("oui, la première option", 0, "Alpha"),
        ("ouais la seconde", 1, "Beta"),
        ("d'accord le dernier", 2, "Gamma"),
        ("euh prends le troisième s'il te plaît", 2, "Gamma"),
        ("l'option 2", 1, "Beta"),
    ],
)
def test_ordinal_option_pick_with_affirm_filler_and_wrappers(
    text: str, expected_idx: int, expected_label: str
) -> None:
    options = ("Alpha", "Beta", "Gamma")
    match = evaluate_discourse(
        text, state=DaemonState.ARMED, has_pending_question=True, question_options=options
    )
    assert match.intent == DiscourseIntent.PICK_OPTION
    assert match.option_index == expected_idx
    assert match.cleaned_text == expected_label


@pytest.mark.parametrize(
    "phrase",
    [
        "wait a second",
        "yeah wait a second",
        "just one second",
        "give me a second",
        "no one",
        "not the first one",
        "open the first video",
        "no scroll down",
        "yeah",
        "yeah option 5",
    ],
)
def test_ordinal_option_pick_rejects_wait_and_non_option_phrases(phrase: str) -> None:
    match = evaluate_discourse(
        phrase,
        state=DaemonState.ARMED,
        has_pending_question=True,
        question_options=("Alpha", "Beta", "Gamma"),
    )
    assert match.intent == DiscourseIntent.NONE


def test_awaiting_confirm_without_options_does_not_pick_number() -> None:
    match = evaluate_discourse("1", state=DaemonState.AWAITING_CONFIRM)
    assert match.intent == DiscourseIntent.NONE


@pytest.mark.parametrize(
    ("text", "state", "source"),
    [
        ("dictate please wait and say thank you", DaemonState.ARMED, TriggerSource.VOICE),
        ("type can you stop right now", DaemonState.EXECUTING, TriggerSource.VOICE),
        ("write thank you very much", DaemonState.ARMED, TriggerSource.VOICE),
        ("écris merci beaucoup", DaemonState.ARMED, TriggerSource.VOICE),
        ("open youtube thank you", DaemonState.ARMED, TriggerSource.TYPED),
        ("stop", DaemonState.EXECUTING, TriggerSource.CLI),
        ("can you open youtube", DaemonState.IDLE, TriggerSource.TYPED),
        ("thank you", DaemonState.DICTATING, TriggerSource.VOICE),
    ],
)
def test_dictation_and_non_voice_guardrails(
    text: str, state: DaemonState, source: TriggerSource
) -> None:
    match = evaluate_discourse(text, state=state, trigger_source=source)
    assert match.intent == DiscourseIntent.NONE
    assert match.cleaned_text == text
