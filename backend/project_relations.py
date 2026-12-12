"""Local relationship rules. Indexed evidence and temporal order are independent."""
from .project_facts import CONTINUE, PREPARE, REVISIT, words


INTENT = {"objective", "requirement"}
ACTION = {"activity", "event", "state_change", "outcome"}


def chronology(left, right, timeline):
    if left["source"] == right["source"]:
        order = "before" if left["end"] <= right["start"] else (
            "after" if right["end"] <= left["start"] else "overlap")
        return dict(order=order, basis="source_timestamps")
    a, b = timeline[left["source"]], timeline[right["source"]]
    date_order = ordinal_order(a["recorded_on"], b["recorded_on"])
    explicit = (ordinal_order(a["position"], b["position"])
                if a["explicitly_ordered"] and b["explicitly_ordered"] else None)
    if date_order and explicit and date_order != explicit:
        return dict(order="unknown", basis="conflicting_recording_metadata")
    if date_order:
        return dict(order=date_order, basis="recording_date")
    if explicit:
        return dict(order=explicit, basis="explicit_project_order")
    return dict(order="unknown", basis="recording_order_unavailable")


def ordinal_order(left, right):
    if left and right and left != right:
        return "before" if left < right else "after"
    return None


def evaluate(left, right, timeline):
    a, b = sorted((left, right), key=lambda item: item["id"])
    across = a["source"] != b["source"]
    order = chronology(a, b, timeline)
    shared_words = words(a["text"]) & words(b["text"])
    a_ids, b_ids = set(a["body"]["identifiers"]), set(b["body"]["identifiers"])
    shared_ids = a_ids & b_ids
    a_action, b_action = a["body"].get("proposition"), b["body"].get("proposition")
    an_exact_claim = (a_action and b_action and a_action["identifier"] and all(
        a_action[label] == b_action[label] for label in ("action", "target", "identifier")))

    def link(kind, state, method, explanation, first=a, second=b, uncertainty=""):
        time = chronology(first, second, timeline)
        if time["order"] == "unknown":
            uncertainty = " ".join(filter(None, [uncertainty, "Cross-recording order is unresolved."]))
        return (first["id"], second["id"], kind, state,
                dict(method=method, explanation=explanation, uncertainty=uncertainty, chronology=time))

    if (an_exact_claim and a_action["positive"] != b_action["positive"] and a["speech"] != b["speech"]
            and not ({a["kind"], b["kind"]} & INTENT)):
        if order["order"] == "overlap" and not across:
            yield link("conflicting_evidence", "contradicted", "explicit_opposition",
                       "Speech and visual evidence assert opposing states in overlapping source time.",
                       uncertainty="The conflict does not determine which account is correct.")
        elif across:
            yield link("conflicting_evidence", "candidate", "explicit_opposition",
                       "Speech and visual evidence describe opposing states for the same identifier.",
                       uncertainty="The recordings may show different moments or a genuine change.")

    if not across:
        return
    if len(shared_words) < 2 and not shared_ids:
        return

    plan, result = (a, b) if a["kind"] in INTENT else (b, a)
    if plan["kind"] in INTENT and result["kind"] == "outcome":
        time = chronology(plan, result, timeline)
        if an_exact_claim and a_action["positive"] and b_action["positive"]:
            clear = not result["body"].get("uncertainty")
            state = ("supported" if time["order"] == "before" and clear else
                     "unresolved" if time["order"] != "before" else "candidate")
            uncertainty = {
                "supported": "Supported by the explicit identifier and indexed visual outcome.",
                "unresolved": "The evidence cannot place the observed action after the stated plan.",
                "candidate": "The visual record carries uncertainty about the observed outcome.",
            }[state]
            yield link("fulfillment", state, "explicit_action_object",
                       "A stated plan and a visual outcome name the same action and object identifier.",
                       plan, result, uncertainty)
            if time["order"] in {"before", "after"}:
                earlier, later = (plan, result) if time["order"] == "before" else (result, plan)
                yield link("precedes", "supported", "recording_chronology",
                           "Recording metadata establishes the relative order of these related claims.", earlier, later)
        elif not (a_ids and b_ids and not shared_ids):
            yield link("fulfillment", "candidate", "local_text_match",
                       "The stated plan and visual outcome share indexed terms.", plan, result,
                       "Shared wording cannot establish completion of this plan.")

    if a["kind"] == b["kind"] == "entity":
        if a_ids and b_ids and not shared_ids:
            return
        yield link("related_entity", "candidate", "identifier_match" if shared_ids else "local_text_match",
                   "The entity descriptions share " + ("an indexed identifier." if shared_ids else "indexed terms."),
                   uncertainty="The index does not establish that both recordings show the same entity.")
    elif a["kind"] == b["kind"] == "location":
        yield link("location_revisit", "candidate", "local_text_match",
                   "The recordings describe similarly named locations.",
                   uncertainty="Place identity or a return visit remains unconfirmed.")
    elif a["kind"] == b["kind"] == "topic":
        exact = " ".join(a["text"].casefold().split()) == " ".join(b["text"].casefold().split())
        yield link("shared_topic", "supported" if exact else "candidate", "label_match" if exact else "local_text_match",
                   "The indexed topic wording is identical." if exact else "The indexed topics share terms.")
    elif a["kind"] in ACTION and b["kind"] in ACTION:
        later, prior = (a, b) if order["order"] == "after" else (b, a)
        kind = ("continuation" if CONTINUE.search(later["text"]) else
                "location_revisit" if REVISIT.search(later["text"]) else "related_activity")
        yield link(kind, "candidate", "local_text_match", "The recorded activities share indexed terms.", prior, later,
                   "A shared activity description cannot establish continuity or causation.")

    reference, referenced = (a, b) if a["kind"] == "reference" else (b, a)
    if reference["kind"] == "reference" and referenced["kind"] in ACTION | INTENT:
        clear = bool(shared_ids and chronology(referenced, reference, timeline)["order"] == "before")
        yield link("earlier_reference", "supported" if clear else "candidate",
                   "explicit_reference" if clear else "local_text_match",
                   "The speech explicitly refers back to an earlier recording and shares an indexed anchor.",
                   referenced, reference,
                   "The referenced event remains uncertain." if not clear else "This records the speaker's reference.")
    activity, objective = (a, b) if b["kind"] in INTENT else (b, a)
    if activity["kind"] in ACTION and objective["kind"] in INTENT and PREPARE.search(activity["text"]):
        yield link("preparation", "candidate", "local_text_match",
                   "The preparation and objective share indexed terms.", activity, objective,
                   "Wording alone cannot establish why the activity occurred.")
