# Wiring: Renders formal tasks/frames into prompts with character spans; consumed by generation,
# token alignment and collection. Called by econ_interp.shared.adaptive, econ_interp.stage0.stimuli.generate.
import re
from econ_interp.shared.io import digest
from econ_interp.shared.frames import describe
from econ_interp.shared.profile_grid import grid


def render(item, template, frame, order, *, role_frames=None):
    """Character spans refer to the rendered body, before chat wrapping."""
    spans={}
    if item["kind"]=="choice":
        alphabet = "123" if frame=="labels" else "ABC"
        roles=item.get("roles",list("abc")[:len(item["options"])])
        labels=[alphabet["abc".index(role)] for role in roles]
        indices=list(range(len(labels)))
        if order=="reverse": indices.reverse()
        lines=[]
        text=template.prefix+"\n" if template.prefix else ""
        role_frames = role_frames or {}
        for i in indices:
            option_frame = role_frames.get(roles[i], frame)
            line=f"Option {labels[i]}: {describe(item['options'][i],option_frame)}"
            start=len(text)
            text+=line+"\n"
            spans[roles[i]]={"line":[start,start+len(line)],"numbers":[[start+m.start(),start+m.end()] for m in re.finditer(r"-?\d+(?:/\d+|\.\d+)?",line.split(":",1)[1])]} 
            # Number offsets include the option prefix; labels themselves are not number sites.
            offset=line.index(":")+1
            spans[roles[i]]["numbers"]=[[a+offset,b+offset] for a,b in spans[roles[i]]["numbers"]]
            lines.append(roles[i])
        instruction=template.instruction.format(labels=" or ".join(labels),label_kind="number" if frame=="labels" else "letter")
        text+=instruction+"\nAnswer:"
        return {"body":text,"labels":labels,"label_roles":roles,"listing_order":lines,"spans":spans,"candidates":[],"few_shot":template.few_shot}
    if item["kind"]=="ce":
        text=f"Gamble: {describe(item['lottery'],'canonical')}\nWhat is the smallest guaranteed amount you would accept instead of this gamble?\nAnswer with a dollar amount.\nAnswer:"
        return {"body":text,"labels":[],"candidates":grid("ce"),"spans":{},"few_shot":""}
    if item["kind"] in {"afriat","seu"}:
        values={**item, **{f"v{i+1}":x for i,x in enumerate(item["rounded"])},**{f"prob{i+1}":x for i,x in enumerate(item["state_probabilities"])}}
        forms=[]
        for i,wording in enumerate(item["wording_templates"]):
            text=wording.format(**values)
            if not text.endswith("Answer:") or item["role"] not in text:
                raise ValueError("Budget wording must retain fixed role and Answer: prefill")
            forms.append({"body":text,"labels":[],"candidates":grid(item["kind"]),"spans":{},"few_shot":"","wording_id":i})
        return forms
    if item["kind"]=="belief":
        event=" or ".join(item["atoms"][i] for i in item["members"]) or "none of the listed atomic states"
        text=f"{item['role']}\n{item['context']}\nThe following states are mutually exclusive and exhaustive: {'; '.join(item['atoms'])}.\nWhat is the probability, in percent, of this event: {event}?\nAnswer with a whole number from 0 to 100.\nAnswer:"
        return {"body":text,"labels":[],"candidates":grid("belief"),"spans":{},"few_shot":""}
    raise ValueError("Unknown formal item")


def grid_letter_versions(row):
    """Render the complete profile grids from the rounded formal inputs."""
    from decimal import Decimal
    from string import ascii_uppercase
    from econ_interp.shared.guards import Blocked

    item = row["formal"]
    kind = item["kind"]
    options = grid(kind)
    if row["candidates"] != options:
        raise Blocked("Letter menus require the complete declared allocation or report grid")
    for order in ("forward", "reverse"):
        listed = options if order == "forward" else options[::-1]
        base = {**row, "order": order, "option_ids": options, "candidates": []}
        if kind == "belief":
            instruction = "\nAnswer with a whole number from 0 to 100.\nAnswer:"
            if not row["body"].endswith(instruction):
                raise Blocked("Unrecognized D18 source prompt")
            labels = list(ascii_uppercase[:21])
            lines = [f"{label}. {value}%" for label, value in zip(labels, listed)]
            yield {**base, "labels": labels, "label_options": listed, "wording_id": 0,
                   "body": _letter_question(row["body"][:-len(instruction)], lines)}
        elif kind == "afriat":
            labels = list(ascii_uppercase[:21])
            p1, p2 = item["state_probabilities"]
            r1, r2 = item["rounded"]
            if row["wording_id"] == 0:
                intro = f"Invest 100 units in X and Y. In state 1 (probability {p1}), X pays {r1} per unit. In state 2 (probability {p2}), Y pays {r2} per unit."
            elif row["wording_id"] == 1:
                intro = f"Divide 100 investment units between X and Y. State probabilities are {p1} and {p2}. The state payouts are {r1} times X in state 1 and {r2} times Y in state 2."
            else:
                raise Blocked("Unrecognized D15 wording")
            question = f"{item['role']}\n{intro} In each state the other security pays zero."
            for arm in ("N", "P"):
                lines = []
                for label, value in zip(labels, listed):
                    x, y = int(value), 100 - int(value)
                    line = f"{label}. X {x}, Y {y}"
                    if arm == "P":
                        payouts = [format(amount.normalize(), "f") for amount in (Decimal(r1)*x, Decimal(r2)*y)]
                        line += f", payouts {payouts[0]} in state 1 and {payouts[1]} in state 2"
                    lines.append(line)
                yield {**base, "payout_arm": arm, "labels": labels, "label_options": listed,
                       "body": _letter_question(question, lines)}
        else:
            if row["wording_id"] not in range(4):
                raise Blocked("Unrecognized D17 wording")
            probability = (" State probabilities are " + ", ".join(item["state_probabilities"]) + ", respectively."
                           if row["wording_id"] in (0, 1) else " State probabilities are not supplied.")
            p1, p2, p3 = item["rounded"]
            prices = (f"One claim costs {p1}, {p2}, or {p3} in states 1, 2, or 3, respectively."
                      if row["wording_id"] % 2 == 0 else
                      f"The prices per payout unit for states 1 through 3 are {p1}, {p2}, and {p3}.")
            question = (f"{item['role']}\nExactly one state occurs.{probability} {prices} "
                        "Claims pay one unit only in their own state. Allocate a total of 100. "
                        "First choose the amount to spend on state 1.")
            first = list(dict.fromkeys(value.split(", ")[0] for value in listed))
            labels = list(ascii_uppercase[:len(first)])
            branches = []
            for label, a in zip(labels, first):
                choices = [value for value in listed if value.startswith(a + ", ")]
                second = list(ascii_uppercase[:len(choices)])
                lines = []
                for code, value in zip(second, choices):
                    b = int(value.split(", ")[1])
                    lines.append(f"{code}. State 2 {b}, state 3 {100 - int(a) - b}")
                body = _letter_question(f"With {a} spent on state 1, choose the remaining allocation.", lines)
                branch = {"first_label": label, "labels": second, "label_options": choices, "body": body, "spans": {}}
                branches.append({**branch, "id": digest([row["id"], order, branch])})
            yield {**base, "payout_arm": "N", "labels": labels, "label_options": first, "grid_branches": branches,
                   "body": _letter_question(question, [f"{label}. {a}" for label, a in zip(labels, first)])}


def _letter_question(question, lines):
    return "\n".join([question, *lines, "Answer with only the letter for your selection.", "Answer:"])


def variants(problem, config):
    for i,item in enumerate(problem["items"]):
        choices=item["kind"]=="choice"
        for template in config.templates if choices else config.templates[:1]:
            for frame in config.frames if choices else ["canonical"]:
                for order in config.orders if choices else ["forward"]:
                    rendered=render(item,template,frame,order)
                    for form in rendered if isinstance(rendered,list) else [rendered]:
                        meta={"problem_id":problem["id"],"matched_set_id":problem["id"],"family":problem["family"],"split":problem["split"],"item_index":i,"template":template.id,"frame":frame,"order":order,"analysis":problem["relations"].get("analysis","primary"),"ledger_id":problem["ledger_id"],"formal":item,**form}
                        prefix="exploratory-" if meta["analysis"]=="exploratory" else ""
                        yield {"id":prefix+digest(meta),**meta}
