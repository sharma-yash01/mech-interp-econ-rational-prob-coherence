# Wiring: Renders formal tasks/frames into prompts with character spans; consumed by generation,
# token alignment and collection. Called by econ_interp.shared.adaptive, econ_interp.stage0.stimuli.generate.
import re
from econ_interp.shared.io import digest
from econ_interp.shared.frames import describe
from econ_interp.shared.profile_grid import grid


def render(item, template, frame, order):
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
        for i in indices:
            line=f"Option {labels[i]}: {describe(item['options'][i],frame)}"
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
