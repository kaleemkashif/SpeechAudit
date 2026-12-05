"""Compact, printable findings derived from aggregate checks only."""
from html import escape


def brief(r):
    def e(x):
        return escape(str(x))

    splits = r["splits"]
    checks = {c["id"]: c for c in r["checks"]}
    def data(k):
        return checks.get(k, {}).get("data") or {}

    total = sum(v["files"] for v in splits.values())
    decoded = sum(v.get("analyzed") or 0 for v in splits.values())
    coverage = f"{decoded:,} of {total:,} recordings decoded" if any(
        v.get("analyzed") is not None for v in splits.values()) else f"{total:,} recordings listed"
    rates = data("sampling_rate").get("rates", {})
    opts = r.get("options", {})
    labels = {"train":"Training","dev":"Development","eval":"Evaluation","test":"Test"}
    def name(k):
        return labels.get(k,k)
    def col(k):
        return [v.get(k,0) for v in data("sanity").values()]
    def cell(v):
        return "—" if v is None else f"{v:,}"
    rows = []
    edges = {}
    dc = {}
    for table in checks.get("signal",{}).get("tables",[]):
        if "High DC" in table["columns"]:
            dc = {row[0]:row[table["columns"].index("High DC")] for row in table["rows"]}
    for k,s in splits.items():
        rate = rates.get(k,{})
        hz = list(rate.get("sampling_rates",{}))
        edge = data("vad_trim").get(k,{}).get("untrimmed_pct")
        if edge is not None:
            edges[k] = edge
        values = [name(k),cell(s["files"]),cell(s.get("analyzed")),
                  f"{int(hz[0])/1000:g} kHz" if len(hz)==1 else "Mixed" if hz else "—",
                  f"{edge:.1f}%" if edge is not None else "—",
                  cell(data("sanity").get(k,{}).get("clipped")),cell(dc.get(k))]
        rows.append(values)
    complete = bool(rows) and all(v.get("analyzed")==v["files"] for v in splits.values())
    if complete:
        for row in rows: row.pop(2)
        coverage=f"All {total:,} recordings decoded" if total else "No recordings found"
    columns=["Split","Files"]+([] if complete else ["Decoded"])+["Rate","Long silence","Clipping","DC offset"]
    priority = {"ERROR":0,"FAIL":1,"WARN":2}
    attention = sorted((c for c in checks.values() if c["status"] in priority),
                       key=lambda c:priority[c["status"]])
    skipped = [c for c in checks.values() if c["status"]=="SKIP"]
    headline = {"ERROR":"Audit incomplete","FAIL":"Resolve before training","WARN":"Review before training",
                "SKIP":"Insufficient data","PASS":"No issues flagged","NOTE":"No issues flagged"}.get(r["overall"],"Audit summary")
    meta = ["Synthetic demo" if r.get("synthetic") else opts.get("profile",""),opts.get("method",""),r.get("created","")[:10]]
    out = ['<article class="brief"><small>SpeechAudit &nbsp; / &nbsp; '+e(" · ".join(filter(None,meta)))+'</small>',
           '<h1>'+headline+'</h1><p>'+coverage+f' · Checks to review {len(attention)} · {len(skipped)} skipped</p>']
    def finding(title,body):
        out.append('<div class="finding"><strong>'+e(title)+'</strong><p>'+e(body)+'</p></div>')
    for c in attention:
        key=c["id"]
        d=data(key)
        title,body=c["title"],c["summary"]
        if key=="sanity" and d:
            items=[f"{sum(col(k)):,} {label}" for k,label in
                   [("clipped","flagged for clipping"),("unreadable","unreadable"),("too_short","too short"),("silent_or_empty","without detected activity")] if sum(col(k))]
            if items:
                title="Audio quality"
                body=" · ".join(items)+". "
                if sum(col("clipped")):
                    k=max(d,key=lambda n:d[n].get("clipped",0))
                    body+=f"Start by listening to samples from {name(k)} ({d[k]['clipped']:,} flagged)."
                else: body+="Review flagged files before including them."
        elif key=="vad_trim" and edges:
            title="Silence at the start or end"
            body=f"{sum(v.get('untrimmed_files',0) for v in d.values()):,} recordings exceed {opts.get('edge_max',.25):g} s. "
            if len(set(edges.values()))>1:
                hi,lo=max(edges,key=edges.get),min(edges,key=edges.get)
                body+=f"{name(hi)} {edges[hi]:.1f}% vs {name(lo)} {edges[lo]:.1f}%. "
            body+="Check whether each split used the same trimming settings."
        elif key=="signal" and dc:
            title=f"{sum(dc.values()):,} recordings with a DC offset"
            body="The waveform is off center. Check the recording chain and listen for distortion."
        elif key=="duplicates" and "cross_exact_groups" in d:
            title="Duplicate audio"
            body=""
            if len(splits)>1 and decoded:
                body+=f"Across splits, {d['cross_exact_groups']:,} exact groups and {d['cross_near_pairs']:,} possible pairs. "
            if d["within_split_near"] or d["within_split_exact"]:
                body+=f"Within splits, {d['within_split_exact']:,} exact copies and {d['within_split_near']:,} possible pairs. "
            if d.get("near_complete") is False:
                title+=" · partial search"
                body+=f"Near matching covered {d.get('near_eligible',0):,} of {decoded:,} recordings ({100*d.get('near_eligible',0)/max(decoded,1):.1f}%). Increase the fingerprint budget before ruling out overlap."
            elif not d.get("near_checked"):body+="Near matching was off."
            else:body+="Verify matches before changing splits."
        elif key=="silence_shortcut":
            title="Silence may reveal the class label"
            body+=" Compare the same preprocessing across classes."
        elif key=="speakers":
            body+=" Confirm whether shared speakers are permitted."
        elif key=="transcripts":
            body+=" Check whether repeated prompts are intentional."
        elif key=="metadata":
            body+=" Review the manifest and protocol entries."
        finding(title,body)
    if rows:
        out.append('<h2>Split comparison</h2><table><tr>'+''.join('<th>'+h+'</th>' for h in columns)+'</tr>')
        for row in rows:
            out.append('<tr>'+''.join('<td>'+e(v)+'</td>' for v in row)+'</tr>')
        out.append('</table><small>Long silence is the share of measured recordings with either edge over '+e(opts.get("edge_max",.25))+' s. A dash means unavailable.</small>')
    if skipped:
        names={"classes":"class balance","silence_shortcut":"silence by class","speakers":"speaker overlap","transcripts":"transcript overlap","duplicates":"duplicate comparison"}
        txt=", ".join(names.get(c["id"],c["title"]) for c in skipped)+"."
        if any(c["id"] in ("speakers","transcripts","classes","silence_shortcut") for c in skipped):
            txt+=" Supply labels, speaker IDs or transcripts for the relevant checks."
        finding("Skipped checks",txt)
    if data("duplicates").get("near_checked") is False and not any(c["id"]=="duplicates" for c in attention):
        out.append("<p>Near-duplicate search was disabled.</p>")
    return "".join(out)+"</article>"
