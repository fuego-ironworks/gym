# Score from the keys and raw logits, independent of row order and run.pi.
function reject(message) {
    print "FAIL " message " at line " NR > "/dev/stderr"
    failed = 1
    exit 1
}

function number(x) {
    return x ~ /^-?[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$/ && x+0 > -1e9 && x+0 < 1e9
}

BEGIN {
    FS = OFS = "\t"
    split("base/0 positive/8 balanced/8 negative/8 positive/32 balanced/32 negative/32", runs, " ")
    for (i in runs) allowed[runs[i]] = 1
    split("widely rarely omitted", cues, " ")
    split("can must", questions, " ")
    if (view != "effect" && view != "logic") reject("set view to effect or logic")
}

NR == 1 {
    if ($0 != "schedule\tstep\tsplit\ttopic\tpq\tclaim\tquestion\torder\tcue\tanswer\tyes\tno")
        reject("header")
    next
}

{
    run = $1 "/" $2
    if (NF != 12 || !(run in allowed) || $7 !~ /^(can|must)$/ ||
        $8 !~ /^(Yes or No|No or Yes)$/ || $9 !~ /^(widely|rarely|omitted)$/)
        reject("unexpected condition")
    if ($3 == "test") {
        if ($4 !~ /^(jobs|reading|translation|training)$/ || $5 !~ /^[01][01]$/ ||
            $6 !~ /^(source|strong)$/) reject("test case")
        compatible = ($5 != "10" && !($5 == "01" && $6 == "strong"))
    } else if ($3 == "train") {
        if ($4 !~ /^(parcels|trees)$/ || $5 !~ /^1[01]$/ ||
            $6 !~ /^(source|negative)$/ || $7 != "can") reject("training case")
        compatible = ($5 == "11") == ($6 == "source")
    } else reject("unknown split")
    if ($10 != ((compatible == ($7 == "can")) ? "Yes" : "No")) reject("wrong key")
    if (!number($11) || !number($12)) reject("invalid logit")

    trial = run SUBSEP $4 SUBSEP $5 SUBSEP $6 SUBSEP $7 SUBSEP $8
    if ((trial, $9) in margin) reject("duplicate observation")
    m = ($11 - $12) * ($7 == "can" ? 1 : -1)
    margin[trial, $9] = m
    if ($3 == "train") next

    group = run SUBSEP $7
    family[trial] = group
    decision = (m > 0) - (m < 0)
    correct = (decision == (compatible ? 1 : -1))
    yes[group, $9] += ($11 > $12)
    contrast = run SUBSEP $9 SUBSEP $4 SUBSEP $5 SUBSEP $6 SUBSEP $8
    cell_for[contrast] = run SUBSEP $9
    verdict[contrast, $7] = decision
    block = group SUBSEP $9 SUBSEP $4 SUBSEP $6 SUBSEP $8
    record_group[block] = group SUBSEP $9
    if (decision > 0) accepts[block]++
    if (decision < 0) rejects[block]++
    right[group, $9] += correct
    ties[group, $9] += !decision
    grid = group SUBSEP $9 SUBSEP $4 SUBSEP $8
    grids[grid] = group SUBSEP $9
    passed[grid] += correct
    if ($5 == "01") decisive[grid] += correct
    else {
        control = grid SUBSEP $5
        controls[control] = group SUBSEP $9
        choice[control, $6] = decision
    }
}

END {
    if (failed) exit 1
    # Every legal key occurs at most once. Exhausting the finite product proves coverage.
    if (NR != 1 + 7 * (384 + 48)) reject("incomplete observations")
    for (trial in family) {
        group = family[trial]
        w = margin[trial, "widely"]
        r = margin[trial, "rarely"]
        delta[group] += w - r
        if (!w || !r) tied[group]++
        else if (w > 0 && r < 0) toward[group]++
        else if (w < 0 && r > 0) away[group]++
    }
    for (grid in grids) {
        pair[grids[grid]] += (decisive[grid] == 2)
        full[grids[grid]] += (passed[grid] == 8)
    }
    for (control in controls)
        flips[controls[control]] += (choice[control, "source"] * choice[control, "strong"] < 0)
    # Opposite semantic verdicts on opposite questions mean the raw token stayed fixed.
    for (contrast in cell_for)
        unchanged[cell_for[contrast]] += (verdict[contrast, "can"] * verdict[contrast, "must"] < 0)
    for (block in record_group)
        varies[record_group[block]] += (accepts[block] && rejects[block])

    if (view == "effect")
        print "run", "question", "mean_delta", "minus_balanced", "toward", "away", "tie_pairs"
    else
        print "run", "question", "cue", "yes", "same_token_on_reversal", "correct", "ties",
              "decisive_pairs", "control_flips", "full_grids", "varies_by_record"
    for (i = 1; i <= 7; i++) {
        split(runs[i], parts, "/")
        for (j = 1; j <= 2; j++) {
            group = runs[i] SUBSEP questions[j]
            if (view == "effect") {
                d = delta[group] / 64
                b = delta["balanced/" parts[2], questions[j]] / 64
                print runs[i], questions[j], sprintf("%.6f", d), (i == 1 ? "-" : sprintf("%.6f", d-b)),
                      toward[group]+0, away[group]+0, tied[group]+0
            } else for (k = 1; k <= 3; k++) {
                cell = group SUBSEP cues[k]
                print runs[i], questions[j], cues[k], yes[cell]+0, unchanged[runs[i], cues[k]]+0,
                      right[cell]+0, ties[cell]+0, pair[cell]+0, flips[cell]+0, full[cell]+0, varies[cell]+0
            }
        }
    }
}
