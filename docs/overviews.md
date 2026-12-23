Week 2
1 week to go

Caught Slacking
Timelapses of people coding, and the seconds they drifted off. Find the unfocused time.


Wanted: focus detectives
A timelapse records someone's screen while they code and speeds it up. Most of it is real work. Some of it is Fortnite.

Hack Clubbers watched thousands of these and marked every stretch where the person stopped working on their project.

What you get
6,060 timelapses from 424 people, each with the seconds a reviewer marked as unfocused. About 1 in 6 has any.

What you do
Build a model that finds the unfocused seconds in a timelapse. Ship your repo and we run your code on 1,555 timelapses from 120 people who aren't in the data. This round runs three weeks.

Scoring
Higher wins. We line up your unfocused seconds with the reviewers' across every hidden timelapse. F1 counts both: the unfocused time you find, and the focused time you wrongly flag. Flagging every second scores under 0.1.

def overlap(a, b):
    return sum(max(0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)

def merge(spans, duration):  # clip to the timelapse, join stretches that overlap
    out = []
    for s, e in sorted((max(0, s), min(e, duration)) for s, e in spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        elif s < e:
            out.append([s, e])
    return out

def f1(actual, predicted, durations):  # one list of [start, end] pairs per timelapse, same order
    predicted = [merge(p, d) for p, d in zip(predicted, durations)]
    found = sum(overlap(a, p) for a, p in zip(actual, predicted))
    total = sum(e - s for v in actual + predicted for s, e in v)
    return 2 * found / total if total else 1.0
What your code gets and how it runs comes with shipping.