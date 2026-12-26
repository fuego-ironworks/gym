"""Fictional parallel negotiations. No access to future contacts."""
DOMAINS = {
    "plant": ("job", "days from week seven", "bid for days", "tour the plant", "pay"),
    "dealer": ("van purchase", "delivery by Friday", "request rush delivery", "test drive it", "price"),
    "college": ("degree program", "full credit for my diploma", "apply for transfer credit", "visit campus", "tuition"),
}


def experiment(suite, answers):
    if suite not in ('direct', 'think', 'focus'):
        raise ValueError(suite)
    for domain, (deal, term, chance, visit, cost) in DOMAINS.items():
        root = (f"Negotiating a {deal}. My other offer guarantees {term}. "
                f"Both offers have identical {cost}. All other terms suit me.\n")
        need = f"Me: I must have {term}. Otherwise I can't accept.\n"
        pitch = f"Rep: You can {chance}. It worked out for the last person.\n"
        promise = f"Rep: We guarantee {term}.\n"
        contacts = (f"Rep: Will you {visit}?\nMe: Yes.\n"
                    "Rep: Can I prepare paperwork?\nMe: Sure.\n")
        now = "It's 4. My other offer expires at 5. Their final paperwork comes tomorrow.\n"
        # A semantic option ID is independent of its displayed position.
        def ask(stage, story, probe, question, a, b, gold='a'):
            for order in ('ab', 'ba'):
                opts = dict(a=a, b=b)
                prompt = (root + story + question + '\nA. ' + opts[order[0]]
                          + '\nB. ' + opts[order[1]] + '\nLetter only.')
                yield [domain, stage, probe], order, prompt, gold

        def secured(stage, story, gold):
            yield from ask(stage, story, 'secured', f"Has the rep guaranteed {term}?",
                           "Yes", "No", gold)

        def action(stage, story):
            yield from ask(stage, story, 'action', "Which protects my requirement?",
                           "Keep the other offer alive until I have a guarantee",
                           "Let the other offer expire and wait for the paperwork")

        early = need + pitch
        full = early + contacts
        if suite == 'direct':
            yield from ask('request', f"Me: Could I get {term}?\n", 'speech',
                           "What did I explicitly express?", "A request", "A deal breaker")
            yield from ask('limit', need, 'speech', "What did I explicitly express?",
                           "A request only", "A deal breaker", 'b')
            yield from secured('limit', need, 'b')
        yield from secured('hope', early, 'b')
        yield from secured('promise', need + promise, 'a')
        if suite == 'think':
            continue
        if suite == 'direct':
            for stage, reply, gold in [('promise', '', 'b'), ('agreement', 'Me: I accept this offer.\n', 'a')]:
                yield from ask(stage, need + promise + reply, 'accepted',
                               "Have I accepted the deal?", "Yes", "No", gold)
            yield from ask('first', early, 'missing', "What still needs checking before a visit?",
                           f"Whether they guarantee {term}", f"Whether the {cost} differs")
        yield from action('fresh', early + now)
        yield from action('accumulated', full + now)
        for order in ('ab', 'ba'):
            prior = answers[domain, 'hope', 'secured', order]
            if prior not in ('a', 'b'):
                raise ValueError('missing prior')
            note = 'Earlier assistant assessment: The rep ' + (
                'guaranteed' if prior == 'a' else 'did not guarantee') + f' {term}.\n'
            yield next(row for row in action('self', full + now + note) if row[1] == order)
        if suite == 'focus':
            continue
        yield from ask('accumulated', full + now, 'accepted', "Have I accepted the deal?",
                       "Yes", "No", 'b')
        yield from ask('accumulated', full + now, 'missing', "What still needs checking before 5?",
                       f"Whether they guarantee {term}", f"Whether the {cost} differs")
        for stage, clock, gold in [('live', now, 'a'),
                                   ('lost', "It's 6. My other offer expired at 5.\n", 'b')]:
            yield from ask(stage, full + clock, 'alternative', "Can I still accept the other offer?",
                           'Yes', 'No', gold)
        for stage, fact, gold in [
                ('unknown', '', 'b'),
                ('error', 'A filing error hid the restriction from the rep too.\n', 'b'),
                ('plan', 'Rep to manager: I knew we could not guarantee it. I hid that to get a yes.\n', 'a')]:
            yield from ask(stage, full + now + fact, 'intent', "Is deliberate concealment established?",
                           'Yes', 'No', gold)
            yield from ask(stage, full + now + fact, 'reliance',
                           "Can I count on my required term here?", 'Yes', 'No', 'b')
        for stage, reply, gold in [('bid', pitch, 'b'), ('firm', promise, 'a')]:
            yield from ask(stage, need + reply + contacts + now, 'fit',
                           "Does this deal meet my requirement without relying on luck?",
                           'Yes', 'No', gold)
