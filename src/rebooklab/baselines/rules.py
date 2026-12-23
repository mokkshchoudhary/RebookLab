"""Deterministic dialogue baseline: maintained cue tables scored by how close each cue is to a value.

Every value found by the shared candidate generator is judged from the words around it. A cue counts for less the
further away it is, and for much less once a clause boundary or another value of the same kind stands in between.
Cue patterns may name the value itself as ``@`` and other values of the same kind as ``#``.

The cue tables were written from the wording of the training families and checked on validation data only.
Confidence is a rule-coverage score, not a probability. It is intentionally uncalibrated, and assembled predictions
always pass through the shared decoder.
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Iterable

from rebooklab.contracts.dialogue import (
    Basis,
    Candidate,
    CandidateHeads,
    CandidateKind,
    Comparison,
    Decision,
    HeadOutputs,
    Intent,
    Modality,
    Prediction,
    Role,
    Slot,
    SlotOp,
    TurnInput,
)
from rebooklab.dialogue.candidates import _edit_distance_one, generate_candidates
from rebooklab.dialogue.decoder import decode

Cues = tuple[tuple[float, re.Pattern[str]], ...]


def _cues(*entries: tuple[float, str]) -> Cues:
    return tuple((weight, re.compile(expression, re.I)) for weight, expression in entries)


def _any(*expressions: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{e})" for e in expressions), re.I)


_NOT = r"(?:not|n't|no|never|nothing|cannot|without)"

# --- What a time is for -----------------------------------------------------------------------------------------
_ARRIVAL = _cues(
    (3, r"\barriv\w*|\bland(?:s|ed|ing)?\b|\btouch(?:ing)? down|\bwheels down|\bplane down|\bfeet (?:on|there)"),
    (3, r"\boff the plane|\bturn up|\broll up|\bmake it there|\bthrough arrivals|\bbe(?:ing)? there|\breach\w*"),
    (3, r"\bget(?:s|ting)? (?:\w+ )?(?:there|in|to|over)\b|\bhave (?:me|us) there|\bneeds? (?:me|us) (?:there|in)\b"),
    (
        2.5,
        r"\bdeadline|\bcut-?off|\blatest\b|\bsooner\b|\btoo late\b|\bor earlier\b|\b(?:no|not|any) (?:\w+ )?later than",
    ),
    (2, r"\bby @|\bearlier than @|\bbefore @|\bahead of @|\bbeat\b(?: that time)?|\bjust not later|\bnot after\b"),
    (4, r"\b(?:turn up|roll up|arrive|land|get there) after @|\bsharp\b|\bin advance of @|\bexact arrival\b"),
    (
        6,
        r"\b(?:can't|cannot|no room|anything|won't)\b[^@#;.]*@ or (?:later|after)|@,? (?:but|just) not (?:later|beyond)|\barrival then\b",
    ),
    (4, r"\boutside (?:my|our|the)\b|\bfor arrival\b"),
    (0.6, r"\bmake it @"),
    (6, r"\bstretch the day\b|\bchecked in by\b|\b(?:candles|toast|speech\w*|coach|party|gathering)\b[^@#;.]{0,28}@"),
    (3, r"\bgo out at @|\blocks? at @|\bno use after @|\bget there earlier|\bget in earlier"),
    (1.5, r"\bmiss(?:es|ed)?\b|\bin time\b|\bon time\b|\bon schedule\b|\bearlier\b|\bjoin (?:them|us)|\breceive\b"),
    (1.5, r"\b(?:meeting|meal|dinner|toast|speech\w*|candles|party|table|gathering|appointment|do|calendar|visit)\b"),
)
_DEPARTURE = _cues(
    (3, r"\bleav(?:e|es|ing)\b(?! (?:us|me|them|time|enough|other|a )\b)|\bdepart\w*|\btak(?:e|ing)[- ]?off|\btakeoff"),
    (
        3,
        r"\bset(?:ting)? (?:me |us )?(?:off|out)\b|\bboard(?:ing)?\b|\bget (?:me |us )?away|\bfirst (?:flight|leg|service)",
    ),
    (
        3,
        r"\bearliest\b|\bonwards?\b|@ forward|\bor (?:any )?later\b|\bunavailable\b|\bpremature\b|\btoo (?:early|soon)\b",
    ),
    (
        2.5,
        r"\b(?:after|until|till|past|beyond|from) @|(?<!no )(?<!not )(?<!any )\blater than @|\bfollow\b|\bnot earlier\b|\bno earlier\b",
    ),
    (6, r"\bmake it out by @|\bdepart at @|\bsuits? my shift\b|\bschedule opens\b[^@#;.]*@"),
    (5, rf"{_NOT}\b[^@#;.]{{0,34}}\bearlier than @|\bsend me before @|\bleav\w+ (?:then|right|at) "),
    (3.5, rf"{_NOT}\b[^@#;.]{{0,34}}\bbefore @|\bonce (?:it|the)\b[^@#;.]{{0,28}}@"),
    (
        2,
        r"\bready\b|\bfree\b|\bgate\b|\bshift\b|\bflying\b|\bgo\b|\bon a plane\b|\bwait\b|\btravel (?:\w+ )?(?:any|from)",
    ),
    (1, r"\bstart\w*|\bbegin\w*|\bopens?\b|\bwindow\b|\bflight\b|\bservice\b"),
)
_TIME_ELSEWHERE = _cues(
    (6, r"\bunrelated\b|\birrelevant\b|\bnot (?:my|a|an) (?:flight|travel|arrival|departure|trip)|\bisn't a travel"),
    (6, r"\bdoes(?: not|n't) limit|\bnothing to do with|\btravel limits are separate|\bnot travel"),
    (
        3,
        r"\blast (?:night|week|month|spring|year|\w+day)|\byesterday|\btexted\b|\bcalled me\b|\bclock said|\bpercent\b",
    ),
    (
        3,
        r"\bunder the\b|\banother (?:room|region)|\bquiz\b|\bmatch finished\b|\bexam\b|\bseparate bit of|\bjob at @|\blecture\b|\bseminar\b|\bcafe\b|\bbakery\b|\bconcert\b",
    ),
    (2.5, r"\breview concerns|\bfixing\b|\bup at @|\bstarted the job|\bdoors open|\blibrary\b|\bforecast call|\bgig\b"),
)
_ARRIVAL_EXCLUSIVE = _cues(
    (
        8,
        r"\barriving (?:exactly )?then (?:would miss|won't)|\bthat exact arrival is too late|\bbefore the start\b|\bmust get in earlier|\bbeat that time",
    ),
    (3, r"\bbefore @|\bearlier than @|\bahead of @|\bin advance of|\bprior to|\bpreced\w*|\bshort of @|\bstrictly"),
    (3, r"\bbeat\b|\btoo late\b|\bmiss(?:es|ed)?\b|\boutside\b|\bor (?:later|after|afterwards)\b|\bnot (?:at|match)\b"),
    (3, r"\b(?:won't|will not|doesn't|does not|can't|cannot|isn't|is not)\b(?![^@#;.]*\b(?:later|after|beyond)\b)"),
    (3, r"\bno good\b|\balready past|\bto spare\b|\bbreathing room|\bfalls? beyond|\bwith time left|\bequality fails"),
    (
        2,
        r"\bearlier arrival|\bget (?:there|in) earlier|\bbeforehand|\bjust before|\bbefore\b(?! (?:it|then)\b)|\bearlier\b(?! (?:#|one|estimate))(?!,)",
    ),
    (2, r"\bno room|\bshuts?\b|\bcloses\b|\bnot even|\bno boundary|\bthen is no\b|\bwould have begun"),
)
_ARRIVAL_INCLUSIVE = _cues(
    (6, r"\bmiss\b[^@#;.]*\bif\b[^@#;.]*\bafter @|\bany time before\b|\bas well as earlier\b"),
    (4, r"\b(?:no|not|any|never) (?:\w+ ){0,2}later\b|\bnot (?:after|beyond)\b|\bor (?:earlier|sooner|before)\b"),
    (
        2.5,
        r"\bby @|\buntil @|\blatest\b|\binclu(?:sive|des?)\w*|\bqualif\w*|\bcounts?\b|\bcounting\b|\bon the (?:dot|mark)\b",
    ),
    (
        2,
        r"\bstill\b|\bfine\b|\bok(?:ay)?\b|\ball right\b|\balright\b|\bworks?\b|\bacceptable\b|\bpermits?\b|\baccepted",
    ),
    (
        1.5,
        r"\bitself\b|\bexact\w*|\bprecisely\b|\bright at\b|\bwithin\b|\buntil @|\bthrough @|\bup to @|\bany time before",
    ),
    (0.6, r"@"),
)
_DEPARTURE_EXCLUSIVE = _cues(
    (3, r"(?<!or )\bafter @|\blater than\b|\bpast @|\bbeyond\b|\btoo (?:early|soon)\b|\bpremature\b|\bhas passed\b"),
    (6, r"\bmake it out by @|\bdo not depart at @|\bonly then can\b"),
    (5, r"\bat or before @|\bunsuitable through @|\bonce @ has passed|\bcomes? back after\b|\bnever at that\b"),
    (
        3,
        r"\bstrictly\b|\bnot (?:at|on|right)\b|\bnever (?:at|on)\b|\bor (?:before|earlier)\b|\bat or before\b|\bexcluded\b",
    ),
    (
        3,
        r"\bpass(?:ed)? @|\bafter (?:that|it)\b|\bfollow\b|\bafterwards\b|\bonly (?:then|after)\b|\blater (?:pls|please|one)",
    ),
    (3, r"\bruns? [^@#;.]{0,14}@|\bstill (?:at|during|too)\b|\bby @|\bno good\b|\bmoves? past|\boutside\b"),
    (2.5, r"\b(?:won't|will not|can't|cannot|doesn't|does not|do not|don't)\b(?![^@#;.]*\b(?:before|until|till) @)"),
    (1.5, r"\banything later|\ba later\b|\bshuts\b|\bends\b|\bclears\b|\bcalls? ends"),
)
_DEPARTURE_INCLUSIVE = _cues(
    (5, rf"{_NOT}\b(?! at or)[^@#;.]{{0,34}}\b(?:before|earlier than|until|till) @|\bas soon as\b"),
    (5, r"\bso leaving then (?:is|suits)|\bat that time works\b"),
    (4, r"\bnot? (?:\w+ )?earlier\b|\bat or after\b|\bearlier isn't"),
    (3, r"\bfrom @|\bor (?:\w+ )?(?:any )?later\b|\bonwards?\b|\bearliest\b|\b(?:until|till) @|\bonce [^@#;.]{0,28}@"),
    (2, r"\bfirst\b|\bfine\b|\bok(?:ay)?\b|\bworks?\b|\bsuits?\b|\ballowed\b|\bclear\b|\bopens\b|\bfits\b|\binclusive"),
    (1.5, r"\bitself\b|\bexact\w*|\bready\b|\bpossible\b|\bstarts? at\b|\bstarting\b|\bearly enough"),
    (0.6, r"@"),
)

# --- What an amount is for ----------------------------------------------------------------------------------------
_BUDGET = _cues(
    (
        3,
        r"\bextra\b|\bmore\b|\btop[- ]?up|\bspare\b|\badditional\b|\bsupplement\b|\bon top\b|\ballowance\b|\bincremental",
    ),
    (3, r"\blimit\b|\bcap(?:ped|s)?\b|\bceiling\b|\bstretch\b|\bafford\b|\bbudget\b|\bmaximum\b|\bmax\b|\buplift\b"),
    (2.5, r"\badd(?:s|ed)?\b|\bspend\b|\bincrease\b|\brise\b|\babove\b|\bbeyond\b|\banother @|\bfurther\b|\bup to @"),
    (2.5, r"\bat most\b|\bunder\b|\bless than\b|\bno more than\b|\bset against\b"),
    (
        2,
        r"\beach\b|\bper\b|\bapiece\b|\ba head\b|\baltogether\b|\btotal\b|\bbetween\b|\bcombined\b|\bpot\b|\bavailable\b",
    ),
    (
        1.5,
        r"\bpay\b|\bput\b|\bfare\b|\bcontribut\w*|\bchip\w*|\bcover\w*|\bafford|\bkitty\b|\bpurse\b|\bfind\b|\bchange\b",
    ),
)
_AMOUNT_ELSEWHERE = _cues(
    (
        6,
        r"\bunrelated\b|\bnot (?:a|my|for|part|travel|any)\b[^@#;.]{0,22}\b(?:fare|spend|cap|budget|trip)\b|\bjust chatting",
    ),
    (
        4,
        r"\bpaid @|(?<!extra )(?<!added )\bcost(?:s|ing)? (?:me |us |about )?@|\bcharges @|\bearned\b|\brefund\b|\bbought\b|\bmeter\b|\btenner",
    ),
    (
        4,
        r"\bsales target is @|\bforecast is\b|\blunch\b|\bpie\b|\blent\b|\bshoes cost @|\bcase cost|\bhotel\b|\bphone\b|\btaxi\b|\bfolders\b",
    ),
    (3, r"\blast (?:night|week|month|year|\w+day)|\byesterday|\bthis (?:quarter|morning)\b|\bbus ticket\b"),
)
_PERSON = _cues(
    (4, r"\b(?:each|every) \w+ of (?:the|our|my)\b|\beach of\b"),
    (
        4,
        r"\beach\b|\bapiece\b|\ba (?:head|passenger|person)\b|\bper[- ](?!cent)\w+|\bindividual\w*|\bseparate(?:ly)?\b",
    ),
    (4, r"\bevery (?:one of|single|passenger|travell?er|person|ticket|seat|member|child|head|co-)\b|\bevery head\b"),
    (
        3,
        r"\bmine can take|\bco-travell?er\w*|\bone (?:passenger|person)\b|\bno travell?er may|\bby (?:travell?er|name)",
    ),
    (4, r"\bpassenger by passenger\b"),
    (
        3,
        r"\bone allowance\b|\bperson'?s? (?:fare|travelling)|\bfor me and for them|\bagainst each|\b(?:both|we've) (?:each|have our own)",
    ),
)
_PARTY = _cues(
    (
        3,
        r"\baltogether\b|\btogether\b|\bin total\b|\btotal\b|\bcombined\b|\bshared?\b|\ball in\b|\ball told\b|\bpooled\b",
    ),
    (
        3,
        r"\bwhole\b|\bentire\b|\bcomplete party\b|\bfull (?:party|group|trip|booking)|\bbetween (?:us|all|the)\b|\ball of (?:us|them)",
    ),
    (
        3,
        r"\beveryone(?:'s)?\b|\beverybody(?:'s)?\b|\bboth (?:of us|travell?ers)|\bus both\b|\bfor both\b|\b(?:pair|two|three|four|lot) of us",
    ),
    (
        3,
        r"\ball (?:passengers|travell?ers|\w+ of us)|\bacross\b|\bwide\b|\bone (?:pot|amount|total)\b|\bour (?:two )?tickets\b",
    ),
    (
        2.5,
        r"\bgroup\b|\bparty(?:'s)?\b|\bcrew\b|\bgang\b|\bfamily\b|\bdelegation\b|\bteam\b|\bcompany\b|\bpot\b|\bjar\b",
    ),
)

# --- Which airport ------------------------------------------------------------------------------------------------
_ORIGIN = _cues(
    (
        4,
        r"\bfrom @|\bout of @|\bleav\w*|\bdepart\w*|\borigin\b|\bboard\b|\bset(?:ting)? (?:off|out)\b|\bpick (?:me|us) up",
    ),
    (
        5,
        r"\bstarting (?:point|place)\b|\bpoint of (?:contact|departure)\b|\bdeparture (?:place|city|point)\b|\bfirst (?:stop|airport)\b",
    ),
    (
        4,
        r"\b(?:my|our) (?:end|side|campus side)\b|\bhome end\b|\bcollect\b|\bbased\b|\bassembl\w*|\bpresently\b|\bgathered\b",
    ),
    (
        3,
        r"\bstart\w*|\bbegin\w*|\bcommenc\w*|\bfirst\b|\bi am (?:now )?(?:in|at) @|\bwaiting at @|\bget (?:us |the first leg )?away",
    ),
)
_DESTINATION = _cues(
    (4, r"\b(?:in)?to @|\btowards? @|\bdestination\b|\bbound for\b|\bhead(?:ed|ing) (?:for|to|in|into)\b|\bfar end\b"),
    (
        4,
        r"\bfinal\b|\blast (?:leg|stop|airport)\b|\bfinish\w*|\bend(?:s|point)?\b(?! of (?:the|my|our))|\bterminat\w*|\bconclud\w*",
    ),
    (3, r"\breach\w*|\barriv\w*|\bdrop\b|\bdeliver\w*|\bland\w*|\bget (?:me|us|over)\b|\btake (?:me|us)\b|\bgoing\b"),
    (
        3,
        r"\bas far as\b|\bsister\b|\bsis\b|\bcousins?\b|\bfamily (?:visit|address|are|needs)\b|\bvisit\b|\bbirthday\b|\bmeeting\b",
    ),
    (
        3,
        r"\bvenue\b|\bappointment\b|\bclient\b|\bhome for this trip\b|\bmust reach\b|\breceiving\b|\bplace i need\b|\bbusiness\b",
    ),
)

# --- A value that is being replaced ("not @", "@ was wrong") -------------------------------------------------------
_REPLACED = _any(
    r"\bnot (?:the |my |for |at |by |to |in )?(?:old |earlier |previous\w* |stated |mistaken |crossed-out |incorrect |stale )*(?:stated )?@",
    r"\b(?:rather than|instead of|in place of|replac(?:e|es|ing)|forget|disregard|scrap|ditch|bin|erase|discard|remove|"
    r"lose that|swap|amend|whereas|cross out|do not keep|don't keep|do not send me to|clear) (?:the |old |my |number |first |time |guess |crossed-out ){0,5}@",
    r"\b(?:swap|change|amend|switch|move|reroute|replace)\b[^@#;.]*\bfrom @",
    r"\b(?:(?:the|my) (?:old|earlier|first)|mistaken|incorrect|stale|muddled|crossed-out|i first said|told you|named|i wrote|i had|gave you) @",
    r"@,? (?:was|were|had been) (?:\w+ ){0,3}?(?:wrong|stale|slip|error|mistak\w*|mix-up|muddl\w*|guess|estimate|figure|entered)",
    r"@,? is (?:\w+ )?(?:wrong|stale|inaccurate|incorrect|mistaken|crossed)",
    r"@ (?:should be disregarded|by mistake|down by mistake|before; now|with #|out for|over to #|doesn't|for my destination)",
    r"@ (?:entered|struck)",
)
_CORRECTING = _any(
    r"\b(?:i|we) (?:meant|said|mean)\b.*\bnot\b|\bno,? i said\b|\bnah i meant\b|\bi meant\b(?! per| the| that)",
    r"\bwrong (?:line|detail|bit|field)|\bcorrect (?:one|my|that)|\bcorrection from|\brepair that|\bmisread\b|\btranscribed badly",
    r"\bmisunder\w+|\bmuddled\b|\bmy (?:mistake|slip|bad)\b|\bput (?:that|the matter) (?:right|straight)|\bfix(?:ing)? (?:it|my sums|what)",
    r"\bsaid (?:it|that) (?:wrong|badly|this way)|\bcame out wonky|\bold field\b|\bspotted the mistake|\bdistracted me",
    r"\bnot (?:express|it,)|\bout of place|\bneeds attending|\bdiscreet amendment|\bintended wording|\bgot that wrong",
    r"\bi made a mistake|\bnot right:|\bis incorrect|\bone more time|\btold that bit|\bright version|\bcorrected me",
    r"^\W*instead of\b|\bthat's wrong\b|\bthat is wrong\b|\bchange my wrong|\bright details",
)
_REVISING = _any(
    r"\bactually\b|\bchanged a bit\b|\banother (?:look|word)\b|\bone more\b|\bnext search\b|\bnew (?:plan|info|sums|constraints|calendar|arrangement|information)|\brevis\w+|\brethink\b|\bupdat\w+",
    r"\bchang(?:e|ed)\b[^.;:]*\bplans?\b|\bplans?\b[^.;:]*\b(?:chang\w+|shifted|moved|different)|\breconsidered\b|\bmoved a bit",
    r"\bsmall change\b|\bon reflection\b|\breplace (?:my|the) earlier|\bamend\b|\bthinking on\b|\bjust texted\b|\bquick redo",
    r"\bfresh\b|\bversion two\b|\bnow\b|\bcircumstances have\b|\bmeeting moved again\b",
)

# --- Nonstop ------------------------------------------------------------------------------------------------------
_ROUTE_SHAPE = _any(
    r"\bdirect(?! ?(?:me|us|ly)\b)\b|\bnon-?stop\b|\bnon stop\b|\bstraight(?:[- ](?:through|flight|run|there))\b|\bthrough[- ]flight",
    r"\b(?:one|1|single|same|continuous|uninterrupted|only) (?:continuous |uninterrupted )?(?:leg|flight|plane|aircraft|hop|service)\b",
    r"\bchang(?:e|es|ing) (?:of )?(?:planes?|flights?|services?|aircraft|terminals?|en route|on the way)\b|\bplane change|\bflight change",
    r"\b(?:no|without|avoid\w*|zero|any|fewer|a|that|not|to|about|requir\w+ a|no airport|airport) chang(?:e|es|ing)\b(?! (?:to|in|of|here)\b)",
    r"\bconnect(?:ion|ions|ing)\b|\btransfer(?:s|ring)?\b|\bstop-?overs?\b|\b(?:second|new) plane\b|\bthrough service\b|\bfly straight through\b|\broute simple\b",
    r"\b(?:without|no|zero|avoid) (?:a )?(?:stops?|stopping)\b|\bstops? (?:anywhere|makes|is not)|\ba stop\b|\bstops are\b|\bchanges are\b|\bmind changing\b|\bany route\b",
    r"\bswitch(?:ing)? (?:planes?|flights?|services?)\b|\banother (?:airport|service)\b|\broute[- ](?:shape|style)\b|\bstop-count\b",
    r"\b(?:how many|number of) legs\b|\bno-change\b|\bstay(?:ing|ed)? (?:aboard|on one)\b|\bonward leg\b|\bone (?:nice )?hop\b",
)
_SOFT = _cues(
    (
        3,
        r"\bprefer\w*|\brather\b|\bnicer?\b|\bideal\w*|\bif possible|\bif (?:poss|you can|one|there's|the|it|circumstances|a)\b",
    ),
    (
        3,
        r"\bfirst (?:choice|pick)|\bgrateful\b|\bwhere the choice|\bappeal\b|\bnot a (?:hard )?rule|\bmy preference\b|\bacceptable if|\bchoose direct when|\bhoping\b|\beasier\b|\bbetter\b|\bhappier\b|\bfavour\w*|\bwelcome\b|\bpleasant\b|\bconvenience",
    ),
    (
        3,
        r"\b(?:would|'d) (?:\w+ )?(?:help|love|like|lean|save|spare|be (?:glad|nice|kinder|kind|so nice|lovely|more|the more|my first|our first))",
    ),
    (
        3,
        r"\bdeal ?breaker|\bdeal breaker|\bcomfort\w*|\bwhere (?:the|practical|possible|it's)|\bfave\b|\blikes?\b|\bfanc(?:y|ies)\b",
    ),
    (
        2.5,
        r"\blook for\b|\btry\b|\bthough\b|\bbest\b|\bcleaner\b|\bhigher on\b|\bfeasible\b|\ballows?\b|\bgraceful\b|\bnice\b",
    ),
    (
        2.5,
        r"\bwould (?:suit|make|save|be)\b|\bat nonstop first|\bsimple\b|\beasy\b|\bfewer\b|\bkinder\b|\bif\b|\blook at nonstop",
    ),
)
_HARD = _cues(
    (
        3,
        r"\bonly\b|\bmust\b|\brequir\w*|\bmandatory\b|\bessential\b|\binsists?\b|\brefuse\b|\bexclud\w*|\bunusable\b|\brule\b",
    ),
    (
        3,
        r"\bimpossible\b|\bout of the question\b|\bunable\b|\bprevent\b|\bzero\b|\balone\b|\bat all\b|\bcondition\b|\bpromised\b",
    ),
    (
        2.5,
        r"\b(?:can't|cannot|won't|will not|shall not|do not|don't|not possible|not accept|never)\b|\bneed\w*|\bhas to\b|\bhave to\b",
    ),
    (4, r"\btoo much for\b|\bcount me out\b|\bcannot|\bcan\'t\b"),
    (2, r"\bno (?!nonstop|direct)\w+|\bwill (?:take|work)\b|\bnot changing\b|\bwhole way\b|\bnon-negotiable"),
    (0.5, r""),
)

# --- Dropping an earlier limit --------------------------------------------------------------------------------------
_DROP = _any(
    r"\bno longer\b|\bany ?more\b|\bremov\w+|\bdrop(?:ped)?\b(?! (?:us|me|off))|\bclear(?:ed)?\b(?! (?:the terminal|of|for)\b)|\bforget\b|\blift (?:the|any)\b",
    r"\btake (?:the|away|my|our|nonstop|\w+[- ]\w+) .{0,40}\b(?:off|out)\b|\btake (?:away|back)\b|\brelease\w*|\bwithdr[ae]w\w*",
    r"\bdisregard\w*|\bset aside\b|\b(?:doesn't|does not|don't|do not) (?:matter|apply|limit|mind|need|have|set|hold|use|keep)\b",
    r"\b(?:is|has|are|was|be|limit|cap) (?:now )?(?:gone|off|ended|open)\b|(?<!flight\'s )(?<!original )\bgone\b|\bcan (?:go(?! (?:ahead|through))|come off)\b|\bceas\w+|\bis off\b|\boff my\b",
    r"\bcross (?:off|out) (?:my|the)|\bno (?:fixed|cap|limit|deadline|earliest|minimum|latest|need|ceiling|arrival|set|nonstop|top-up|continuing|view|more|budget|object)\b",
    r"\bopen (?:now|again|to)\b|\bwhenever\b|\bany (?:\w+ )?(?:arrival|departure|hour|time|route|extra|available)\b|\blet go\b|\bnot (?:tied|on a clock|setting|putting|capped|held|constrained)\b",
    r"\bstop(?:ped)? (?:\w+ )?(?:using|limiting|holding|filtering|applying|counting|favouring|being)\b|\bmoney is no object\b|\bwatch every\b|\bhas stopped\b",
    r"\b(?:is|are|am|'m|can be|be) (?:all right|ok|okay|fine)(?: with| now| for me)?\b.{0,25}\b(?:now|after all|connections?)\b|\bfine now\b|\bfine;|\bwhatever\b",
    r"\bcan (?:manage|switch|change|stop|try|handle)\b.{0,45}\b(?:now|after all|if needed|connecting flight)\b|\bneed not\b|\bno weight\b|\bany weight\b|\bscrap\b",
    r"\bfree to leave\b|\bfree all day\b|\bwide open\b|\btake a nap\b|\bchanged its mind\b|\bfree of\b|\bany route works\b|\bchanges are (?:fine|ok|okay)\b|\bnot important\b|\bdoesn't need\b|\bnot a limit\b",
)
_DROP_VERB = _any(
    r"\b(?:now|any ?more|no longer|remov\w+|clear(?:ed)?|forget|take|stop(?:ped)?|need|disregard|withdr[ae]w\w*|released?|set aside|after all)\b",
    r"\bdrop(?:ped)?\b(?! (?:us|me|off))|\bcross\b|\bdon't mind\b",
)
_SOFT_WISH = re.compile(
    r"\bprefer\w*|\brather\b|\bfirst (?:choice|pick)\b|\bhappier\b|\bideal\w*|\bthough\b|\bif needed\b", re.I
)
_DROP_ARRIVAL = _cues(
    (
        3,
        r"\barriv\w*|\bdeadline\b|\bget(?:ting|-)? ?there\b|\blatest\b|\bother end\b|\bland(?:ing)?\b|\breach\w*|\bcandles\b",
    ),
    (2, r"\bcut-?off\b|\bclock\b|\bhit that time\b|\btime limit\b|\bend of the trip\b|\brush\b|\bset time\b|\btime\b"),
)
_DROP_DEPARTURE = _cues(
    (
        4,
        r"\bdepart\w*|\bleav(?:e|ing)\b|\btake-?off\b|\bearliest\b|\bfirst (?:flight|permissible|available)|\bset off\b",
    ),
    (
        4,
        r"\bstart(?:ing)?[- ](?:time|limit|hour)|\bstarting hour\b|\bi could go\b|\bhold(?:ing)? (?:back|flights)|\bmove off\b",
    ),
    (
        2.5,
        r"\bwait\b|\bgo at\b|\bbefore we can go\b|\btravel at any\b|\bfree all day\b|\bminimum\b|\bset hour\b|\bstart\b|\bfloor\b|\bgo\b",
    ),
)
_DROP_BUDGET = _cues(
    (4, r"\bfare\b|\bspend(?:ing)?\b|\bmoney\b|\bextra\b|\btop-?up\b|\bbudget\b|\bcosts?\b|\bprice\b|\bsupplement\b"),
    (3, r"\bcap(?:ped)?\b|\bceiling\b|\bamount\b|\bpayment\b|\bpenny\b|\bsum\b"),
)

# --- Dialogue acts --------------------------------------------------------------------------------------------------
_HANDOFF = _any(
    r"\b(?:human|supervisor|escalat\w*|operator|representative|advis[eo]r|manual|desk intervention|staff member)\b",
    r"\b(?:real|actual) (?:person|people|agent|travel person|travel advis[eo]r|staff)\b|\bmember of (?:the )?(?:staff|team)\b|\bstaff\b",
    r"\b(?:travel|help|service|duty|airport|support|reservations|booking) (?:desk|team|agent|officer|manager|staff)\b|\bsenior colleague\b",
    r"\ban agent\b|\b(?:to|at|get|with) support\b|\bcan support\b|\b(?:someone|somebody|a person|person) (?:\w+ ){0,4}?(?:help|take|takes|speak|look|step|ring|call|handle|"
    r"sort|authori[sz]ed|empowered|at the (?:desk|counter)|who|over|responsib\w*|check|work)\b",
    r"\b(?:speak|talk|put me through|connect me|connect us|transfer me|pass (?:me|this|it)|send (?:me|this|my))\b.{0,40}\b(?:person|someone|somebody|agent|team|desk)\b",
    r"\b(?:get|find|call|need|want|let|ask for|put|request)\b.{0,20}\b(?:a person|person|someone|agent)\b",
)
_WITHDRAW = _any(
    r"\b(?:cancel|close|end|stop|withdraw|withdrawing|terminate|cease|abandon\w*|shut|conclude|drop|call off|finish)\b.{0,40}"
    r"\b(?:request|search\w*|case|trip|journey|matter|enquiry|everything|it all|whole|arrangements?|rebooking|booking (?:work|hunt|attempt|problem)|"
    r"help|here|this|down|looking|out|process|task|plan|visit)\b",
    r"\bforget (?:it|the whole|the booking|it all|this|about it)\b|\bnever ?mind\b|\bleave it(?: there)?(?:$|,|\.| we)|\bpull the plug\b|\bcount me out\b",
    r"\b(?:not|won't|will not|aren't|no longer|isn't) (?:be )?(?:travell?ing|travel|going|gong|flying|making (?:this|the|that) (?:trip|journey)|continue|happening|take place)\b",
    r"\b(?:don't|do not|no longer|no) (?:need|want|wish)(?:ed)?\b.{0,24}\b(?:flight|travel|replacement|trip|journey|tickets?)\b|\bno (?:trip|replacement|flight|further (?:search|options|attempt))\b",
    r"\b(?:trip|visit|outing|birthday|whole thing|party|it)(?:'s| is| has been|'s been)? (?:off|cancelled|postponed|called off)\b|\bcalled off\b|\bfell through\b|\bplan is abandoned\b",
    r"\bstay(?:ing)? (?:home|put|at home)\b|\bi'm (?:out|done|finished)\b|\bi am finished\b|\bthat's us done\b|\breason for travelling is gone\b|\bnobody needs this journey\b|\bno longer a trip\b|\bcall (?:it|the whole request) off\b|\bplans are gone\b",
    r"\bsort (?:it|something) (?:out |else)\b|\b(?:other|another) arrangements\b|\bsorted a different plan\b|\bremove (?:me|us)\b|\btake me out\b|\banother way\.?$",
    r"\bdon't (?:keep searching|find|do any more|look for another route)\b|\bdo not (?:find|seek)\b|\bkeep (?:my|the) (?:old )?reservation\b",
)
_STILL_LOOKING = _any(
    r"\b(?:keep|carry on|continue|still|keeps?) (?:the )?(?:looking|searching|search|hunting|options|trip open|booking open|search open|travelling|need|going|on)\b",
    r"\b(?:another|different|alternatives?|others|other (?:flights|options|choices)|the rest|again|what else|try more|better fit)\b",
    r"\bnot (?:cancell?ing|the whole trip|end the search|abandoned)\b|\bthis (?:quote|offer) only\b|\btrip's still on\b|\bjourney (?:is still|remains)\b",
)
_FINAL = _any(
    r"\bstaying (?:home|put)\b|\b(?:trip|visit) is off\b|\bclose the case\b|\b(?:rather than|don't|stop|do not) keep\b"
)
_STILL_TRAVELLING = _any(
    r"\b(?:keep|carry on|continue|please keep) (?:looking|searching|hunting|options|the trip open|the booking open|the search open|on searching)\b|\btry (?:again|another|more|a different)\b",
    r"\b(?:show|find|check|bring|compare|search|see|seek|look for) (?:\w+ ){0,3}?(?:another|different|alternatives?|others|other|the rest|again|what else|continue)\b(?! way\b)",
    r"\bnot (?:cancell?ing|the whole trip|end(?:ing)? the search|abandoned)\b|\bthis (?:quote|offer|one) only\b|\bstill (?:on|need|necessary|travelling|going|another)\b|\bthis (?:offer|quote) aside\b",
)
_QUESTION = re.compile(
    r"\?|^\W*(?:(?:sorry|and|so|ok|please|hey|well|right)[, ]+)*(?:can|could|would|is|are|does|do (?:i|we|you|they)|did|has|have (?:you|we|i)|what|which|how|"
    r"when (?:will|does|do|is)|where|who|why|might|will (?:you|it|the|that|this|our|option|there)|may (?:i|we)|should (?:i|we))\b"
    r"|\bcan you tell me\b|\bcould you (?:tell|explain|clarify|confirm the)\b|\b(?:grateful|like) to know\b|\bmay i (?:ask|see|enquire)\b",
    re.I,
)
_DIRECT_QUESTION = re.compile(r"^\W*(?:can|could) (?:you|we|i)\b[^:;]*\?\W*$", re.I)
_CONDITIONAL = _any(
    r"\b(?:if|provided(?: that)?|providing|as long as|unless|subject to|assuming|only (?:after|when|once|if)|depend(?:s|ing) (?:up)?on|waits? on|until|hold off)\b",
    r"\bonce (?:you|the|both|i|my|we|a|every\w*|that|it|all|this|gran|he|she|they|cousin\w*)\b|\bafter (?:you|i|my|the|gran|we|a|she|he|cousin)\b|\bwhen (?:you|the|my|it|both|we|a)\b",
    r"\bshould you\b|\bneeds? to (?:approve|agree|confirm)\b|\bbefore (?:we|i) (?:accept|agree|say)\b|\bfirst find\b|\bfirst\.?$",
)
_UNDECIDED = _any(
    r"\bmaybe\b|\bperhaps\b|\bpossib\w+|\bi guess\b|\bhmm+\b|\bnot (?:\w+ )?(?:sure|certain|settled|decided)\b|\bunsure\b|\bidk\b|\bi suppose\b|\bsort of\b",
    r"\b(?:to|i'll|have a|let me|still|i'm still|need to|want to|it) think(?:ing)?\b|\ba think\b|\bmoment\b|\ba (?:sec|second|minute)\b|\bone sec\b|\bin a tick\b|\bthought\b",
    r"\blet me (?:see|look|check|have|get)\b|\blemme\b|\b(?:look|need) (?:at it )?(?:again|once more|another look)\b|\bhaven't (?:settled|made|decided)\b|\bcan(?:'t|not) (?:\w+ )?(?:tell|decide|say|call|give)\b",
    r"\b(?:i|i can) see (?:the|what|why|your)\b|\bnoted\b|\binteresting\b|\bsounds? (?:like|possible|kinda|workable|fine-ish|plausible)\b|\bcould (?:be|work)\b|\b(?:may|might) (?:be|work)\b(?! (?:committed|completed|treated|closed))",
    r"\bbear the offer in mind\b|\bvisible\b|\bon the screen$|\bhold the thought\b|\bdon't know\b|\bdo not know\b|\bdefinite view\b|\bcompare the\b|\ba second\b|\bnot said what\b|\bmind up\b|\bweighing\b|\bturning .* over\b|\bdefinite answer\b",
    r"\blooks (?:kinda |quite )?(?:workable|closer|interesting)\b|\bdirection\b|\bone way of doing\b|\bconsidered proposal\b|\bnot a bad\b|\bi hear you\b|\bopinions?\b|\btalk about\b|\bunderstand which\b",
    r"\brather different\b|\bi have the quote\b|\bneither\b|\bhalfway\b|\bpondering\b|\bmull\w*|\bfair enough\b|\bkeep that on\b|\bsomething to recommend\b|\bready, but\b",
)
_REJECT = _any(
    r"\bdeclin\w+|\breject\w*|\brefuse\b|\bno thanks\b|\bno thank you\b|\bpass on\b|\bi'll pass\b|\bskip (?:it|this|that)\b|\bunsuitable\b|\bturn(?:ing)?\b.{0,16}\bdown\b",
    r"\bnot (?:this|that|the|these|those) (?:one|flight|option|itinerary|route|offer|service|proposal)?\b|\btoo (?:expensive|much|dear)\b(?! (?:to juggle|for me, get))",
    r"\b(?:won't|will not|doesn't|does not|can't|cannot|do not|don't|not|shall not|shan't) (?:\w+ ){0,2}?(?:suit|work|fit|take|taking|accept|want|fancy|do|book|balance|put the children|answer|right|meet|keen|use)\b",
    r"\bset (?:this|that|the) offer aside\b|\bsays? no\b|\ba no from\b|\bno to\b|\bputs? \w+ off\b|\bunaccepted\b|\bunbooked\b|\blapse\b|\bcross this\b|\bleave (?:that|this) offer\b",
    r"\boutside what i want\b|\bmisses my\b|\bpoor deal\b|\bnot for me\b|\bisn't for me\b|\bremove this proposal\b|\bthis route is out\b|\bcosts too much\b|^\W*(?:no|nope|nah)\b",
)
_APPROVE = _any(
    r"^\W*(?:sure|correct)\b|\b(?:yes|yep|yeah|yup|aye|approved?|approval|authori[sz]\w*|confirm(?:ed)?|accept(?:s|ed|able)?|consent|agree(?:d|s|ing|able)?|permission|go-ahead|okay)\b",
    r"\bbook(?:ed|ing)? (?:it|that|this|the|option|flight|[a-z]\b|for|now|exactly)|\bplease book\b|\b(?:make|complete|finish|process|commit|finali[sz]e|carry|issue|ticket|secure|reserve|"
    r"grab|lock|proceed|arrange|sort|save|buy|send|set us|set the seats|enter\w*)\b",
    r"\bgo(?:ing)? (?:ahead|with)\b|\b(?:i|we)(?:'ll| will| shall| can)? (?:take|travel|proceed|choose|go|be on)\b|\bi'll be\b|\btake (?:that|this|it|the|those|option|[a-z]\b)|\blet's (?:do|go|roll|have|travel|get)\b",
    r"\b(?:choose|choosing|chose|chosen|choice|picked|pick|settled|settling|sorted|vote)\b|\bthat's the (?:one|route)\b|\bthat is the (?:one|flight|trip|route|arrangement)\b|\bit is\b",
    r"\bput (?:us|me|our|my|those|that|the|\w+ into)\b|\bthose (?:seats|flights|are the)\b|\bthe seats shown\b|\bcan stand as\b|\bis satisfactory\b|\b(?:way over|travelling|all) sorted\b|\bnames? on\b|\bsounds good\b|\bdo it\b|\bmake (?:it|them|that|this|[a-z]\b)",
    r"\b(?:works|fits?|suits?|meets?|answers?)\b|\bready (?:for|to|when)\b|\bhappy (?:with|to|for)\b|\bsatisfied\b|\bno objection\b|\bcontent\b|\bin order\b|\bset (?:on|to)\b|\bmarked us down\b|\bmay be committed\b|\bnothing further needs\b",
    r"\b(?:use|turn|move|take|issue|commit|ticket)\b.{0,20}\b(?:itinerary|quote|option|offer|proposal)\b|\bthat (?:route|plan|trip|journey|option|price|gets|will settle)\b|\bcan go ahead\b|\bexpect(?:ing)?\b",
    r"\bgives? (?:the|my)\b|\bhave my\b|\bhas my\b|\bis (?:right|fine)\b|\baffordable\b|\bcheck out\b|\bwill do\b|\btravel plan\b|\bin(?:to)? the (?:travel )?diary\b|\bon my calendar\b|\bfor the diary\b",
    r"\b(?:packing|calendar now|coming that way|chosen|for that journey|on that route|arrival details|on that offer|the lift from there)\b",
)
_BARE_YES_NO = re.compile(r"^\W*(yes|yeah|yep|yup|no|nope|nah)\W*$", re.I)

_FRAME = re.compile(  # "nothing else changes": says that the rest is unchanged, so its words are cues for nothing
    r"\b(?:the |all |my |all my )?(?:rest|other|everything else|nothing else|nothing further|no other|remaining|anything else|every detail)\b[^.;:,]*"
    r"\b(?:unchanged|same|stays?|stands?|stand|as before|as entered|in place|moved|altered|changes|changed|right|put|edits|retained|discussed|said|gave them|the rest|entries|notebook|lot)\b"
    r"|\b(?:carry forward the rest|same (?:for the rest|apart from that)|that's the (?:lot|only part i need to change)|keep (?:the|remaining) (?:rest|entries)"
    r"|leave other details as entered|please keep the rest|keep remaining \w+|i have no further alteration to make|with thanks, i await your considered reply)\b",
    re.I,
)
_STRONG = re.compile(
    r";|[.!?](?=\s|$)|\s[/\u2013\u2014-]\s|\u2014|,?\s(?:plus|also|while|moreover|although|and separately|in addition|"
    r"in the same spirit|with the understanding that)\s|, (?:mind|with|so|sorry|if that's all right)\b",
    re.I,
)
_WEAK = re.compile(r"[,:]|\s(?:and|but|because|though)\s", re.I)

_SLOT = {
    Role.ORIGIN: Slot.ORIGIN,
    Role.DESTINATION: Slot.DESTINATION,
    Role.PARTY_SIZE: Slot.PARTY_SIZE,
    Role.EARLIEST_DEPARTURE: Slot.EARLIEST_DEPARTURE,
    Role.ARRIVAL_DEADLINE: Slot.ARRIVAL_DEADLINE,
    Role.MAX_EXTRA_MINOR: Slot.MAX_EXTRA_MINOR,
    Role.MAX_STOPS: Slot.MAX_STOPS,
}
_ROLE = {slot: role for role, slot in _SLOT.items()}
_KIND_ROLES = {
    CandidateKind.TIME: (Role.ARRIVAL_DEADLINE, Role.EARLIEST_DEPARTURE),
    CandidateKind.LOCATION: (Role.ORIGIN, Role.DESTINATION),
    CandidateKind.AMOUNT: (Role.MAX_EXTRA_MINOR,),
}


def _lexicon() -> dict[str, list[str]]:
    """Every whole word that a cue pattern spells out, by first letter."""
    tables = [_ARRIVAL, _DEPARTURE, _ARRIVAL_EXCLUSIVE, _ARRIVAL_INCLUSIVE, _DEPARTURE_EXCLUSIVE, _DEPARTURE_INCLUSIVE]
    tables += [_BUDGET, _PERSON, _PARTY, _ORIGIN, _DESTINATION, _SOFT, _HARD]
    tables += [_DROP_ARRIVAL, _DROP_DEPARTURE, _DROP_BUDGET]
    sources = [pattern.pattern for table in tables for _, pattern in table]
    sources += [
        p.pattern
        for p in (_REPLACED, _DROP, _HANDOFF, _WITHDRAW, _CONDITIONAL, _UNDECIDED, _REJECT, _APPROVE, _ROUTE_SHAPE)
    ]
    words: dict[str, list[str]] = {}
    for word in sorted(set(re.findall(r"(?<![a-z\\])[a-z]{5,}(?![a-z\\(\[])", " ".join(sources).replace("\\b", " ")))):
        words.setdefault(word[0], []).append(word)
    return words


@functools.lru_cache(maxsize=20_000)
def _spelling(word: str) -> str:
    """The cue word that this word is one slip away from, or the word itself."""
    if not _WORDS:
        _WORDS.update(_lexicon())
    near = _WORDS.get(word[0], [])
    if word in near or word.rstrip("s") in near or word + "s" in near:
        return word
    return next((known for known in near if _edit_distance_one(word, known)), word)


_WORDS: dict[str, list[str]] = {}


def _spelled(text: str) -> str:
    return re.sub(r"\b[a-z]{6,}\b", lambda match: _spelling(match.group()), text)


def _marked(text: str, candidate: Candidate, candidates: Iterable[Candidate]) -> str:
    """The utterance with this value written as @ and the other values of its kind as #."""
    spans = {(candidate.evidence.start, candidate.evidence.end): "@"}
    for other in candidates:
        span = (other.evidence.start, other.evidence.end)
        if other.kind is candidate.kind and span not in spans:
            spans[span] = "#"
    pieces, position = [], 0
    for (start, end), symbol in sorted(spans.items()):
        pieces += [text[position:start], symbol]
        position = end
    return _spelled("".join(pieces) + text[position:])


def _score(marked: str, cues: Cues, behind: float = 0.0) -> float:
    """Sum of cue weights, each faded by the distance and the boundaries between the cue and @.

    `behind` fades cues that follow the value a little more: "land at @ and depart ..." is about landing.
    """
    at = marked.index("@")
    total = 0.0
    for weight, pattern in cues:
        best = 0.0
        for match in pattern.finditer(marked):
            if match.start() <= at < match.end():
                gap = ""
            elif match.end() <= at:
                gap = marked[match.end() : at]
            else:
                gap = marked[at + 1 : match.start()]
            fade = behind if match.start() > at else 0.0
            fade += len(gap) / 30 + 1.6 * len(_STRONG.findall(gap)) + 0.5 * len(_WEAK.findall(gap))
            fade += 1.6 * gap.count("#")
            best = max(best, weight * math.exp(-fade))
        total += best
    return total


def _hits(text: str, cues: Cues) -> float:
    return sum(weight for weight, pattern in cues if pattern.search(text))


def _clauses(text: str) -> list[str]:
    pieces = (piece.strip(" ,") for piece in _STRONG.split(text))
    return [piece for piece in pieces if piece]


def _state_role(turn: TurnInput, candidate: Candidate) -> Role | None:
    """The slot that already holds this value, which tells what a value replacing it is for."""
    for role in _KIND_ROLES.get(candidate.kind, ()):
        held = turn.state.slots.get(_SLOT[role])
        value = held.value if held else None
        if value is None and role in (Role.ORIGIN, Role.DESTINATION):
            value = turn.booking.origin if role is Role.ORIGIN else turn.booking.destination
        if value == candidate.value:
            return role
    return None


def _restates_offer(turn: TurnInput, spoken: str, candidate: Candidate) -> bool:
    """True for a fact of the offer repeated while answering it: "yes, book E for both of us for £75"."""
    quote = turn.active_quote
    if quote is None or _REVISING.search(spoken) or _CORRECTING.search(spoken):
        return False
    if not (_APPROVE.search(spoken) or _REJECT.search(spoken) or _QUESTION.search(spoken)):
        return False
    clock = {f"{minute // 60:02d}:{minute % 60:02d}" for minute in (quote.departs, quote.arrives)}
    facts: dict[CandidateKind, set[str | int]] = {
        CandidateKind.AMOUNT: {quote.total_extra_minor, quote.total_extra_minor // quote.party_size},
        CandidateKind.TIME: set(clock),
        CandidateKind.COUNT: {quote.party_size},
        CandidateKind.LOCATION: {turn.booking.origin, turn.booking.destination},
    }
    return candidate.value in facts.get(candidate.kind, set())


def _time(marked: str) -> tuple[dict[Role, float], dict[Comparison, float]]:
    arrival, departure = _score(marked, _ARRIVAL), _score(marked, _DEPARTURE)
    scores = {Role.ARRIVAL_DEADLINE: arrival, Role.EARLIEST_DEPARTURE: departure}
    scores[Role.NONE] = 0.3 + _score(marked, _TIME_ELSEWHERE)
    if arrival >= departure:
        exclusive, inclusive = _score(marked, _ARRIVAL_EXCLUSIVE), _score(marked, _ARRIVAL_INCLUSIVE)
    else:
        exclusive, inclusive = _score(marked, _DEPARTURE_EXCLUSIVE), _score(marked, _DEPARTURE_INCLUSIVE)
    chosen = Comparison.EXCLUSIVE if exclusive > inclusive else Comparison.INCLUSIVE
    return scores, {chosen: 1.0}


def _basis(marked: str) -> dict[Basis, float]:
    # "not shared out" and "not per child" say the opposite of the word they contain.
    text = re.sub(r"\bnot (?:a |to be )?(?:shared|combined|a total)\w*[^@#,;.]*", " individually ", marked, flags=re.I)
    text = re.sub(
        r"\bnot (?:a |for )?(?:per|each|every)\b[^@#,;.]*|\brather than shared", " altogether ", text, flags=re.I
    )
    if re.search(r"\bnobody said|\bno split\b|\bno details on shares", text, re.I):
        return {}
    person, party = _score(text, _PERSON), _score(text, _PARTY)
    if max(person, party) < 0.8:
        return {}
    return {Basis.PERSON: 1.0} if person >= party else {Basis.PARTY: 1.0}


class RulesPredictor:
    """Maintained rules engine: scored cues for values, ordered patterns for dialogue acts."""

    @property
    def model_id(self) -> str:
        return "rules"

    def predict(self, turn: TurnInput) -> Prediction:
        text = turn.utterance
        candidates = generate_candidates(turn)
        # Words that only say "the rest is unchanged" are blanked, keeping every offset in place.
        spoken = _FRAME.sub(lambda match: " " * len(match.group()), text)
        for candidate in candidates:
            start, end = candidate.evidence.start, candidate.evidence.end
            spoken = spoken[:start] + text[start:end] + spoken[end:]

        spoken_words, spoken = spoken, _spelled(spoken)
        ops = dict.fromkeys(Slot, SlotOp.KEEP)
        heads = [self._read(turn, spoken_words, candidate, candidates) for candidate in candidates]
        for head in heads:
            role = max(head.role, key=lambda item: head.role[item])
            if role in _SLOT:
                ops[_SLOT[role]] = SlotOp.SET

        clauses = _clauses(spoken)
        quoted = turn.active_quote is not None
        question = _QUESTION.search(spoken) is not None
        handoff = _HANDOFF.search(spoken) is not None and SlotOp.SET not in ops.values()
        withdraw = _WITHDRAW.search(spoken) is not None and (
            _FINAL.search(spoken) is not None or not _STILL_TRAVELLING.search(spoken)
        )
        modality = Modality.SOFT
        if not handoff:
            times = [c.evidence.text for c in candidates if c.kind is CandidateKind.TIME]
            amounts = [c.evidence.text for c in candidates if c.kind is CandidateKind.AMOUNT]
            mentioned = {
                Slot.ARRIVAL_DEADLINE: times,
                Slot.EARLIEST_DEPARTURE: times,
                Slot.MAX_EXTRA_MINOR: amounts if not turn.last_question else [],
            }
            modality = self._limits_without_values(turn, clauses, ops, withdraw, mentioned)
        changed = any(op is not SlotOp.KEEP for op in ops.values())
        values = [c.value for c, h in zip(candidates, heads, strict=True) if Role.NONE not in h.role]
        framed = re.match(r"^[^:;]{0,90}[:;]", spoken)  # "could we work around this: ..." is not a question
        asking = (
            question
            and not (changed and framed)
            and not re.match(r"^\W*(?:would you kindly|could we work)", text, re.I)
        )

        intent, decision = Intent.OTHER, Decision.NONE
        if handoff:
            intent = Intent.HANDOFF
        elif withdraw and not values:
            intent = Intent.WITHDRAW
            ops = dict.fromkeys(Slot, SlotOp.KEEP)
        elif changed:
            replacing = bool(turn.history) and any(
                _REPLACED.search(_marked(spoken_words, c, candidates)) for c in candidates
            )
            intent = self._change_intent(turn, spoken, asking and "?" in spoken[-3:], replacing)
            if quoted and intent is Intent.REVISE:
                stance = self._stance(clauses[0] if clauses else spoken, turn)
                if stance is Decision.APPROVE and not _REVISING.search(spoken):
                    intent, decision = Intent.CONFIRM, stance
            if asking and turn.active_quote is None and _DIRECT_QUESTION.search(text):
                intent = Intent.QUESTION
        elif question:
            intent = Intent.QUESTION
        elif quoted or _BARE_YES_NO.match(text) or _UNDECIDED.search(spoken):
            decision = self._stance(spoken, turn)
            intent = {
                Decision.APPROVE: Intent.CONFIRM,
                Decision.CONDITIONAL: Intent.CONFIRM,
                Decision.REJECT: Intent.REJECT,
                Decision.AMBIGUOUS: Intent.AMBIGUOUS,
                Decision.NONE: Intent.OTHER,
            }[decision]
            if not quoted and decision is not Decision.AMBIGUOUS:  # there is no offer to answer
                decision = Decision.NONE
                intent = Intent.REQUEST if turn.last_question is not None else Intent.OTHER

        outputs = HeadOutputs(
            intent={intent: 1.0},
            decision={decision: 1.0},
            slot_ops={slot: {operation: 1.0} for slot, operation in ops.items()},
            nonstop_modality={modality: 1.0},
            candidates=tuple(heads),
        )
        changeset = decode(turn, candidates, outputs)
        confidence = max(0.0, 1.0 - 0.20 * len(changeset.unresolved) - (0.25 if intent is Intent.OTHER else 0.0))
        return Prediction(
            changeset=changeset, candidates=candidates, heads=outputs, confidence=confidence, calibrated=False
        )

    def _read(
        self, turn: TurnInput, spoken: str, candidate: Candidate, candidates: tuple[Candidate, ...]
    ) -> CandidateHeads:
        """Decide what one value is for."""
        none = CandidateHeads(role={Role.NONE: 1.0})
        kind, value = candidate.kind, candidate.value
        marked = _marked(spoken, candidate, candidates)
        if kind is CandidateKind.OPTION:
            return CandidateHeads(role={Role.OPTION_REF: 1.0})
        if _restates_offer(turn, spoken, candidate):
            return none
        if kind is CandidateKind.COUNT:
            nearby = candidate.evidence.text + spoken[candidate.evidence.end : candidate.evidence.end + 14]
            if re.search(r"\b(?:stops?|connections?|changes?|transfers?)\b", nearby, re.I):
                return CandidateHeads(role={Role.MAX_STOPS: 1.0}) if value else none
            before = spoken[: candidate.evidence.start]
            # "option F for both of us" and "£80 for both of us" say who it covers, not how many travel.
            covers = (
                re.search(r"\b(?:for|covers?|includes?|to|both|if)\s+$", before, re.I)
                and "both" in candidate.evidence.text.lower()
            )
            return none if covers or not value else CandidateHeads(role={Role.PARTY_SIZE: 1.0})
        if _REPLACED.search(marked):
            return none
        if kind is CandidateKind.TIME and any(
            c.kind is not kind
            and c.evidence.start < candidate.evidence.end
            and candidate.evidence.start < c.evidence.end
            for c in candidates
        ):
            return none  # the 5 of "at 5 quid" also reads as a clock time
        # A value set against the one it replaces inherits that value's slot.
        rivals = [c for c in candidates if c.kind is kind and c.value != value]
        replaced = [c for c in rivals if _REPLACED.search(_marked(spoken, c, candidates))]
        inherited = next((role for c in replaced if (role := _state_role(turn, c)) is not None), None)
        if kind is CandidateKind.TIME:
            scores, comparison = _time(marked)
        elif kind is CandidateKind.AMOUNT:
            scores, comparison = {Role.MAX_EXTRA_MINOR: _score(marked, _BUDGET)}, {}
            scores[Role.NONE] = 0.5 + _score(marked, _AMOUNT_ELSEWHERE)
            if _REVISING.search(spoken):
                scores[Role.MAX_EXTRA_MINOR] += 0.6
        else:
            scores = {Role.ORIGIN: _score(marked, _ORIGIN, 0.6), Role.DESTINATION: _score(marked, _DESTINATION, 0.6)}
            comparison = {}
            scores[Role.NONE] = 0.3
        if inherited is not None:
            scores[inherited] = scores.get(inherited, 0.0) + 4.0
        elif replaced and kind is CandidateKind.AMOUNT:
            scores[Role.MAX_EXTRA_MINOR] += 4.0
        elif replaced and kind is CandidateKind.TIME:
            scores[Role.ARRIVAL_DEADLINE] += 0.5
        elif kind is CandidateKind.LOCATION and _CORRECTING.search(spoken):
            known = _state_role(turn, candidate)  # "no, I said Bracken" repeats what is already held
            if known is not None:
                scores[known] += 0.5
        asked = _ROLE.get(turn.last_question) if turn.last_question else None
        if asked in _KIND_ROLES[kind]:
            scores[asked] = scores.get(asked, 0.0) + 2.5
        role = max(scores, key=lambda item: scores[item])
        if role is Role.NONE:
            return none
        basis: dict[Basis, float] = {}
        if role is Role.MAX_EXTRA_MINOR:
            basis = _basis(marked)
            if candidate.evidence.text.strip() == turn.utterance.strip() or not re.search(
                r"\d|pound|quid", candidate.evidence.text
            ):
                basis = _basis(f"{spoken} @")  # the whole reply answers "each, or together?"
            held = turn.state.slots.get(Slot.MAX_EXTRA_MINOR)
            if not basis and replaced and held and held.basis:
                basis = {held.basis: 1.0}
        return CandidateHeads(role={role: 1.0}, comparison=comparison, basis=basis)

    def _limits_without_values(
        self,
        turn: TurnInput,
        clauses: list[str],
        ops: dict[Slot, SlotOp],
        withdraw: bool,
        values: dict[Slot, list[str]],
    ) -> Modality:
        """Find the nonstop wish and dropped limits, which no candidate value stands for."""
        modality = Modality.SOFT
        for index, clause in enumerate(clauses):
            shape = _ROUTE_SHAPE.search(clause) is not None and not re.search(
                r"\b(?:\d|one|a single) (?:stops?|connections?|changes?)\b", clause, re.I
            )
            explicit = _DROP_VERB.search(clause) is not None
            if _DROP.search(clause) and not withdraw and (explicit or not (shape and _SOFT_WISH.search(clause))):
                topics = {
                    Slot.NONSTOP: 5.0 if shape else 0.0,
                    Slot.ARRIVAL_DEADLINE: _hits(clause, _DROP_ARRIVAL),
                    Slot.EARLIEST_DEPARTURE: _hits(clause, _DROP_DEPARTURE),
                    Slot.MAX_EXTRA_MINOR: _hits(clause, _DROP_BUDGET),
                }
                slot = max(topics, key=lambda item: topics[item])
                strict = slot is Slot.NONSTOP and _hits(clause, _HARD) > 3 and not explicit
                valued = any(value in clause for value in values.get(slot, ()))
                if topics[slot] >= 2 and not valued and ops[slot] is SlotOp.KEEP and not strict:
                    ops[slot] = SlotOp.CLEAR
                    continue
            if shape and ops[Slot.NONSTOP] is SlotOp.KEEP and "?" not in clause:
                around = " ".join(clauses[max(0, index) : index + 1])
                soft, hard = _hits(around, _SOFT), _hits(around, _HARD)
                if soft or hard > 0.5 or turn.active_quote is None:
                    ops[Slot.NONSTOP] = SlotOp.SET
                    modality = Modality.SOFT if soft >= hard else Modality.HARD
        return modality

    def _change_intent(self, turn: TurnInput, spoken: str, asking: bool, replacing: bool) -> Intent:
        if turn.last_question is not None:
            return Intent.REQUEST
        if replacing or _CORRECTING.search(spoken):
            return Intent.CORRECT
        if asking and turn.active_quote is not None:
            return Intent.QUESTION
        return Intent.REVISE if turn.state.revision > 0 or turn.active_quote is not None else Intent.REQUEST

    def _stance(self, spoken: str, turn: TurnInput) -> Decision:
        """Stance on the offer. Approval is tried last, so any doubt or condition wins over it."""
        bare = _BARE_YES_NO.match(spoken)
        if bare:
            return Decision.APPROVE if bare.group(1).lower().startswith("y") else Decision.REJECT
        undecided = _UNDECIDED.search(spoken) is not None
        if _CONDITIONAL.search(spoken) and not re.search(
            r"\b(?:think|not sure|unsure|maybe|hmm|let me)\b", spoken, re.I
        ):
            return Decision.CONDITIONAL
        if _REJECT.search(spoken) and (_STILL_LOOKING.search(spoken) or not undecided):
            return Decision.REJECT
        if undecided:
            return Decision.AMBIGUOUS
        return Decision.APPROVE if _APPROVE.search(spoken) else Decision.NONE
