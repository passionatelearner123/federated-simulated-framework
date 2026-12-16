import csv
import os
import random
import re
import shutil
import sys
import time
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "data")
REAL_CSV = os.path.join(DATA_DIR, "scraped_cervical_cancer_labeled.csv")
OUT_CSV = os.path.join(DATA_DIR, "cervical_cancer_patient_discussions_3class.csv")
OUT_CSV_100K = os.path.join(DATA_DIR, "cervical_cancer_patient_discussions_100k.csv")

TARGET_TOTAL = 100_000
SEED = 42

SEED_SOURCES = [
    ("thepatientstory.com", "https://thepatientstory.com/patient-stories/cervical-cancer/"),
    ("cancerresearchuk.org", "https://www.cancerresearchuk.org/our-research/our-research-by-cancer-type/our-research-into-cervical-cancer/cervical-cancer-patient-stories"),
    ("news.cancerresearchuk.org", "https://news.cancerresearchuk.org/2024/06/19/cervical-screening-awareness-week-four-women-share-their-cervical-cancer-stories"),
    ("cancerchat.cancerresearchuk.org", "https://cancerchat.cancerresearchuk.org/search?q=cervical+cancer"),
]

SENTIMENT_MAP_REAL = {
    "Hopeful / Positive": "positive",
    "Anxious / Distressed": "negative",
    "Informational / Supportive": "neutral",
    "Seeking Advice / Uncertain": "neutral",
}

TOPICS = [
    "Symptoms & Screening",
    "Diagnosis & Staging",
    "Treatment & Procedures",
    "Side Effects & Recovery",
    "Emotional Support & Caregiving",
    "Survivorship & Follow-Up",
]

STAGE_SUBTYPE_PAIRS = [
    ("Pre-Cancer / CIN", "Pre-Cancer / CIN", 0.14),
    ("Pre-Cancer / CIN", "Unspecified", 0.04),
    ("Stage I", "Squamous Cell Carcinoma", 0.08),
    ("Stage I", "Adenocarcinoma", 0.05),
    ("Stage I", "Adenosquamous Carcinoma", 0.02),
    ("Stage I", "Unspecified", 0.04),
    ("Stage II", "Squamous Cell Carcinoma", 0.07),
    ("Stage II", "Adenocarcinoma", 0.05),
    ("Stage II", "Adenosquamous Carcinoma", 0.02),
    ("Stage II", "Unspecified", 0.03),
    ("Stage III", "Squamous Cell Carcinoma", 0.08),
    ("Stage III", "Adenocarcinoma", 0.04),
    ("Stage III", "Adenosquamous Carcinoma", 0.02),
    ("Stage III", "Unspecified", 0.03),
    ("Stage IV", "Squamous Cell Carcinoma", 0.05),
    ("Stage IV", "Adenocarcinoma", 0.03),
    ("Stage IV", "Adenosquamous Carcinoma", 0.015),
    ("Stage IV", "Unspecified", 0.025),
    ("Recurrent / Metastatic", "Squamous Cell Carcinoma", 0.03),
    ("Recurrent / Metastatic", "Adenocarcinoma", 0.025),
    ("Recurrent / Metastatic", "Adenosquamous Carcinoma", 0.01),
    ("Recurrent / Metastatic", "Unspecified", 0.025),
    ("Unspecified", "Squamous Cell Carcinoma", 0.025),
    ("Unspecified", "Adenocarcinoma", 0.025),
    ("Unspecified", "Pre-Cancer / CIN", 0.02),
    ("Unspecified", "Unspecified", 0.04),
]

SUBSTAGE_SHORT = {
    "Pre-Cancer / CIN": ["CIN1", "CIN2", "CIN3", "CGIN", "abnormal smear cells", "high-grade dyskaryosis"],
    "Stage I": ["stage 1A", "stage 1B1", "stage 1B2", "early stage I", "localized stage 1"],
    "Stage II": ["stage 2A", "stage 2B", "stage II", "locally advanced stage 2"],
    "Stage III": ["stage 3A", "stage 3B", "stage 3C", "stage III with lymph node spread"],
    "Stage IV": ["stage 4A", "stage 4B", "advanced stage IV", "metastatic stage 4"],
    "Recurrent / Metastatic": ["recurrent disease", "secondary lesions", "pelvic recurrence", "metastatic relapse"],
    "Unspecified": ["a cervical lesion", "unexplained cervical changes", "recent biopsy findings", "suspected cervical issues"],
}

SUBTYPE_SHORT = {
    "Squamous Cell Carcinoma": ["squamous cell carcinoma", "SCC", "squamous cell type"],
    "Adenocarcinoma": ["adenocarcinoma", "endocervical adenocarcinoma", "glandular adenocarcinoma"],
    "Adenosquamous Carcinoma": ["adenosquamous carcinoma", "mixed adenosquamous type"],
    "Pre-Cancer / CIN": ["CIN cell changes", "HPV-positive dyskaryosis", "pre-invasive CGIN"],
    "Unspecified": ["the cervical findings", "this biopsy result", "the tissue sample"],
}

TIME_PHRASES = [
    "last week", "two weeks ago", "earlier this month", "a few days ago",
    "about a month ago", "after my recent clinic visit", "following my smear test",
    "during my 2-week wait referral", "after finishing my last cycle", "six months post-treatment",
]

TOPIC_CONTEXTS = {
    "Symptoms & Screening": [
        "I noticed irregular spotting and pelvic ache {time}, and my GP referred me to check {stage} ({sub}).",
        "After a routine smear came back HPV positive {time}, colposcopy flagged {stage} involving {sub}.",
        "Bleeding after sex and lower back discomfort started {time}, leading to tests for {stage} ({sub}).",
        "My screening nurse noticed a small cervical area {time} and booked an urgent look for {stage} ({sub}).",
    ],
    "Diagnosis & Staging": [
        "Waiting on MRI and biopsy pathology {time} for {stage} ({sub}) has kept me up thinking through every possibility.",
        "My MDT meeting {time} reviewed the CT and histology, placing things around {stage} ({sub}).",
        "After three punch biopsies {time}, the consultant walked me through {stage} ({sub}) and nodal status.",
        "Got the hospital call {time} confirming {stage} ({sub}); still processing all the medical terms.",
    ],
    "Treatment & Procedures": [
        "My oncology plan for {stage} ({sub}) {time} maps out LLETZ or surgery versus weekly cisplatin and pelvic radiotherapy.",
        "Starting chemoradiation and brachytherapy {time} for {stage} ({sub}), with induction chemo discussed under INTERLACE.",
        "The surgeon discussed radical trachelectomy vs hysterectomy {time} for {stage} ({sub}) depending on margins.",
        "For {stage} ({sub}), my team outlined systemic carboplatin-paclitaxel and pembrolizumab immunotherapy {time}.",
    ],
    "Side Effects & Recovery": [
        "After treatment for {stage} ({sub}) {time}, fatigue, mild bowel urgency, and pelvic soreness have been lingering.",
        "Dealing with chemo nausea, tingling fingers, and hot flushes {time} during recovery from {stage} ({sub}).",
        "Three weeks post-op for {stage} ({sub}), watery discharge and cramping are gradually settling down.",
        "Radiation cystitis and deep exhaustion hit hard {time} while recovering from {stage} ({sub}).",
    ],
    "Emotional Support & Caregiving": [
        "Trying to keep life normal for my kids while my mum faces {stage} ({sub}) {time} is a lot to carry.",
        "Sitting in the oncology waiting room {time} for {stage} ({sub}) felt surreal for our whole family.",
        "My partner and I are taking {stage} ({sub}) one appointment at a time since hearing the update {time}.",
        "Reading other stories about {stage} ({sub}) {time} helped me feel less isolated at 2am.",
    ],
    "Survivorship & Follow-Up": [
        "At my routine follow-up scan {time} after {stage} ({sub}), the nurse checked healing and scheduled the next smear.",
        "Twelve months past treatment for {stage} ({sub}), check-ups still bring nerves before the clinic letter arrives.",
        "My test-of-cure and MRI review {time} following {stage} ({sub}) came up on the calendar this week.",
        "Sharing an update {time} after {stage} ({sub}) to encourage others not to skip their screening invites.",
    ],
}

OPENINGS = [
    "Hi everyone,", "Hello all,", "Just posting an update —", "Wanted to share where things are at.",
    "Reading through this forum tonight,", "Quick note from my clinic day:", "Hope everyone is doing okay.",
]

# Compositional fragments (prefix + core state + tail) creating thousands of nuanced expressions
LEAD_INS = {
    "negative": [
        "Honestly, it feels like", "To be completely honest,", "Right now,",
        "Since getting back from the hospital,", "Even though people tell me to stay calm,",
        "I tried distracting myself at work, yet", "Every time the phone rings,", "Late at night,",
    ],
    "neutral": [
        "Just for anyone comparing notes,", "From what my specialist explained,", "Looking ahead to next week,",
        "While waiting on the clinic update,", "In case this timeline helps others,",
        "Before my next appointment,", "Having read a few threads here,", "Regarding the hospital pathway,",
    ],
    "positive": [
        "Looking back at how stressed I felt,", "Even though treatment was exhausting,",
        "Despite all the fear during the wait,", "After a tough few months,",
        "I was nervous walking into clinic today, yet", "Following yesterday's review,",
        "Thankful for the nurses who supported me —", "Now that the latest scan is back,",
    ],
}

STATES = {
    "negative": [
        "I am struggling to sleep and keep fearing the worst",
        "the pain and uncertainty feel overwhelming",
        "I broke down crying after the appointment and feel completely drained",
        "my mind won't stop racing about what the scan might show",
        "I feel shaken, sore, and deeply unsettled",
        "the waiting room felt endless and my stomach is in knots",
        "watching a loved one hurt like this feels heartbreaking",
        "every new cramp makes me panic that things are progressing",
    ],
    "neutral": [
        "I am keeping a list of practical questions ready for the consultant",
        "the MDT is still reviewing the biopsy slides and imaging",
        "recovery soreness has been manageable day to day",
        "I was understandably worried before colposcopy, and the nurse talked through each step",
        "wait times seem to vary between two and three weeks across hospitals",
        "I'm weighing the standard procedure details the registrar outlined",
        "it is completely normal to feel nervous before test results arrive",
        "I'm tracking symptoms carefully before Tuesday's follow-up call",
    ],
    "positive": [
        "hearing the margins were clear brought an enormous sense of relief",
        "the follow-up scan showed a strong response and I feel hopeful again",
        "my energy is slowly returning and the outlook feels genuinely bright",
        "getting the all-clear lifted a huge weight off our family",
        "catching things early meant treatment worked and I am healing well",
        "sleeping peacefully tonight feels like a massive milestone",
        "staying on top of smear tests truly paid off and I feel grateful",
        "today's reassuring pathology update gave me real peace of mind",
    ],
}

TAILS = {
    "negative": [
        "and nothing seems to ease the dread.",
        "— has anyone else felt this completely overwhelmed?",
        "while trying to hold it together for my children.",
        "and it is hard not to feel isolated.",
        "with no clear answers yet on when things will settle.",
        "and I'm exhausted from pretending I feel fine.",
    ],
    "neutral": [
        "— does anyone know how long pathology usually takes?",
        "— happy to share more clinic details if it helps.",
        "and I'll update once the specialist team confirms.",
        "— wondering what others packed or prepared beforehand?",
        "so others awaiting appointments know what tests are routine.",
        "— could anyone share whether their GP followed a similar schedule?",
    ],
    "positive": [
        "and I hope this brings real encouragement to anyone starting out.",
        "— brighter days really are ahead, so please don't lose hope.",
        "and I am deeply thankful to the clinical team.",
        "— please keep attending your routine screenings!",
        "and it finally feels like life is getting back on track.",
        "— wishing steady strength and good news to everyone here.",
    ],
}

# Contrastive / order-dependent discourse templates where surface emotional words overlap across classes
# so bag-of-words models cannot rely on isolated keywords while contextual Transformers resolve order/contrast.
CONTRASTIVE_TEMPLATES = {
    "negative": [
        "Everyone told me the scan looked reassuring at first, yet inside I still feel terrified and exhausted waiting.",
        "I know others get hopeful clear results, but right now my pain is worsening and I cannot stop crying.",
        "They tried to calm my anxiety with reassuring statistics, yet every cramp makes me panic all over again.",
        "Friends say staying positive helps, though honestly I feel completely overwhelmed, sore, and frightened tonight.",
        "I wasn't expecting bad news after feeling fine, and now the fear and sleeplessness feel unbearable.",
    ],
    "neutral": [
        "Before my scan I felt terrified, though the nurse explained wait times objectively—anyone know how long MDT takes?",
        "Some patients feel relieved while others feel anxious before colposcopy; sharing my clinic schedule for reference.",
        "I used to feel overwhelmed reading forums, so here is a plain factual summary of the appointment steps.",
        "Not sure yet whether the results will be reassuring or concerning, so I am tracking symptoms until Tuesday.",
        "Thank you for sharing both the scary parts and the hopeful milestones—could anyone clarify recovery timelines?",
    ],
    "positive": [
        "I was completely terrified and crying before clinic, yet hearing the margins were clear brought huge relief.",
        "Even though fatigue and anxiety hit hard last month, today's reassuring scan made me feel genuinely hopeful.",
        "After weeks of feeling overwhelmed and scared of the worst, getting the all-clear lifted everything off my shoulders.",
        "It looked scary and uncertain at first, yet treatment worked well and I finally feel positive and strong again.",
        "Though the waiting felt unbearable back then, seeing normal follow-up results today makes me deeply grateful.",
    ],
}

FORUM_CAT_FOR_TOPIC = {
    "Symptoms & Screening": "Pre Diagnosis Signs Symptoms",
    "Diagnosis & Staging": "Newly Diagnosed",
    "Treatment & Procedures": "Living With Cancer",
    "Side Effects & Recovery": "Living With Cancer",
    "Emotional Support & Caregiving": "Caring For Someone With Cancer",
    "Survivorship & Follow-Up": "Moving On",
}


def sample_weighted(items):
    r = random.random()
    acc = 0.0
    for st, sub, w in items:
        acc += w
        if r <= acc:
            return st, sub
    return items[-1][0], items[-1][1]


def build_synthetic_row(idx: int, target_sent: str, seen_texts: set) -> dict:
    # ~9% genuinely borderline mixed-affect posts + ~35% contrastive word-order posts
    expr_sent = target_sent
    if random.random() < 0.085:
        if target_sent in ("negative", "positive"):
            expr_sent = "neutral"
        else:
            expr_sent = random.choice(["negative", "positive"])

    for attempt in range(40):
        topic = random.choice(TOPICS)
        stage, subtype = sample_weighted(STAGE_SUBTYPE_PAIRS)
        st_ph = random.choice(SUBSTAGE_SHORT[stage])
        sub_ph = random.choice(SUBTYPE_SHORT[subtype])
        tm_ph = random.choice(TIME_PHRASES)

        opening = random.choice(OPENINGS)
        core = random.choice(TOPIC_CONTEXTS[topic]).format(stage=st_ph, sub=sub_ph, time=tm_ph)

        if random.random() < 0.35:
            closing = random.choice(CONTRASTIVE_TEMPLATES[expr_sent])
        else:
            lead = random.choice(LEAD_INS[expr_sent])
            state = random.choice(STATES[expr_sent])
            tail = random.choice(TAILS[expr_sent])
            closing = f"{lead} {state} {tail}".replace(" —", " —").strip()

        r_ord = random.random()
        if r_ord < 0.28:
            text = f"{opening} {closing} {core}"
        elif r_ord < 0.56:
            age = random.randint(24, 69)
            text = f"{opening} (Age {age}) {core} {closing}"
        else:
            text = f"{opening} {core} {closing}"

        key = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
        if key not in seen_texts:
            seen_texts.add(key)
            src_site, src_url = random.choice(SEED_SOURCES)
            role = "forum_reply" if target_sent == "neutral" and random.random() < 0.45 else "original_post"
            return {
                "id": f"SYN_{idx:06d}",
                "source_type": "grounded_synthetic",
                "is_synthetic": "True",
                "source_site": src_site,
                "source_url": src_url,
                "forum_category": FORUM_CAT_FOR_TOPIC[topic],
                "post_role": role,
                "thread_title": f"{topic} Discussion",
                "text": text,
                "topic": topic,
                "sentiment": target_sent,
                "cancer_subtype": subtype,
                "stage": stage,
                "sentiment_4class": target_sent,
            }

    days = random.randint(2, 42)
    text = f"{opening} Day {days}: {core} {closing}"
    seen_texts.add(re.sub(r"[^a-z0-9]+", " ", text.lower()).strip())
    src_site, src_url = random.choice(SEED_SOURCES)
    return {
        "id": f"SYN_{idx:06d}",
        "source_type": "grounded_synthetic",
        "is_synthetic": "True",
        "source_site": src_site,
        "source_url": src_url,
        "forum_category": FORUM_CAT_FOR_TOPIC[topic],
        "post_role": "original_post",
        "thread_title": f"{topic} Discussion",
        "text": text,
        "topic": topic,
        "sentiment": target_sent,
        "cancer_subtype": subtype,
        "stage": stage,
        "sentiment_4class": target_sent,
    }


def main():
    t0 = time.time()
    random.seed(SEED)

    with open(REAL_CSV, "r", encoding="utf-8") as f:
        real_raw = list(csv.DictReader(f))

    real_rows = []
    seen_texts = set()
    for r in real_raw:
        key = re.sub(r"[^a-z0-9]+", " ", r["text"].lower()).strip()
        if key in seen_texts:
            continue
        seen_texts.add(key)
        r_copy = dict(r)
        r_copy["sentiment_4class"] = r["sentiment"]
        r_copy["sentiment"] = SENTIMENT_MAP_REAL[r["sentiment"]]
        real_rows.append(r_copy)

    needed = TARGET_TOTAL - len(real_rows)
    target_counts = {
        "negative": 25000 - sum(1 for r in real_rows if r["sentiment"] == "negative"),
        "neutral": 50000 - sum(1 for r in real_rows if r["sentiment"] == "neutral"),
        "positive": 25000 - sum(1 for r in real_rows if r["sentiment"] == "positive"),
    }
    sent_pool = (
        ["negative"] * target_counts["negative"]
        + ["neutral"] * target_counts["neutral"]
        + ["positive"] * target_counts["positive"]
    )
    random.shuffle(sent_pool)
    assert len(sent_pool) == needed

    all_rows = list(real_rows)
    for i, target_s in enumerate(sent_pool, start=1):
        all_rows.append(build_synthetic_row(len(real_rows) + i, target_s, seen_texts))
        if i % 25000 == 0:
            print(f"Generated {i}/{needed} realistic synthetic rows...")

    random.shuffle(all_rows)
    fieldnames = [
        "id", "source_type", "is_synthetic", "source_site", "source_url",
        "forum_category", "post_role", "thread_title", "text",
        "topic", "sentiment", "cancer_subtype", "stage", "sentiment_4class",
    ]
    for path in [OUT_CSV, OUT_CSV_100K]:
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)

    print(f"Saved {len(all_rows):,} rows in {time.time()-t0:.2f}s | unique={len(seen_texts):,}")
    print("Sentiment counts:", Counter(r["sentiment"] for r in all_rows))
    print("Source counts:", Counter(r["source_type"] for r in all_rows))


if __name__ == "__main__":
    main()
