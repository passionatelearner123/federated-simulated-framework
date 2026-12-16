import csv
import os
import random
import re
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "data")
IN_CSV = os.path.join(DATA_DIR, "scraped_real_raw.csv")
OUT_CSV = os.path.join(DATA_DIR, "scraped_cervical_cancer_labeled.csv")


def clean_forum_text(text: str, post_role: str) -> str:
    t = re.sub(r"\s+", " ", text or "").strip()
    if post_role == "original_post":
        t = re.sub(
            r"^.*?\b(?:Offline|Online)\s+\S+\s+(?:over\s+)?(?:\d+|a|an)\s+(?:year|years|month|months|week|weeks|day|days|hour|hours|minute|minutes)\s+ago\s+",
            "",
            t,
            flags=re.IGNORECASE,
        )
        t = re.sub(r"\s*Join to reply\s+Sign in to reply\s+Cancel\s*$", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*Sign in to reply\s*$", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*Join to reply\s*$", "", t, flags=re.IGNORECASE)
    return t.strip()


def is_valid_patient_record(row: dict, cleaned_text: str) -> bool:
    if len(cleaned_text) < 40:
        return False
    low = cleaned_text.lower()
    bad_phrases = [
        "our scientists have been at the forefront",
        "want to find more information about our research",
        "helping more people survive cancer is the aim of everything we do",
        "thanks to research, we've helped change the outlook",
        "explore our timeline of research",
        "our researchers helped pioneer some of the earliest",
        "there are around 3,300 new cervical cancer cases in the uk every year",
    ]
    if any(b in low for b in bad_phrases):
        return False
    if row["source_site"] == "thepatientstory.com" and row["post_role"] == "patient_quote":
        if "american cancer society" in low:
            return False
    return True


def detect_effective_role(text: str, forum_cat: str, post_role: str) -> str:
    if post_role != "forum_reply" and post_role != "nurse_reply":
        return post_role
    low = text.lower()
    nurse_markers = [
        "welcome to the cancer chat",
        "welcome to cancer chat",
        "thank you for posting",
        "thanks for posting",
        "thanks for the post",
        "cancer information nurses",
        "our nurse helpline",
        "freephone 0808",
        "0808 800 4040",
        "moderator",
        "cancer research uk website",
        "we have information on our website",
    ]
    if post_role == "nurse_reply" or any(m in low for m in nurse_markers):
        return "nurse_reply"
    return "forum_reply"


def infer_stage(text: str, title: str) -> str:
    combined = f"{title} {text}".lower()
    if re.search(r"\bstage\s*(?:4|iv)\s*[ab]?\b", combined):
        return "Stage IV"
    if re.search(r"\bstage\s*(?:3|iii)\s*[abc]?\b", combined):
        return "Stage III"
    if re.search(r"\bstage\s*(?:2|ii)\s*[ab]?\b", combined):
        return "Stage II"
    if re.search(r"\bstage\s*(?:1|i)\s*[ab]?\s*[123]?\b", combined):
        return "Stage I"
    if any(
        k in combined
        for k in [
            "secondary cervical",
            "metastatic",
            "metastasis",
            "metastases",
            "recurrence",
            "recurring cervical",
            "cancer returned",
            "cancer came back",
        ]
    ):
        return "Recurrent / Metastatic"
    if re.search(
        r"\b(cin\s*[123]|cgin|precancer|pre-cancer|abnormal cells|borderline changes|high[- ]grade dyskaryosis|low[- ]grade dyskaryosis)\b",
        combined,
    ):
        if "invasive" not in combined and "cancerous cells" not in combined:
            return "Pre-Cancer / CIN"
    return "Unspecified"


def infer_subtype(text: str, title: str) -> str:
    combined = f"{title} {text}".lower()
    if "adenosquamous" in combined:
        return "Adenosquamous Carcinoma"
    if "adenocarcinoma" in combined or "glandular" in combined:
        return "Adenocarcinoma"
    if re.search(r"\b(squamous\s*cell|squamous\s*carcinoma|\bscc\b)\b", combined):
        return "Squamous Cell Carcinoma"
    if re.search(r"\b(cin\s*[123]|cgin|precancer|pre-cancer|dyskaryosis|abnormal cells)\b", combined) and "invasive" not in combined:
        return "Pre-Cancer / CIN"
    return "Unspecified"


def infer_topic(text: str, title: str, forum_cat: str, post_role: str) -> str:
    # For replies, focus on body text (not thread title) so treatment/support replies aren't pulled by OP title
    low = text.lower() if post_role in ("forum_reply", "nurse_reply") else f"{title} {text}".lower()
    cat = forum_cat.lower()
    scores = Counter()

    # Light category priors (stronger for OP, very light for replies)
    prior_w = 1.1 if post_role == "original_post" else 0.4
    if "pre diagnosis" in cat or "signs symptoms" in cat:
        scores["Symptoms & Screening"] += prior_w
    elif "newly diagnosed" in cat:
        scores["Diagnosis & Staging"] += prior_w
    elif "caring for someone" in cat:
        scores["Emotional Support & Caregiving"] += prior_w * 2.0
    elif "moving on" in cat:
        scores["Survivorship & Follow-Up"] += prior_w * 2.0

    symp_kw = [
        "smear", "pap test", "pap smear", "screening", "bleeding", "bleed", "blood", "vaginal",
        "spotting", "discharge", "pelvic pain", "back ache", "back pain", "colposcopy", "hpv",
        "urgent referral", "2 week wait", "2ww", "gp", "symptom", "lesion", "abnormal cells",
        "dyskaryosis", "post-coital", "periods", "cramping", "bloating", "fatigue"
    ]
    diag_kw = [
        "biopsy", "biopsies", "mri", "ct scan", "pet scan", "ultrasound", "waiting for results",
        "pathology", "staging", "stage 1", "stage 2", "stage 3", "stage 4", "stage i", "stage ii",
        "stage iii", "stage iv", "diagnosed", "diagnosis", "lymph node", "cin1", "cin2", "cin3",
        "cgin", "adenocarcinoma", "squamous", "grade", "tumour", "tumor", "mdt"
    ]
    treat_kw = [
        "lletz", "leep", "cone biopsy", "hysterectomy", "trachelectomy", "chemo", "cemo",
        "chemotherapy", "cisplatin", "cystalipan", "carboplatin", "paclitaxel", "practixal",
        "radiotherapy", "rads", "radiation", "chemoradiation", "brachytherapy", "immunotherapy",
        "pembrolizumab", "clinical trial", "interlace", "surgery", "operation", "treatment plan",
        "oncologist", "starting treatment", "cycles", "cold cap"
    ]
    side_kw = [
        "side effect", "hair loss", "nausea", "vomiting", "neuropathy", "tiredness", "exhausted",
        "pain after", "bleeding after lletz", "menopause", "hot flushes", "bowel", "bladder",
        "cystitis", "lymphedema", "lymphoedema", "recovery", "healing", "sore", "cramp",
        "infection", "discharge after", "stoma", "vaginal stenosis", "dilator"
    ]
    emot_kw = [
        "scared", "terrified", "afraid", "anxious", "anxiety", "worried", "overwhelmed", "numb",
        "crying", "devastated", "heartbroken", "my mum", "my mam", "my wife", "my sister",
        "my partner", "my daughter", "telling the kids", "children", "baby", "sorry to hear",
        "thinking of you", "sending hugs", "not alone", "here for you", "mental health",
        "coping", "traumatic", "google", "give it a little boost", "welcome to cancer chat"
    ]
    surv_kw = [
        "remission", "all clear", "ned", "no evidence of disease", "clear margins", "follow-up",
        "follow up", "5 years", "five years", "survivor", "life after", "scan clear",
        "test of cure", "raising awareness", "advocate", "back to normal", "moving on",
        "check up", "successfully treated"
    ]

    for k in symp_kw:
        if k in low:
            scores["Symptoms & Screening"] += 1.2
    for k in diag_kw:
        if k in low:
            scores["Diagnosis & Staging"] += 1.3
    for k in treat_kw:
        if k in low:
            scores["Treatment & Procedures"] += 1.5
    for k in side_kw:
        if k in low:
            scores["Side Effects & Recovery"] += 1.5
    for k in emot_kw:
        if k in low:
            scores["Emotional Support & Caregiving"] += 1.1
    for k in surv_kw:
        if k in low:
            scores["Survivorship & Follow-Up"] += 1.6

    if not scores:
        return "Emotional Support & Caregiving" if post_role in ("forum_reply", "nurse_reply") else "Diagnosis & Staging"
    return scores.most_common(1)[0][0]


def infer_sentiment(text: str, post_role: str) -> str:
    low = text.lower()
    scores = Counter()

    if post_role == "nurse_reply":
        scores["Informational / Supportive"] += 4.5

    # Strip supportive/reassuring phrases before scoring anxiety so helpers aren't mislabeled anxious
    low_for_anx = low
    for neut in [
        "try not to worry", "don't worry", "do not worry", "understandable that you're worried",
        "understandable to feel worried", "sorry to hear", "sorry you're feeling",
        "sorry about the symptoms", "must be worrying", "must be a very difficult time",
        "can be scary", "i know this must be", "stop using google"
    ]:
        low_for_anx = low_for_anx.replace(neut, " ")

    anx_kw = [
        "terrified", "scared", "petrified", "panicking", "panic", "anxious", "anxiety",
        "worried sick", "freaking out", "devastated", "heartbroken", "crying", "can't sleep",
        "overwhelmed", "numb", "surreal", "afraid", "dreading", "awful", "horrible",
        "overthinking", "mind racing", "so worried", "very worried", "really worried",
        "really concerning", "concerning", "frightening", "stressed", "traumatic", "going crazy"
    ]
    seek_kw = [
        "?", "anyone else", "has anyone", "what to expect", "should i", "could this be",
        "does anyone know", "how long", "any advice", "any tips", "wondering if",
        "not sure what", "confused", "unsure", "similar experience", "can anybody help",
        "hoping you can help"
    ]
    info_kw = [
        "welcome to", "i'm sorry to hear", "sorry to hear", "gp", "freephone",
        "you might find it helpful", "contact our helpline", "information on our website",
        "waiting for results is", "every patient is different", "multidisciplinary team",
        "mdt", "standard treatment", "clinical trial", "the smear test is just a screening",
        "feel free to ask", "if you would like to ask"
    ]
    hope_kw = [
        "remission", "all clear", "good news", "relieved", "relief", "grateful", "thankful",
        "optimistic", "hopeful", "positive", "stay strong", "you've got this",
        "successfully treated", "in the clear", "clear margins", "feeling much better",
        "never give up", "glad", "made my day", "turned out all okay", "you will be fine"
    ]

    for k in anx_kw:
        if k in low_for_anx:
            scores["Anxious / Distressed"] += 1.6
    for k in seek_kw:
        if k in low:
            scores["Seeking Advice / Uncertain"] += 1.4 if k != "?" else 0.7
    for k in info_kw:
        if k in low:
            scores["Informational / Supportive"] += 1.5
    for k in hope_kw:
        if k in low:
            scores["Hopeful / Positive"] += 1.5

    if not scores:
        return "Informational / Supportive" if post_role in ("forum_reply", "nurse_reply", "story_summary", "story_paragraph", "patient_quote") else "Seeking Advice / Uncertain"
    return scores.most_common(1)[0][0]


def main():
    with open(IN_CSV, "r", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    cleaned_rows = []
    seen_texts = set()

    for row in raw_rows:
        txt = clean_forum_text(row["text"], row["post_role"])
        if not is_valid_patient_record(row, txt):
            continue
        key = txt.lower()
        if key in seen_texts:
            continue
        seen_texts.add(key)

        eff_role = detect_effective_role(txt, row["forum_category"], row["post_role"])
        stage = infer_stage(txt, row["thread_title"])
        subtype = infer_subtype(txt, row["thread_title"])
        topic = infer_topic(txt, row["thread_title"], row["forum_category"], eff_role)
        sentiment = infer_sentiment(txt, eff_role)

        cleaned_rows.append({
            "id": f"REAL_{len(cleaned_rows)+1:06d}",
            "source_type": "scraped_real",
            "is_synthetic": "False",
            "source_site": row["source_site"],
            "source_url": row["source_url"],
            "forum_category": row["forum_category"],
            "post_role": eff_role,
            "thread_title": row["thread_title"],
            "text": txt,
            "topic": topic,
            "sentiment": sentiment,
            "cancer_subtype": subtype,
            "stage": stage,
        })

    fieldnames = [
        "id", "source_type", "is_synthetic", "source_site", "source_url",
        "forum_category", "post_role", "thread_title", "text",
        "topic", "sentiment", "cancer_subtype", "stage"
    ]
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(cleaned_rows)

    print(f"Saved {len(cleaned_rows)} cleaned & labeled real records to {OUT_CSV}")
    for col in ["post_role", "topic", "sentiment", "cancer_subtype", "stage"]:
        print(f"\nDistribution of {col}:")
        for k, v in Counter(r[col] for r in cleaned_rows).most_common():
            print(f"  {k}: {v}")

    random.seed(42)
    print("\n--- 15 Random Labeled Real Samples ---")
    for r in random.sample(cleaned_rows, min(15, len(cleaned_rows))):
        print(
            f"[{r['id']} | {r['post_role']}] topic={r['topic']} | sent={r['sentiment']} | sub={r['cancer_subtype']} | stage={r['stage']}\n"
            f"  Text: {r['text'][:175]}"
        )


if __name__ == "__main__":
    main()
