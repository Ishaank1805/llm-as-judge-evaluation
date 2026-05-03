"""
Build data/mt_dataset.json from a CURATED set of 50 hard, *long*
English→Hindi translation items.

Why curated, not FLORES:
  FLORES sentences are mostly straightforward news, so strong modern
  MT systems score 4-5 on most items, which crushes the judge's
  discriminative signal. We instead use a hand-written set of items
  that target known MT failure modes, and we keep sentences long
  enough (typically 30-60 words, often multi-clause) that several
  difficulties can stack within one item.

  Each item carries:
    - source     : the English sentence
    - reference  : a hand-written Hindi reference translation that
                   handles the challenges correctly
    - challenge  : the primary failure-mode category
    - note       : what specifically makes it hard

  Categories (with rough quotas):
    ambiguity     (9)  — syntactic / pronoun / attachment ambiguity
    scope         (8)  — negation, quantifier, only/even/also scope
    terminology   (7)  — legal / scientific / technical jargon
    honorific     (7)  — register/honorific pick is non-obvious
    polysemy      (7)  — single English word that splits in Hindi
    long_complex  (7)  — long sentence, several clauses, several referents
    cultural      (5)  — culturally specific item needing transcreation

Pipeline:
  1. Load CURATED_ITEMS (50 dicts).
  2. Generate System A translations via Llama 3.3 70B Versatile (Groq).
  3. Generate System B translations via GPT-OSS 120B (OpenRouter).
  4. Tag each item (short/medium/long, number, negation, named_entity)
     for the existing stratified-analysis contract.
  5. Write data/mt_dataset.json.

Run:
    export GROQ_API_KEY=gsk_xxx
    export OPENROUTER_API_KEY=sk-or-xxx
    python data/build_dataset.py

API requests are content-hashed and cached in
$SCRATCH_DIR/_llm_cache/, so re-running the script is free.
"""

import json
import os
import re
import sys
from pathlib import Path

# Make `import config` work regardless of CWD.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import config  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402

OUT_PATH = HERE / "mt_dataset.json"


# ---------------------------------------------------------------------------
# Curated dataset.
# ---------------------------------------------------------------------------
CURATED_ITEMS = [
    # ------------------------------------------------------------------
    # AMBIGUITY (9) — pronoun, attachment, scope-of-reference.
    # ------------------------------------------------------------------
    {
        "source": "The senior researcher told the new graduate student that she had failed to anticipate one of the most fundamental objections that any reviewer with field expertise would inevitably raise.",
        "reference": "वरिष्ठ शोधकर्ता ने नए स्नातक छात्र से कहा कि वह उन सबसे बुनियादी आपत्तियों में से एक का अनुमान लगाने में चूक गई है, जिसे क्षेत्र-विशेषज्ञ कोई भी समीक्षक निश्चित रूप से उठाएगा।",
        "challenge": "ambiguity",
        "note": "'she' is ambiguous — could be researcher or student. Reference resolves to student (more contextually likely; also Hindi forces a gendered choice).",
    },
    {
        "source": "I saw the journalist interview the politician at the gala with the diamond brooch, and afterwards she said the whole encounter had been arranged in advance by the publicity team.",
        "reference": "मैंने पत्रकार को गाला में हीरे की ब्रोच पहने राजनेता का साक्षात्कार लेते देखा, और उसके बाद उसने कहा कि पूरी मुलाक़ात को पहले से ही प्रचार टीम ने तय किया हुआ था।",
        "challenge": "ambiguity",
        "note": "PP-attachment ('with the diamond brooch' could modify journalist, politician, or gala). Reference attaches it to politician. Plus 'she' ambiguity.",
    },
    {
        "source": "After meeting with the union representatives and the factory managers separately, the mediator concluded that they were not negotiating in good faith and that further sessions would simply be a waste of everyone's time.",
        "reference": "यूनियन प्रतिनिधियों और कारख़ाना प्रबंधकों से अलग-अलग मिलने के बाद, मध्यस्थ ने यह निष्कर्ष निकाला कि वे ईमानदारी से बातचीत नहीं कर रहे हैं और आगे की बैठकें केवल सबका समय बर्बाद करेंगी।",
        "challenge": "ambiguity",
        "note": "'they' refers to whom — union, managers, or both? Reference keeps it deliberately plural ('वे') to preserve ambiguity, as the source does.",
    },
    {
        "source": "The CEO confronted the auditor in his office, accusing him of misrepresenting the quarterly figures, but he refused to back down and insisted his calculations had been verified by two independent firms.",
        "reference": "सीईओ ने अपने कार्यालय में लेखा-परीक्षक का सामना किया और उस पर तिमाही आँकड़ों को ग़लत तरीके से पेश करने का आरोप लगाया, लेकिन लेखा-परीक्षक ने पीछे हटने से इनकार कर दिया और ज़ोर देकर कहा कि उसकी गणनाएँ दो स्वतंत्र फ़र्मों द्वारा सत्यापित की गई हैं।",
        "challenge": "ambiguity",
        "note": "Three 'his/he' references — CEO's office? auditor backing down? Reference disambiguates: office=CEO's, refusal=auditor's. Hindi forces explicit subject.",
    },
    {
        "source": "The startup founders blamed the venture capital firm for the failed launch, but the partners countered that they had repeatedly warned them about the unrealistic timeline and the engineering team's lack of experience.",
        "reference": "स्टार्टअप के संस्थापकों ने असफल लॉन्च के लिए वेंचर कैपिटल फ़र्म को दोषी ठहराया, लेकिन भागीदारों ने जवाब में कहा कि उन्होंने संस्थापकों को बार-बार अवास्तविक समय-सीमा और इंजीनियरिंग टीम के अनुभव की कमी के बारे में चेतावनी दी थी।",
        "challenge": "ambiguity",
        "note": "'they...them' — who warned whom? Reference resolves: partners warned founders. Hindi 'उन्होंने... संस्थापकों को' makes it explicit.",
    },
    {
        "source": "She decided not to attend the conference because of the controversial keynote speaker, which most of her colleagues thought was a principled stand but which her supervisor considered a serious breach of professional decorum.",
        "reference": "विवादास्पद मुख्य वक्ता के कारण उसने सम्मेलन में न जाने का निर्णय लिया, जिसे उसके अधिकांश सहकर्मियों ने सैद्धांतिक रुख माना, लेकिन उसके पर्यवेक्षक ने इसे पेशेवर शिष्टाचार का गंभीर उल्लंघन माना।",
        "challenge": "ambiguity",
        "note": "Two 'which' clauses with same antecedent (her decision). Hindi needs careful relative-clause threading; 'जिसे... इसे' works.",
    },
    {
        "source": "When the manuscript reviewers raised concerns about the methodology, the lead author dismissed them as politically motivated, which the editor described as the most regrettable response he had encountered in his fifteen years at the journal.",
        "reference": "जब पांडुलिपि के समीक्षकों ने पद्धति पर सवाल उठाए, तो प्रमुख लेखक ने उन्हें राजनीति से प्रेरित बताकर ख़ारिज कर दिया, जिसे संपादक ने पत्रिका में अपने पंद्रह वर्षों के दौरान देखी गई सबसे खेदजनक प्रतिक्रिया कहा।",
        "challenge": "ambiguity",
        "note": "'them' = concerns or reviewers? Reference takes it as concerns ('उन्हें' agreeing with feminine plural सवालें... actually masculine plural here). Plus 'which' has clausal antecedent.",
    },
    {
        "source": "The lawyer met with her client and his estranged business partner in the conference room, and although she had hoped that the two would be able to negotiate a settlement directly, it became apparent within the first ten minutes that she would have to mediate every exchange between them herself.",
        "reference": "वकील ने अपने मुवक्किल और उसके अलग हो चुके व्यापारिक साझेदार से सम्मेलन कक्ष में मुलाक़ात की, और हालाँकि उसे उम्मीद थी कि दोनों आपस में सीधे समझौता कर पाएँगे, पहले दस मिनट में ही यह स्पष्ट हो गया कि उसे ही उनके बीच के हर आदान-प्रदान की मध्यस्थता करनी पड़ेगी।",
        "challenge": "ambiguity",
        "note": "'her... his... she... them... herself' — multiple cross-referencing pronouns. Hindi forces explicit possessor ('अपने मुवक्किल' / 'उसके... साझेदार') and consistent gender for the lawyer.",
    },
    {
        "source": "The principal informed the parents that the new disciplinary policy, which had been the subject of considerable debate within the staff, would be communicated to the students at an assembly on Monday, and that any objections they might have should be submitted in writing before the end of the week.",
        "reference": "प्रधानाचार्य ने अभिभावकों को सूचित किया कि नई अनुशासन नीति, जो स्टाफ़ के भीतर काफ़ी बहस का विषय रही है, सोमवार को एक सभा में छात्रों को बताई जाएगी, और यह कि अभिभावकों को यदि कोई आपत्ति हो तो वे सप्ताहांत से पहले लिखित रूप में दर्ज कराएँ।",
        "challenge": "ambiguity",
        "note": "'they' = parents, students, or staff? Reference resolves to parents (the addressees). Hindi 'अभिभावकों को... वे' makes it explicit.",
    },

    # ------------------------------------------------------------------
    # SCOPE (8) — negation, quantifier, only/even/also.
    # ------------------------------------------------------------------
    {
        "source": "Not all of the safety violations identified in the inspection report were considered serious enough to warrant immediate corrective action by the regulatory authority.",
        "reference": "निरीक्षण रिपोर्ट में चिह्नित सभी सुरक्षा उल्लंघनों को इतना गंभीर नहीं माना गया कि नियामक प्राधिकरण द्वारा तत्काल सुधारात्मक कार्रवाई की जाए।",
        "challenge": "scope",
        "note": "'Not all' ≠ 'all... not'. Reference preserves the partial-negation reading: some were serious, some weren't.",
    },
    {
        "source": "Only the senior partners are authorized to approve transactions above the ten-million threshold, and even they must seek board ratification if any single counterparty represents more than fifteen percent of the firm's exposure.",
        "reference": "केवल वरिष्ठ साझेदार ही एक करोड़ की सीमा से ऊपर के लेनदेनों को मंज़ूरी देने के लिए अधिकृत हैं, और उन्हें भी बोर्ड की पुष्टि लेनी पड़ती है यदि कोई एक प्रतिपक्ष फ़र्म के कुल जोखिम के पंद्रह प्रतिशत से अधिक हो।",
        "challenge": "scope",
        "note": "'Only' restrictive on 'senior partners'; 'even they' is exception within the exception. Hindi 'केवल... ही' / 'उन्हें भी' must align.",
    },
    {
        "source": "The committee did not recommend that the proposal be rejected outright, but it also did not endorse the specific implementation timeline that the working group had submitted for consideration.",
        "reference": "समिति ने यह सिफ़ारिश नहीं की कि प्रस्ताव को सिरे से ख़ारिज कर दिया जाए, लेकिन उसने उस विशिष्ट कार्यान्वयन समय-सीमा का भी समर्थन नहीं किया जिसे कार्य समूह ने विचार के लिए प्रस्तुत किया था।",
        "challenge": "scope",
        "note": "Two negations with different scopes ('did not recommend rejection' = neutral on the proposal; 'also did not endorse' = doesn't support the timeline). Common MT slip: collapsing both.",
    },
    {
        "source": "Few of the volunteers who signed up for the long-term study completed all twelve follow-up assessments, and almost none of them did so within the originally scheduled time window.",
        "reference": "दीर्घकालिक अध्ययन के लिए नामांकित स्वयंसेवकों में से बहुत कम ही ऐसे थे जिन्होंने सभी बारह अनुवर्ती मूल्यांकन पूरे किए, और उनमें से लगभग कोई भी मूल रूप से निर्धारित समय-सीमा के भीतर ऐसा नहीं कर सका।",
        "challenge": "scope",
        "note": "'Few' (downward-entailing quantifier — most did NOT complete) is famously hard for MT. 'almost none' compounds it.",
    },
    {
        "source": "It is not impossible that some of the witnesses were coached, but the prosecution has presented no concrete evidence of any such coaching, and the judge has indicated that mere suspicion will not be sufficient.",
        "reference": "यह असंभव नहीं है कि कुछ गवाहों को सिखाया-पढ़ाया गया हो, लेकिन अभियोजन पक्ष ने ऐसी किसी भी सिखावट का कोई ठोस सबूत पेश नहीं किया है, और न्यायाधीश ने संकेत दिया है कि केवल संदेह पर्याप्त नहीं होगा।",
        "challenge": "scope",
        "note": "Double negative 'not impossible' = mildly possible; many MT systems collapse to 'impossible' or to confident 'possible'.",
    },
    {
        "source": "Hardly anyone in the organization, with the possible exception of the founder herself, fully understood the legal exposure that the new contract structure would create over the next several fiscal years.",
        "reference": "संगठन में मुश्किल से ही कोई था, संभवतः केवल संस्थापक स्वयं को छोड़कर, जो उस क़ानूनी जोखिम को पूरी तरह समझता था जो नई अनुबंध संरचना अगले कई वित्तीय वर्षों में पैदा करेगी।",
        "challenge": "scope",
        "note": "'Hardly anyone... with possible exception' is a complex negative+exception structure. Many MT systems flatten to plain 'no one'.",
    },
    {
        "source": "Every applicant who has not already submitted at least two letters of recommendation by the original deadline will be required to provide an additional written justification before the review committee can consider their file.",
        "reference": "हर वह आवेदक जिसने मूल समय-सीमा तक कम से कम दो अनुशंसा-पत्र पहले से जमा नहीं किए हैं, उसे समीक्षा समिति द्वारा उसकी फ़ाइल पर विचार किए जाने से पहले अतिरिक्त लिखित स्पष्टीकरण देना होगा।",
        "challenge": "scope",
        "note": "Universal quantifier ('every') + embedded negation ('has not... at least two') + obligation modal. Three-way scope interaction; MT systems often misplace the negation.",
    },
    {
        "source": "The minister insisted that no agreement had been reached on any of the disputed clauses, and that even the framework itself remained subject to revision until the working group had reviewed every single one of the objections raised by the regional governments.",
        "reference": "मंत्री ने ज़ोर देकर कहा कि किसी भी विवादास्पद धारा पर कोई समझौता नहीं हुआ है, और यह कि ढाँचा भी तब तक संशोधन के अधीन बना रहेगा जब तक कार्य समूह क्षेत्रीय सरकारों द्वारा उठाई गई हर एक आपत्ति की समीक्षा न कर ले।",
        "challenge": "scope",
        "note": "Negation distributed over 'no... any', plus 'even the framework' inclusive scope, plus 'every single one' universal. MT often loses the 'not... any' force in Hindi.",
    },

    # ------------------------------------------------------------------
    # HONORIFIC (7) — register/honorific underspecification.
    # ------------------------------------------------------------------
    {
        "source": "When the young man finally found the courage to call his late father's old friend, the retired colonel listened patiently to his explanation and then asked him to come visit the next afternoon.",
        "reference": "जब युवक ने आख़िरकार अपने स्वर्गीय पिता के पुराने मित्र को फ़ोन करने की हिम्मत जुटाई, तो सेवानिवृत्त कर्नल साहब ने उसकी बात धैर्यपूर्वक सुनी और फिर उससे अगले दिन दोपहर बाद मिलने आने को कहा।",
        "challenge": "honorific",
        "note": "Father's friend + retired colonel → high honorific ('साहब', plural verbs); young man → 'उसकी/उससे' non-honorific. MT often picks one register for all.",
    },
    {
        "source": "The maid greeted the professor warmly when he returned from his lecture, took his bag from him without being asked, and inquired in a polite but slightly guarded tone whether he would be wanting his evening tea sooner than usual.",
        "reference": "प्रोफ़ेसर साहब जब अपना व्याख्यान देकर लौटे तो नौकरानी ने उनका गर्मजोशी से स्वागत किया, बिना कहे उनके हाथ से बैग ले लिया, और विनम्र पर थोड़े सतर्क स्वर में पूछा कि क्या वे अपनी शाम की चाय आज सामान्य से जल्दी लेना चाहेंगे।",
        "challenge": "honorific",
        "note": "Asymmetric register: maid uses honorifics for professor (आप/वे); narrator describes maid neutrally. Hindi forces explicit pronouns/verbs.",
    },
    {
        "source": "The grandmother told her grandson, who had just returned from his first semester at university, that she was proud of him but also worried about the direction his political views seemed to be taking.",
        "reference": "दादी ने अपने पोते से, जो विश्वविद्यालय में अपना पहला सेमेस्टर पूरा करके लौटा था, कहा कि उन्हें उस पर गर्व है लेकिन उन्हें इस बात की भी चिंता है कि उसके राजनीतिक विचार जिस दिशा में जा रहे हैं वह सही नहीं लगती।",
        "challenge": "honorific",
        "note": "Grandmother → grandson direction is intimate-but-elder; Hindi typically gives elder honorific verbs ('उन्हें') even when speaking to a child. Tricky pick.",
    },
    {
        "source": "After the meeting ended, the intern politely asked the visiting director if she might be permitted to ask one or two follow-up questions about the methodology, and the director, somewhat surprised, agreed.",
        "reference": "बैठक समाप्त होने के बाद, इंटर्न ने आगंतुक निदेशक से विनम्रता से पूछा कि क्या उसे पद्धति पर एक-दो अतिरिक्त सवाल पूछने की अनुमति मिल सकती है, और निदेशक महोदया ने कुछ हैरानी के साथ सहमति जताई।",
        "challenge": "honorific",
        "note": "Female director needs feminine + honorific ('निदेशक महोदया... ने... जताई'); intern is junior + female ('उसे'). MT systems frequently default to masculine.",
    },
    {
        "source": "He turned to his old teacher, who had aged visibly since their last meeting nearly twenty years ago, and asked her in a quiet voice whether the manuscript he had brought was finally good enough.",
        "reference": "वह अपनी पुरानी शिक्षिका की ओर मुड़ा, जो उनकी पिछली मुलाक़ात के बाद, जो लगभग बीस साल पहले हुई थी, स्पष्ट रूप से बूढ़ी हो चुकी थीं, और उसने धीमी आवाज़ में उनसे पूछा कि क्या जो पांडुलिपि वह लाया है वह अंततः पर्याप्त अच्छी है।",
        "challenge": "honorific",
        "note": "Female teacher (elder, respected) demands honorific feminine plural ('हो चुकी थीं', 'उनसे'); 'he' (former student) is non-honorific.",
    },
    {
        "source": "The boy's mother greeted the family priest at the door, touched his feet in the customary manner, and asked him whether he would do them the kindness of sitting for a few minutes before he had to leave for his next engagement.",
        "reference": "लड़के की माँ ने दरवाज़े पर परिवार के पुरोहित का स्वागत किया, परंपरागत तरीक़े से उनके चरण-स्पर्श किए, और उनसे विनती की कि क्या वे अगली भेंट के लिए जाने से पहले कुछ देर बैठने की कृपा करेंगे।",
        "challenge": "honorific",
        "note": "Priest gets highest honorific (वे, करेंगे, कृपा); मा is intimate-narrator. 'touched his feet' is a religious-cultural action requiring 'चरण-स्पर्श' (not literal 'पैर छूना').",
    },
    {
        "source": "When the office assistant brought the morning files to the chairman, she noticed that he had not yet had his tea, and although it was strictly speaking not part of her duties, she quietly informed the canteen staff that the chairman was waiting.",
        "reference": "जब कार्यालय सहायिका सुबह की फ़ाइलें अध्यक्ष महोदय के पास लाईं, तो उन्होंने देखा कि उन्होंने अभी तक चाय नहीं ली है, और हालाँकि सख़्त तौर पर यह उनके कर्तव्यों का हिस्सा नहीं था, उन्होंने चुपचाप कैंटीन के कर्मचारियों को सूचित कर दिया कि अध्यक्ष महोदय प्रतीक्षा कर रहे हैं।",
        "challenge": "honorific",
        "note": "Chairman = highest honorific (अध्यक्ष महोदय, उन्होंने ली है, प्रतीक्षा कर रहे हैं); office assistant is junior but also female, so 'उन्होंने देखा' (her noticing) is honorific-neutral. Most MT systems collapse both to non-honorific.",
    },

    # ------------------------------------------------------------------
    # POLYSEMY (7) — single English word forks in Hindi.
    # ------------------------------------------------------------------
    {
        "source": "The bank along the river had been gradually eroded by successive monsoons, and the local cooperative bank, which financed most of the farming in the area, was now considering whether to relocate its branch office.",
        "reference": "नदी का किनारा कई मानसूनों के दौरान धीरे-धीरे कटता चला गया था, और स्थानीय सहकारी बैंक, जो इस क्षेत्र की अधिकांश खेती के लिए वित्त उपलब्ध कराता था, अब अपनी शाखा को कहीं और स्थानांतरित करने पर विचार कर रहा था।",
        "challenge": "polysemy",
        "note": "Two senses of 'bank' in same sentence: river-bank (किनारा) and financial bank (बैंक). MT must split correctly.",
    },
    {
        "source": "Spring is the most unpredictable season in the foothills, with sudden flash floods often carrying away the very natural springs that villagers depend on for their drinking water for the rest of the year.",
        "reference": "तलहटी में बसंत सबसे अनिश्चित मौसम होता है, अचानक आने वाली बाढ़ अक्सर उन्हीं प्राकृतिक झरनों को बहा ले जाती है जिन पर ग्रामीण साल के बाक़ी समय अपने पीने के पानी के लिए निर्भर रहते हैं।",
        "challenge": "polysemy",
        "note": "'Spring' = season (बसंत) AND 'springs' = water sources (झरने). Same word, two clearly different referents.",
    },
    {
        "source": "The judge expressed surprise that an officer of the court would consider it fair to bring such a case forward when the underlying facts had already been settled in a separate fair-housing dispute the previous year.",
        "reference": "न्यायाधीश ने आश्चर्य व्यक्त किया कि न्यायालय का कोई अधिकारी इस मामले को आगे बढ़ाना उचित कैसे समझ सकता है, जबकि अंतर्निहित तथ्य पिछले वर्ष एक अलग आवास-न्याय विवाद में पहले ही तय हो चुके थे।",
        "challenge": "polysemy",
        "note": "'Fair' as adjective (just/उचित) and as compound element ('fair-housing' = housing-justice). Two different translations needed.",
    },
    {
        "source": "He used to run a small printing press out of the basement of his uncle's bookshop, and although the press itself broke down years ago, the cramped corner where it once stood still carries the faint smell of ink and machine oil.",
        "reference": "वह अपने चाचा की किताबों की दुकान के तहख़ाने से एक छोटा प्रिंटिंग प्रेस चलाता था, और हालाँकि वह मशीन कई साल पहले ख़राब हो चुकी है, जिस तंग कोने में वह कभी रखी हुई थी, वहाँ से अब भी स्याही और मशीन के तेल की हल्की महक आती रहती है।",
        "challenge": "polysemy",
        "note": "'press' = the machine vs 'press' as institution (avoided). 'broke down' = stopped working (ख़राब हो जाना), not 'collapsed in tears'.",
    },
    {
        "source": "After studying the matter for several weeks, the council resolved that the matter of compensation would be addressed in a subsequent meeting, since matter-of-fact accounting alone could not capture the full damage to the families involved.",
        "reference": "मामले का कई हफ़्तों तक अध्ययन करने के बाद, परिषद ने तय किया कि मुआवज़े का प्रश्न किसी आगामी बैठक में सुलझाया जाएगा, क्योंकि केवल शुष्क-तथ्यात्मक लेखांकन से प्रभावित परिवारों की पूरी क्षति का आकलन नहीं किया जा सकता।",
        "challenge": "polysemy",
        "note": "'matter' three times: subject (मामला), issue (प्रश्न), and 'matter-of-fact' (शुष्क-तथ्यात्मक — adjectival). Each needs different rendering.",
    },
    {
        "source": "The light from the small lamp was barely enough to read by, and the editor's manuscript, which was much heavier than its slim binding suggested, kept slipping off the table whenever she tried to set it down for even a moment.",
        "reference": "छोटे दीपक की रोशनी बमुश्किल इतनी थी कि उससे पढ़ा जा सके, और संपादिका की पांडुलिपि, जो अपनी पतली जिल्द के हिसाब से कहीं ज़्यादा भारी थी, हर बार जब वह उसे एक पल के लिए भी रखने की कोशिश करती तो मेज़ से फिसल जाती।",
        "challenge": "polysemy",
        "note": "'light' = brightness (रोशनी) AND 'heavier' (वज़नी, lit. weight not metaphorical 'heavy news'). 'slim binding' has 'slim' = thin (पतली); MT systems sometimes pick the metaphorical sense.",
    },
    {
        "source": "The court rejected the appeal on the ground that the appellant had failed to establish sufficient ground for review, even though the lawyer's office, located on the ground floor of the same building, had filed all the supporting documents on time.",
        "reference": "अदालत ने अपील को इस आधार पर अस्वीकार कर दिया कि अपीलकर्ता पुनर्विचार के लिए पर्याप्त कारण स्थापित करने में विफल रहा, हालाँकि वकील का कार्यालय, जो उसी इमारत की भूतल पर स्थित था, सभी सहायक दस्तावेज़ समय पर दाख़िल कर चुका था।",
        "challenge": "polysemy",
        "note": "'ground' three times: legal basis (आधार), legal cause/reason (कारण), physical floor (भूतल). All three Hindi terms are completely different.",
    },

    # ------------------------------------------------------------------
    # TERMINOLOGY (7) — legal / scientific / technical jargon.
    # ------------------------------------------------------------------
    {
        "source": "The plaintiff's counsel argued that the doctrine of promissory estoppel should bar the defendant from reneging on the verbal commitment that had induced his client to undertake significant capital expenditure.",
        "reference": "वादी के अधिवक्ता ने तर्क दिया कि वचन-विबंध के सिद्धांत के अनुसार प्रतिवादी को उस मौखिक प्रतिबद्धता से मुकरने की अनुमति नहीं दी जानी चाहिए जिसने उनके मुवक्किल को महत्वपूर्ण पूँजीगत व्यय करने के लिए प्रेरित किया था।",
        "challenge": "terminology",
        "note": "Legal terms: 'promissory estoppel' (वचन-विबंध), 'plaintiff's counsel' (वादी के अधिवक्ता), 'reneging' (मुकरना). MT often gives wrong legal register.",
    },
    {
        "source": "Mitochondrial DNA mutations accumulate at a roughly clock-like rate, allowing geneticists to estimate the time of divergence between maternal lineages by counting the number of substitutions that distinguish two contemporary samples.",
        "reference": "माइटोकॉन्ड्रियल डीएनए में उत्परिवर्तन लगभग एक घड़ी की तरह स्थिर दर से जमा होते हैं, जिससे आनुवंशिकीविद् दो समकालीन नमूनों को अलग करने वाले प्रतिस्थापनों की संख्या गिनकर मातृ-वंशों के बीच विचलन के समय का अनुमान लगा सकते हैं।",
        "challenge": "terminology",
        "note": "'mitochondrial DNA', 'mutations', 'maternal lineages', 'substitutions' — population-genetics jargon. Many systems calque or use loose generic terms.",
    },
    {
        "source": "The central bank's announcement that it would taper its quantitative easing programme over the next two quarters caused immediate volatility in emerging-market currencies and a sharp widening of sovereign credit spreads.",
        "reference": "केंद्रीय बैंक की इस घोषणा कि वह अगली दो तिमाहियों में अपने मात्रात्मक सहजता कार्यक्रम को क्रमिक रूप से कम करेगा, ने उभरते बाज़ारों की मुद्राओं में तत्काल अस्थिरता पैदा कर दी और संप्रभु ऋण-विस्तार में तेज़ बढ़ोतरी कर दी।",
        "challenge": "terminology",
        "note": "Macroeconomic jargon: 'taper QE' (मात्रात्मक सहजता क्रमिक रूप से कम), 'sovereign credit spreads' (संप्रभु ऋण-विस्तार). Frequently mistranslated.",
    },
    {
        "source": "Chronic inflammation of the synovial membrane, if left untreated for several years, can progressively erode the articular cartilage and eventually lead to joint deformity and severe loss of mobility.",
        "reference": "स्नेह-कला की दीर्घकालिक सूजन को यदि कई वर्षों तक अनुपचारित छोड़ दिया जाए, तो यह जोड़ों के उपास्थि को धीरे-धीरे नष्ट कर सकती है और अंततः जोड़ों की विकृति और गतिशीलता की गंभीर हानि का कारण बन सकती है।",
        "challenge": "terminology",
        "note": "Medical anatomy: 'synovial membrane' (स्नेह-कला), 'articular cartilage' (जोड़ों का उपास्थि). Calques are common errors.",
    },
    {
        "source": "Although the recursive descent parser handles most context-free grammar productions efficiently, it can enter exponential backtracking on certain ambiguous inputs unless the implementation includes memoization or backtracking limits.",
        "reference": "हालाँकि पुनरावर्ती-अवरोही पार्सर अधिकांश संदर्भ-स्वतंत्र व्याकरण नियमों को कुशलता से संभाल लेता है, यह कुछ अस्पष्ट इनपुट पर तब तक घातीय बैकट्रैकिंग में फँस सकता है जब तक कि कार्यान्वयन में मेमोइज़ेशन या बैकट्रैकिंग की सीमाएँ शामिल न हों।",
        "challenge": "terminology",
        "note": "CS jargon: 'recursive descent parser', 'context-free grammar', 'memoization', 'exponential backtracking'. Mostly transliterations; choosing which to translate vs preserve is the challenge.",
    },
    {
        "source": "The arbitral tribunal found that the respondent's invocation of force majeure was inadmissible because the alleged supervening event had been reasonably foreseeable at the time the contract was concluded.",
        "reference": "मध्यस्थ अधिकरण ने पाया कि प्रतिवादी द्वारा अप्रत्याशित परिस्थिति का सहारा लेना अस्वीकार्य था, क्योंकि कथित बाद में घटी घटना अनुबंध के समापन के समय यथोचित रूप से पूर्वानुमेय थी।",
        "challenge": "terminology",
        "note": "Arbitration vocabulary: 'arbitral tribunal' (मध्यस्थ अधिकरण), 'force majeure' (अप्रत्याशित परिस्थिति), 'supervening event' (बाद में घटी घटना), 'foreseeable' (पूर्वानुमेय).",
    },
    {
        "source": "Phylogenetic analysis based on whole-genome sequencing of the variant strain suggests that it diverged from its most recent common ancestor at least eighteen months before the first documented community transmission was reported in the region.",
        "reference": "इस वैरिएंट के पूर्ण-जीनोम अनुक्रमण पर आधारित जातिवृत्तीय विश्लेषण से पता चलता है कि यह अपने सबसे हाल के सामान्य पूर्वज से कम से कम अठारह महीने पहले अलग हुआ, इससे पहले कि क्षेत्र में सामुदायिक संचरण का पहला प्रलेखित मामला सामने आता।",
        "challenge": "terminology",
        "note": "Epidemiology + phylogenetics: 'phylogenetic', 'whole-genome sequencing', 'most recent common ancestor', 'community transmission'.",
    },

    # ------------------------------------------------------------------
    # LONG_COMPLEX (7) — long sentences with several clauses/referents.
    # ------------------------------------------------------------------
    {
        "source": "The committee, which had been deliberating for nearly six months on a question that most outside observers considered procedurally settled, finally issued a non-binding recommendation that the original decision be revisited under a different statutory framework, although it stopped short of suggesting which framework would actually be appropriate.",
        "reference": "समिति, जो लगभग छह महीनों से एक ऐसे प्रश्न पर विचार कर रही थी जिसे अधिकांश बाहरी पर्यवेक्षक प्रक्रियात्मक रूप से तय मान चुके थे, ने आख़िरकार एक ग़ैर-बाध्यकारी सिफ़ारिश जारी की कि मूल निर्णय की पुनः समीक्षा एक अलग वैधानिक ढाँचे के तहत की जाए, हालाँकि उसने यह बताने से परहेज़ किया कि वास्तव में कौन सा ढाँचा उपयुक्त होगा।",
        "challenge": "long_complex",
        "note": "Multiple nested clauses, formal register, hedged conclusion. MT often loses the 'stopped short of' nuance.",
    },
    {
        "source": "Despite repeated assurances from senior management that no employees would be affected by the restructuring, the announcement that arrived in everyone's inbox on Friday afternoon, just as most of the staff were preparing to leave for the weekend, listed nearly forty positions that would be eliminated by the end of the quarter.",
        "reference": "वरिष्ठ प्रबंधन के बार-बार के आश्वासनों के बावजूद कि पुनर्गठन से किसी कर्मचारी पर असर नहीं पड़ेगा, शुक्रवार दोपहर बाद, जब अधिकांश स्टाफ़ सप्ताहांत के लिए जाने की तैयारी कर रहा था, सबके इनबॉक्स में पहुँची घोषणा में लगभग चालीस ऐसे पदों की सूची थी जिन्हें इस तिमाही के अंत तक समाप्त कर दिया जाएगा।",
        "challenge": "long_complex",
        "note": "Long subordinate clauses; 'Despite... that... that...' nesting; many MT systems lose either the irony of timing or the contrast with the assurances.",
    },
    {
        "source": "What had begun as a polite disagreement between two department heads about the allocation of unused conference-room hours quickly escalated, over the course of three or four increasingly tense email exchanges, into a full-blown institutional dispute that eventually required mediation by the dean's office.",
        "reference": "जो दो विभागाध्यक्षों के बीच ख़ाली पड़े कॉन्फ़्रेंस-रूम के घंटों के आवंटन को लेकर एक शिष्ट असहमति के रूप में शुरू हुआ था, वह तीन-चार उत्तरोत्तर तनावपूर्ण ईमेल आदान-प्रदानों के दौरान तेज़ी से बढ़ता गया, और अंततः एक पूर्ण संस्थागत विवाद बन गया जिसमें डीन कार्यालय की मध्यस्थता आवश्यक हो गई।",
        "challenge": "long_complex",
        "note": "Cleft 'What had begun as X escalated into Y'; this construction frequently breaks Hindi MT into ungrammatical relative clauses.",
    },
    {
        "source": "The historian argued, in a paper that drew sharp criticism from several of her older colleagues but enthusiastic support from a younger generation of researchers, that the conventional periodisation of the late-colonial decades had obscured rather than illuminated the actual dynamics of political mobilisation in the region.",
        "reference": "इतिहासकार ने एक शोधपत्र में, जिसकी उनकी कुछ वरिष्ठ सहकर्मियों ने तीखी आलोचना की लेकिन शोधकर्ताओं की युवा पीढ़ी ने उत्साहपूर्वक समर्थन किया, यह तर्क दिया कि उत्तर-औपनिवेशिक दशकों के पारंपरिक कालविभाजन ने क्षेत्र में राजनीतिक लामबंदी की वास्तविक गतिकी को स्पष्ट करने के बजाय धुँधला कर दिया है।",
        "challenge": "long_complex",
        "note": "Embedded relative clause splits subject from main verb; academic register; 'rather than' contrast.",
    },
    {
        "source": "The treaty draft, which had been the subject of fourteen rounds of bilateral negotiation and was widely expected to be signed at the upcoming summit, contained provisions on water sharing, demilitarisation of the border zone, and trade in agricultural commodities that several lawmakers in both countries privately considered unenforceable.",
        "reference": "संधि का मसौदा, जो द्विपक्षीय वार्ता के चौदह दौरों का विषय रहा था और जिस पर आगामी शिखर सम्मेलन में हस्ताक्षर होने की व्यापक उम्मीद थी, उसमें जल-बँटवारे, सीमा क्षेत्र के निःसैन्यीकरण, और कृषि उत्पादों के व्यापार से जुड़े ऐसे प्रावधान थे जिन्हें दोनों देशों के कई सांसद निजी तौर पर अव्यावहारिक मानते थे।",
        "challenge": "long_complex",
        "note": "Three-item enumeration nested inside a long subject + relative clause. Reference distributes the list cleanly without losing the modifier scope.",
    },
    {
        "source": "Although the early returns from the suburban districts seemed to favour the incumbent by a comfortable margin, the late-night results from the urban precincts, where turnout had been exceptionally high among first-time voters, completely reversed the picture and forced the broadcasters to retract their initial projections.",
        "reference": "हालाँकि उपनगरीय ज़िलों से शुरुआती परिणाम मौजूदा प्रत्याशी के पक्ष में आरामदायक बढ़त दिखा रहे थे, देर रात शहरी मतदान केंद्रों से आए परिणामों ने, जहाँ पहली बार मतदान करने वालों में मतदान असाधारण रूप से अधिक रहा, पूरी तस्वीर को पलट दिया और प्रसारकों को अपने शुरुआती अनुमानों को वापस लेने पर मजबूर कर दिया।",
        "challenge": "long_complex",
        "note": "'Although ... reversed' over a long span. Multiple commas, embedded 'where' clause. Easy for MT to drop the 'forced X to Y' result clause.",
    },
    {
        "source": "The neuroscientist, drawing on data from over a decade of longitudinal studies that had tracked the same cohort of participants from early adolescence into their mid-thirties, presented evidence suggesting that certain cognitive patterns observed in late teens could meaningfully predict outcomes in entirely unrelated domains decades later.",
        "reference": "तंत्रिका वैज्ञानिक ने, एक दशक से अधिक के अनुदैर्ध्य अध्ययनों के आँकड़ों के आधार पर, जिनमें प्रतिभागियों के एक ही समूह को प्रारंभिक किशोरावस्था से लेकर उनके पैंतीस वर्ष की आयु तक ट्रैक किया गया था, ऐसे साक्ष्य प्रस्तुत किए जिनसे यह संकेत मिलता है कि किशोरावस्था के अंत में देखे गए कुछ संज्ञानात्मक प्रतिमान दशकों बाद बिल्कुल असंबंधित क्षेत्रों के परिणामों का सार्थक पूर्वानुमान कर सकते हैं।",
        "challenge": "long_complex",
        "note": "Subject-verb separation by long appositive; technical content ('longitudinal', 'cohort'); 'meaningfully predict' is a hedge that's easy to lose.",
    },

    # ------------------------------------------------------------------
    # CULTURAL (5) — items needing transcreation, not translation.
    # ------------------------------------------------------------------
    {
        "source": "The wedding planner had to navigate a delicate negotiation between the bride's family, who insisted on a traditional seven-course banquet, and the groom's relatives, who would not attend any function where alcohol was served before the religious ceremony was completed.",
        "reference": "विवाह योजनाकार को दुल्हन के परिवार, जो पारंपरिक सात-व्यंजन भोज पर अड़ा हुआ था, और दूल्हे के रिश्तेदारों के बीच एक नाज़ुक बातचीत संभालनी पड़ी, जो ऐसे किसी भी समारोह में शामिल नहीं होंगे जहाँ धार्मिक रस्म पूरी होने से पहले शराब परोसी गई हो।",
        "challenge": "cultural",
        "note": "Wedding etiquette negotiation; mixed traditional/modern setting. 'function' in Indian English ≠ बैठक/समारोह default — needs the right one.",
    },
    {
        "source": "Although the new regulations on street food vendors were ostensibly designed to improve hygiene and reduce traffic congestion, most observers in the older neighbourhoods saw them as part of a broader push to gentrify the historic markets and displace small family-run stalls that had operated in the same locations for generations.",
        "reference": "हालाँकि सड़क-खाद्य विक्रेताओं पर लागू नए नियम दिखावे के तौर पर स्वच्छता बढ़ाने और यातायात की भीड़ कम करने के लिए बनाए गए थे, पुराने इलाक़ों के अधिकांश पर्यवेक्षकों ने इन्हें ऐतिहासिक बाज़ारों के अभिजात्यीकरण और उन छोटी पारिवारिक दुकानों को विस्थापित करने के व्यापक प्रयास का हिस्सा माना, जो पीढ़ियों से उन्हीं स्थानों पर चल रही थीं।",
        "challenge": "cultural",
        "note": "'gentrify' (अभिजात्यीकरण — neologism in Hindi), 'street food vendors', 'family-run stalls' — South Asian urban-policy register.",
    },
    {
        "source": "Every year on the eve of the harvest festival, the elders of the village would gather under the same banyan tree where, according to local memory, the first dispute over the irrigation channels had been settled more than two centuries ago without any written record being kept of the agreement.",
        "reference": "हर साल फ़सल के त्योहार की पूर्व-संध्या पर, गाँव के बुज़ुर्ग उसी बरगद के पेड़ के नीचे इकट्ठा होते थे जहाँ, स्थानीय स्मृति के अनुसार, सिंचाई नालियों को लेकर पहला विवाद दो शताब्दी से भी पहले बिना किसी लिखित दस्तावेज़ के सुलझाया गया था।",
        "challenge": "cultural",
        "note": "'banyan tree' (बरगद), 'harvest festival' (deliberately generic to test the system's choice of equivalent — फ़सल का त्योहार works), 'local memory' as oral tradition.",
    },
    {
        "source": "When her uncle finally retired from the railways after thirty-seven years of service, the family threw a quiet gathering at home rather than the elaborate function that his colleagues had been planning, because he had always disliked being the centre of attention and would have refused to attend his own farewell party if it had been any larger.",
        "reference": "जब उसके चाचा अंततः सैंतीस साल की सेवा के बाद रेलवे से सेवानिवृत्त हुए, तो परिवार ने घर पर एक छोटा-सा आयोजन रखा, न कि वह भव्य समारोह जिसकी उनके सहकर्मी योजना बना रहे थे, क्योंकि उन्हें हमेशा से ध्यान का केंद्र बनना नापसंद था और अगर वह इससे बड़ा होता तो वह अपनी ही विदाई पार्टी में जाने से इनकार कर देते।",
        "challenge": "cultural",
        "note": "Indian-family register; 'function' = समारोह in this register; counterfactual conditional ('would have refused') in Hindi past subjunctive.",
    },
    {
        "source": "The young teacher had been warned by her colleagues that the parents of certain students would never accept the recommendation that their child repeat a grade, no matter how clearly the academic evidence pointed in that direction, but she still believed that an honest conversation was preferable to passing the problem on to the next year's teacher.",
        "reference": "युवा शिक्षिका को उसके सहकर्मियों ने पहले ही चेतावनी दे दी थी कि कुछ छात्रों के माता-पिता इस सिफ़ारिश को कभी स्वीकार नहीं करेंगे कि उनका बच्चा वह कक्षा दोबारा पढ़े, चाहे शैक्षणिक साक्ष्य कितनी ही स्पष्टता से उस ओर इशारा कर रहे हों, फिर भी उसे लगता था कि एक ईमानदार बातचीत समस्या को अगले साल की शिक्षिका पर डाल देने से बेहतर है।",
        "challenge": "cultural",
        "note": "Indian schooling 'repeat a grade' (कक्षा दोबारा पढ़ना), parent-pressure context. Female narrator + female colleague needs consistent feminine agreement.",
    },
]

assert len(CURATED_ITEMS) == 50, f"Expected 50 items, got {len(CURATED_ITEMS)}"


# ---------------------------------------------------------------------------
# Translation prompt + driver
# ---------------------------------------------------------------------------
TRANSLATE_SYSTEM = (
    "You are a professional English-to-Hindi translator. Translate the "
    "given English sentence into natural, fluent Hindi (Devanagari script). "
    "Preserve all proper nouns, numbers, and dates. Output ONLY the Hindi "
    "translation, with no preamble, no explanation, no quotation marks, "
    "and no English text."
)


def _translate_with(model_cfg: dict, items: list[dict], label: str) -> list[str]:
    """Run all items through the given model and return Hindi outputs."""
    print(f"Generating {label} translations via {model_cfg['model']}...")
    client = LLMClient(**model_cfg)
    out = []
    for i, it in enumerate(items, 1):
        text = client.complete(it["source"], system=TRANSLATE_SYSTEM).strip()
        text = _strip_translation(text)
        out.append(text)
        if i % 10 == 0:
            print(f"  [{label}] {i}/{len(items)}")
    return out


def _strip_translation(text: str) -> str:
    """Strip common preambles and surrounding quotes/markers."""
    # Drop preambles like 'Hindi translation:' or 'Here is the translation:'
    text = re.sub(r"^[^\n]*?[:：]\s*", "", text, count=1) if "\n" not in text[:80] else text
    # If multi-line, take the last non-empty line (some reasoning models
    # emit the rationale before the final answer).
    if "\n" in text:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if lines:
            text = lines[-1]
    text = text.strip().strip("\"'""''`")
    return text


# ---------------------------------------------------------------------------
# Lightweight tagging (used for stratified analyses)
# ---------------------------------------------------------------------------
NUM_RE = re.compile(r"\d")
NEG_RE = re.compile(r"\b(not|never|no|none|n't|cannot|won't|isn't|aren't|"
                    r"didn't|wasn't|weren't|haven't|hasn't|hadn't|wouldn't|"
                    r"shouldn't|couldn't|don't|doesn't|hardly|few|rarely)\b",
                    re.I)
NE_RE = re.compile(r"(?<!^)\b[A-Z][a-zA-Z]{2,}(?:\s+[A-Z][a-zA-Z]+)*")


def tag(src: str) -> list[str]:
    tags = []
    n_tokens = len(src.split())
    if n_tokens <= 10:
        tags.append("short")
    elif n_tokens <= 25:
        tags.append("medium")
    else:
        tags.append("long")
    if NUM_RE.search(src):
        tags.append("number")
    if NEG_RE.search(src):
        tags.append("negation")
    if NE_RE.search(src):
        tags.append("named_entity")
    return tags


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if OUT_PATH.exists():
        print(f"{OUT_PATH} already exists. Delete it to rebuild.")
        return

    items = []
    for i, it in enumerate(CURATED_ITEMS, 1):
        items.append({
            "id":         i,
            "source":     it["source"],
            "reference":  it["reference"],
            "challenge":  it["challenge"],
            "note":       it["note"],
        })

    sys_a = _translate_with(config.SYSTEM_A_MODEL, items, "System A")
    sys_b = _translate_with(config.SYSTEM_B_MODEL, items, "System B")

    for it, a, b in zip(items, sys_a, sys_b):
        it["system_A"] = a
        it["system_B"] = b
        it["tags"] = tag(it["source"])

    # Aggregate counts for the report.
    challenge_counts: dict[str, int] = {}
    for it in items:
        challenge_counts[it["challenge"]] = challenge_counts.get(
            it["challenge"], 0) + 1

    payload = {
        "_meta": {
            "language_pair": f"{config.SRC_LANG}-{config.TGT_LANG}",
            "n_items": len(items),
            "source_corpus": ("CURATED_HARD_50: hand-written set of 50 long, "
                              "challenging English sentences with hand-written "
                              "Hindi reference translations. Targets known MT "
                              "failure modes (idiom, ambiguity, scope, "
                              "honorific, polysemy, terminology, "
                              "long_complex, cultural)."),
            "challenge_counts": challenge_counts,
            "tag_counts": {t: sum(t in it["tags"] for it in items)
                           for t in ["short", "medium", "long",
                                     "number", "negation", "named_entity"]},
            "system_A": {
                "description": (f"Llama 3.3 70B Versatile "
                                f"({config.SYSTEM_A_MODEL['model']}, T=0). "
                                f"Open-weight dense LLM from Meta's Llama "
                                f"family; ~70B parameters. Called via Groq's "
                                f"free tier."),
                "provider": config.SYSTEM_A_MODEL["provider"],
                "model": config.SYSTEM_A_MODEL["model"],
                "family": "meta-llama",
                "parameters": "70B (dense)",
            },
            "system_B": {
                "description": (f"GPT-OSS 120B "
                                f"({config.SYSTEM_B_MODEL['model']}, T=0). "
                                f"Open-weight Mixture-of-Experts LLM from "
                                f"OpenAI's open-weight release; ~120B total. "
                                f"Called via OpenRouter free tier."),
                "provider": config.SYSTEM_B_MODEL["provider"],
                "model": config.SYSTEM_B_MODEL["model"],
                "family": "openai-gpt-oss",
                "parameters": "120B (MoE)",
            },
        },
        "items": items,
    }

    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"Wrote {OUT_PATH}: {len(items)} items.")
    print(f"Challenge distribution: {challenge_counts}")


if __name__ == "__main__":
    main()
