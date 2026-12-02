import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GLOSSARY_PATH = PROJECT_ROOT / "translation" / "glossaries" / "hospitality_en_hi.json"

entries = [
  {
    "english": "Front Desk",
    "hindi": "फ्रंट डेस्क",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Primary hotel reception counter; avoid literal translation 'सामने की मेज'"
  },
  {
    "english": "Front Desks",
    "hindi": "फ्रंट डेस्क",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of Front Desk"
  },
  {
    "english": "Front Office",
    "hindi": "फ्रंट ऑफिस",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Hotel front office department; avoid 'सामने का कार्यालय' or 'श्रेणी'"
  },
  {
    "english": "Front Offices",
    "hindi": "फ्रंट ऑफिस",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of Front Office"
  },
  {
    "english": "in-house guest",
    "hindi": "होटल में ठहरा हुआ अतिथि",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Guest currently staying in hotel; avoid 'घर में रहने वाला अतिथि'"
  },
  {
    "english": "in-house guests",
    "hindi": "होटल में ठहरे हुए अतिथि",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of in-house guest"
  },
  {
    "english": "house telephone",
    "hindi": "हाउस फ़ोन",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Internal hotel lobby phone (होटल का आंतरिक फ़ोन); avoid 'घर का टेलीफोन'"
  },
  {
    "english": "house telephones",
    "hindi": "हाउस फ़ोन",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of house telephone (होटल के आंतरिक फ़ोन)"
  },
  {
    "english": "pigeon hole",
    "hindi": "पिजन होल",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Mail and key compartment (रैक का खाना); avoid 'कबूतर का छेद'"
  },
  {
    "english": "pigeon holes",
    "hindi": "पिजन होल",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of pigeon hole (रैक के खाने)"
  },
  {
    "english": "pigeonhole",
    "hindi": "पिजन होल",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Single-word spelling variant (रैक का खाना)"
  },
  {
    "english": "pigeonholes",
    "hindi": "पिजन होल",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural single-word spelling variant (रैक के खाने)"
  },
  {
    "english": "doorknob",
    "hindi": "दरवाज़े का हैंडल",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Room door handle/lock; avoid 'दरवाजे की नोक'"
  },
  {
    "english": "doorknobs",
    "hindi": "दरवाज़े के हैंडल",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of doorknob"
  },
  {
    "english": "door knob",
    "hindi": "दरवाज़े का हैंडल",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Spaced spelling variant of doorknob"
  },
  {
    "english": "door knobs",
    "hindi": "दरवाज़े के हैंडल",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural spaced spelling variant of doorknob"
  },
  {
    "english": "message light",
    "hindi": "मैसेज लाइट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Room telephone message indicator lamp; avoid 'संदेश प्रकाश'"
  },
  {
    "english": "message lights",
    "hindi": "मैसेज लाइटें",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of message light"
  },
  {
    "english": "telephone operator",
    "hindi": "टेलीफ़ोन ऑपरेटर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Front office PBX operator; avoid 'संचालक'"
  },
  {
    "english": "telephone operators",
    "hindi": "टेलीफ़ोन ऑपरेटर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of telephone operator"
  },
  {
    "english": "Mail and Key Rack",
    "hindi": "मेल और चाबी रैक",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Counter rack for keys and mail; avoid 'मेल और की रैक'"
  },
  {
    "english": "Mail and Key Racks",
    "hindi": "मेल और चाबी रैक",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of Mail and Key Rack"
  },
  {
    "english": "Message Desk",
    "hindi": "मैसेज डेस्क",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Front desk section handling messages; avoid 'संदेश डेस्क'"
  },
  {
    "english": "Information Desk",
    "hindi": "इंफ़ॉर्मेशन डेस्क",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Counter providing guest guidance; avoid 'सूचना डेस्क'"
  },
  {
    "english": "Occupancy",
    "hindi": "कक्ष अधिभोग",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Hotel room occupancy rate; avoid 'कब्जा / कब्ज़ा'"
  },
  {
    "english": "Occupancies",
    "hindi": "कक्ष अधिभोग",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of occupancy"
  },
  {
    "english": "occupancy percentage",
    "hindi": "कक्ष अधिभोग प्रतिशत",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Room occupancy ratio; avoid 'कब्जा प्रतिशत'"
  },
  {
    "english": "occupancy percentages",
    "hindi": "कक्ष अधिभोग प्रतिशत",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of occupancy percentage"
  },
  {
    "english": "double occupancy",
    "hindi": "डबल ऑक्यूपेंसी",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Room occupied by two persons (दोहरा कक्ष अधिभोग)"
  },
  {
    "english": "double occupancies",
    "hindi": "डबल ऑक्यूपेंसी",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of double occupancy"
  },
  {
    "english": "Yield",
    "hindi": "यील्ड",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Hotel revenue yield management (राजस्व प्राप्ति); avoid 'उपज' (crop yield)"
  },
  {
    "english": "Yields",
    "hindi": "यील्ड",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of yield (राजस्व प्राप्ति)"
  },
  {
    "english": "yield management",
    "hindi": "यील्ड प्रबंधन",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Revenue yield optimization strategy (राजस्व अनुकूलन)"
  },
  {
    "english": "House count",
    "hindi": "हाउस काउंट",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Total guest/room census (होटल में अतिथि कक्षों की गणना); avoid 'घर की गिनती'"
  },
  {
    "english": "House counts",
    "hindi": "हाउस काउंट",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of house count"
  },
  {
    "english": "Unitext",
    "hindi": "यूनिटेक्स्ट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Textbook series brand name; avoid 'एकवचन' (grammatical singular)"
  },
  {
    "english": "physical business",
    "hindi": "प्रत्यक्ष (स्थल-आधारित) व्यवसाय",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Brick-and-mortar hospitality business; avoid 'भौतिक व्यवसाय'"
  },
  {
    "english": "physical businesses",
    "hindi": "प्रत्यक्ष (स्थल-आधारित) व्यवसाय",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of physical business"
  },
  {
    "english": "five-star",
    "hindi": "फ़ाइव-स्टार",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Luxury hotel rating tier"
  },
  {
    "english": "check-in",
    "hindi": "चेक-इन",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Hotel arrival procedure"
  },
  {
    "english": "check-ins",
    "hindi": "चेक-इन",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of check-in"
  },
  {
    "english": "early check-in",
    "hindi": "अर्ली चेक-इन",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Check-in before standard check-in hour"
  },
  {
    "english": "early check-ins",
    "hindi": "अर्ली चेक-इन",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of early check-in"
  },
  {
    "english": "check-out",
    "hindi": "चेक-आउट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Hotel departure and bill settlement"
  },
  {
    "english": "check-outs",
    "hindi": "चेक-आउट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of check-out"
  },
  {
    "english": "late check-out",
    "hindi": "लेट चेक-आउट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Departure after standard check-out hour"
  },
  {
    "english": "late check-outs",
    "hindi": "लेट चेक-आउट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of late check-out"
  },
  {
    "english": "complimentary",
    "hindi": "कॉम्प्लिमेंट्री",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Provided without charge (निःशुल्क सेवा या वस्तु)"
  },
  {
    "english": "tariff",
    "hindi": "टैरिफ़",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Published schedule of hotel room charges (कक्ष दर सूची)"
  },
  {
    "english": "tariffs",
    "hindi": "टैरिफ़",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of tariff"
  },
  {
    "english": "room rate",
    "hindi": "रूम रेट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Price charged for a hotel room per night (कक्ष दर)"
  },
  {
    "english": "room rates",
    "hindi": "रूम रेट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of room rate"
  },
  {
    "english": "reservation",
    "hindi": "आरक्षण",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Advance booking of accommodation"
  },
  {
    "english": "reservations",
    "hindi": "आरक्षण",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of reservation"
  },
  {
    "english": "group reservation",
    "hindi": "ग्रुप रिजर्वेशन",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Advance booking for groups / conferences"
  },
  {
    "english": "group reservations",
    "hindi": "ग्रुप रिजर्वेशन",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of group reservation"
  },
  {
    "english": "advance deposit",
    "hindi": "एडवांस डिपॉजिट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Advance payment securing a reservation (अग्रिम जमा राशि)"
  },
  {
    "english": "advance deposits",
    "hindi": "एडवांस डिपॉजिट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of advance deposit"
  },
  {
    "english": "registration",
    "hindi": "पंजीकरण",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Formal check-in documentation process"
  },
  {
    "english": "registrations",
    "hindi": "पंजीकरण",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of registration"
  },
  {
    "english": "registration form",
    "hindi": "पंजीकरण प्रपत्र",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Guest registration document / card"
  },
  {
    "english": "registration forms",
    "hindi": "पंजीकरण प्रपत्र",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of registration form"
  },
  {
    "english": "VIP",
    "hindi": "वीआईपी",
    "mode": "transliterate",
    "case_sensitive": True,
    "note": "Very Important Person (विशिष्ट अतिथि)"
  },
  {
    "english": "VIPs",
    "hindi": "वीआईपी",
    "mode": "transliterate",
    "case_sensitive": True,
    "note": "Plural of VIP"
  },
  {
    "english": "bell desk",
    "hindi": "बेल डेस्क",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Station in hotel lobby for bell captain and luggage attendants"
  },
  {
    "english": "bell desks",
    "hindi": "बेल डेस्क",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of bell desk"
  },
  {
    "english": "lobby",
    "hindi": "लॉबी",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Hotel entrance hall or foyer"
  },
  {
    "english": "lobbies",
    "hindi": "लॉबी",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of lobby"
  },
  {
    "english": "reception",
    "hindi": "रिसेप्शन",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Front desk reception area"
  },
  {
    "english": "receptions",
    "hindi": "रिसेप्शन",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of reception"
  },
  {
    "english": "departure list",
    "hindi": "डिपार्चर लिस्ट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "List of all guests scheduled to check out on a given day"
  },
  {
    "english": "departure lists",
    "hindi": "डिपार्चर लिस्ट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of departure list"
  },
  {
    "english": "walk-in",
    "hindi": "वॉक-इन",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Guest arriving without advance booking"
  },
  {
    "english": "walk-ins",
    "hindi": "वॉक-इन",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of walk-in"
  },
  {
    "english": "walk-in guest",
    "hindi": "वॉक-इन अतिथि",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Unannounced arriving guest"
  },
  {
    "english": "walk-in guests",
    "hindi": "वॉक-इन अतिथि",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of walk-in guest"
  },
  {
    "english": "no-show",
    "hindi": "नो-शो",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Reserved guest who fails to arrive"
  },
  {
    "english": "no-shows",
    "hindi": "नो-शो",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of no-show"
  },
  {
    "english": "overbooking",
    "hindi": "ओवरबुकिंग",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Accepting reservations beyond physical room capacity"
  },
  {
    "english": "bell captain",
    "hindi": "बेल कैप्टन",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Uniformed bell desk supervisor; avoid 'घंटी कप्तान'"
  },
  {
    "english": "bell captains",
    "hindi": "बेल कैप्टन",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of bell captain"
  },
  {
    "english": "Senior Bell Captain",
    "hindi": "सीनियर बेल कैप्टन",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Head of bell desk department"
  },
  {
    "english": "bell boy",
    "hindi": "बेल बॉय",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Luggage attendant; avoid 'घंटी लड़का'"
  },
  {
    "english": "bell boys",
    "hindi": "बेल बॉय",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of bell boy"
  },
  {
    "english": "bellboy",
    "hindi": "बेल बॉय",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Compound spelling variant of bell boy"
  },
  {
    "english": "bellboys",
    "hindi": "बेल बॉय",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural compound spelling variant of bellboy"
  },
  {
    "english": "page boy",
    "hindi": "पेज बॉय",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Guest paging attendant"
  },
  {
    "english": "page boys",
    "hindi": "पेज बॉय",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of page boy"
  },
  {
    "english": "luggage boy",
    "hindi": "लगेज बॉय",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Luggage porter attendant"
  },
  {
    "english": "luggage boys",
    "hindi": "लगेज बॉय",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of luggage boy"
  },
  {
    "english": "door attendant",
    "hindi": "डोर अटेंडेंट",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Entrance greeter and vehicle attendant (द्वारपाल)"
  },
  {
    "english": "door attendants",
    "hindi": "डोर अटेंडेंट",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of door attendant"
  },
  {
    "english": "doorman",
    "hindi": "डोरमैन",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Hotel portal greeter (द्वारपाल)"
  },
  {
    "english": "doormen",
    "hindi": "डोरमैन",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of doorman"
  },
  {
    "english": "business centre associate",
    "hindi": "बिजनेस सेंटर एसोसिएट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Business equipment and secretarial support staff"
  },
  {
    "english": "business center associate",
    "hindi": "बिजनेस सेंटर एसोसिएट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "US spelling variant of business centre associate"
  },
  {
    "english": "business centre",
    "hindi": "बिजनेस सेंटर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Hotel guest office facility"
  },
  {
    "english": "business center",
    "hindi": "बिजनेस सेंटर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "US spelling variant of business centre"
  },
  {
    "english": "concierge",
    "hindi": "कंसीयर्ज",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Specialized guest concierge service"
  },
  {
    "english": "concierges",
    "hindi": "कंसीयर्ज",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of concierge"
  },
  {
    "english": "night auditor",
    "hindi": "नाइट ऑडिटर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Overnight accounting reconciliation officer; avoid 'रात का परीक्षक'"
  },
  {
    "english": "night auditors",
    "hindi": "नाइट ऑडिटर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of night auditor"
  },
  {
    "english": "night audit",
    "hindi": "नाइट ऑडिट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Daily financial close and reconciliation process"
  },
  {
    "english": "night porter",
    "hindi": "नाइट पोर्टर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Overnight porter for security, luggage, and cleaning"
  },
  {
    "english": "night porters",
    "hindi": "नाइट पोर्टर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of night porter"
  },
  {
    "english": "porter",
    "hindi": "पोर्टर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Luggage and guest service handler"
  },
  {
    "english": "porters",
    "hindi": "पोर्टर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of porter"
  },
  {
    "english": "folio",
    "hindi": "फ़ोलियो",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Statement of guest charges and credits"
  },
  {
    "english": "folios",
    "hindi": "फ़ोलियो",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of folio"
  },
  {
    "english": "guest folio",
    "hindi": "गेस्ट फ़ोलियो",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Individual guest ledger card/folio"
  },
  {
    "english": "guest folios",
    "hindi": "गेस्ट फ़ोलियो",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of guest folio"
  },
  {
    "english": "master account",
    "hindi": "मास्टर खाता",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Consolidated corporate or group billing account"
  },
  {
    "english": "master accounts",
    "hindi": "मास्टर खाते",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of master account"
  },
  {
    "english": "rack rate",
    "hindi": "रैक रेट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Standard undiscounted retail room rate"
  },
  {
    "english": "rack rates",
    "hindi": "रैक रेट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of rack rate"
  },
  {
    "english": "room status",
    "hindi": "रूम स्टेटस",
    "mode": "translate",
    "case_sensitive": False,
    "note": "State of hotel room occupancy and readiness (कक्ष स्थिति)"
  },
  {
    "english": "room statuses",
    "hindi": "रूम स्टेटस",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of room status"
  },
  {
    "english": "lobby manager",
    "hindi": "लॉबी मैनेजर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Manager in charge of lobby operations and guest services"
  },
  {
    "english": "lobby managers",
    "hindi": "लॉबी मैनेजर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of lobby manager"
  },
  {
    "english": "Guest Relation Officer",
    "hindi": "गेस्ट रिलेशन ऑफिसर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "GRO - Executive overseeing guest satisfaction and VIP care"
  },
  {
    "english": "Guest Relations Officer",
    "hindi": "गेस्ट रिलेशन ऑफिसर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Variant title for Guest Relation Officer"
  },
  {
    "english": "GRO",
    "hindi": "GRO",
    "mode": "transliterate",
    "case_sensitive": True,
    "note": "Acronym for Guest Relation Officer"
  },
  {
    "english": "Guest Service Associate",
    "hindi": "गेस्ट सर्विस एसोसिएट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "GSA - Front desk customer service representative"
  },
  {
    "english": "Guest Services Associate",
    "hindi": "गेस्ट सर्विस एसोसिएट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Variant title for Guest Service Associate"
  },
  {
    "english": "GSA",
    "hindi": "GSA",
    "mode": "transliterate",
    "case_sensitive": True,
    "note": "Acronym for Guest Service Associate"
  },
  {
    "english": "Front Office Manager",
    "hindi": "फ्रंट ऑफिस मैनेजर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "FOM - Head of front office operations"
  },
  {
    "english": "FOM",
    "hindi": "FOM",
    "mode": "transliterate",
    "case_sensitive": True,
    "note": "Acronym for Front Office Manager"
  },
  {
    "english": "Assistant Front Office Manager",
    "hindi": "असिस्टेंट फ्रंट ऑफिस मैनेजर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "AFOM - Deputy head of front office department"
  },
  {
    "english": "AFOM",
    "hindi": "AFOM",
    "mode": "transliterate",
    "case_sensitive": True,
    "note": "Acronym for Assistant Front Office Manager"
  },
  {
    "english": "General Manager",
    "hindi": "जनरल मैनेजर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "GM - Overall hotel executive director"
  },
  {
    "english": "GM",
    "hindi": "GM",
    "mode": "transliterate",
    "case_sensitive": True,
    "note": "Acronym for General Manager"
  },
  {
    "english": "Duty Manager",
    "hindi": "ड्यूटी मैनेजर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Operational shift manager"
  },
  {
    "english": "Room Division Manager",
    "hindi": "रूम्स डिवीजन मैनेजर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "RDM - Head of rooms division"
  },
  {
    "english": "Rooms Division Manager",
    "hindi": "रूम्स डिवीजन मैनेजर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural variant of Room Division Manager"
  },
  {
    "english": "RDM",
    "hindi": "RDM",
    "mode": "transliterate",
    "case_sensitive": True,
    "note": "Acronym for Room Division Manager"
  },
  {
    "english": "Room Service",
    "hindi": "रूम सर्विस",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "In-room food and beverage delivery department"
  },
  {
    "english": "Food and Beverage",
    "hindi": "फ़ूड एंड बेवरेज",
    "mode": "translate",
    "case_sensitive": False,
    "note": "F&B hotel department (खाद्य एवं पेय)"
  },
  {
    "english": "F&B",
    "hindi": "F&B",
    "mode": "transliterate",
    "case_sensitive": True,
    "note": "Standard abbreviation for Food and Beverage"
  },
  {
    "english": "Housekeeping",
    "hindi": "हाउसकीपिंग",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Hotel accommodation cleaning and upkeep; avoid 'आवास'"
  },
  {
    "english": "Executive Housekeeper",
    "hindi": "एग्जीक्यूटिव हाउसकीपर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Head of housekeeping department; avoid 'कार्यकारी आवास'"
  },
  {
    "english": "Executive Housekeeping",
    "hindi": "एग्जीक्यूटिव हाउसकीपिंग",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Executive management of housekeeping; avoid 'कार्यकारी आवास'"
  },
  {
    "english": "safe deposit box",
    "hindi": "सेफ़ डिपॉजिट बॉक्स",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Secure guest storage vault box"
  },
  {
    "english": "safe deposit boxes",
    "hindi": "सेफ़ डिपॉजिट बॉक्स",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of safe deposit box"
  },
  {
    "english": "safe deposit locker",
    "hindi": "सेफ़ डिपॉजिट लॉकर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Front office safe deposit locker"
  },
  {
    "english": "safe deposit lockers",
    "hindi": "सेफ़ डिपॉजिट लॉकर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of safe deposit locker"
  },
  {
    "english": "errand card",
    "hindi": "एरैंड कार्ड",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Bellboy tracking errand card"
  },
  {
    "english": "errand cards",
    "hindi": "एरैंड कार्ड",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of errand card"
  },
  {
    "english": "departure errand card",
    "hindi": "डिपार्चर एरैंड कार्ड",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Check-out luggage tracking card"
  },
  {
    "english": "departure errand cards",
    "hindi": "डिपार्चर एरैंड कार्ड",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of departure errand card"
  },
  {
    "english": "Whitney slips",
    "hindi": "व्हिटनी स्लिप्स",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Standard Whitney reservation carrier slips"
  },
  {
    "english": "Whitney slip",
    "hindi": "व्हिटनी स्लिप",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Singular of Whitney slips"
  },
  {
    "english": "Mail Forwarding Card",
    "hindi": "मेल फ़ॉरवर्डिंग कार्ड",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Guest mail forwarding request form"
  },
  {
    "english": "Mail Forwarding Cards",
    "hindi": "मेल फ़ॉरवर्डिंग कार्ड",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of Mail Forwarding Card"
  },
  {
    "english": "Location Form",
    "hindi": "लोकेशन फ़ॉर्म",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Temporary guest contact locator form"
  },
  {
    "english": "Location Forms",
    "hindi": "लोकेशन फ़ॉर्म",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of Location Form"
  },
  {
    "english": "pass-on log",
    "hindi": "पास-ऑन लॉग",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Inter-shift handover notebook"
  },
  {
    "english": "Property Management System",
    "hindi": "प्रॉपर्टी मैनेजमेंट सिस्टम",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "PMS - Core hotel property management software"
  },
  {
    "english": "PMS",
    "hindi": "PMS",
    "mode": "transliterate",
    "case_sensitive": True,
    "note": "Acronym for Property Management System"
  },
  {
    "english": "Central Reservation System",
    "hindi": "सेंट्रल रिजर्वेशन सिस्टम",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "CRS - Chain-wide central reservation network"
  },
  {
    "english": "CRS",
    "hindi": "CRS",
    "mode": "transliterate",
    "case_sensitive": True,
    "note": "Acronym for Central Reservation System"
  },
  {
    "english": "Average Daily Rate",
    "hindi": "एवरेज डेली रेट",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "ADR - Hospitality financial KPI metric"
  },
  {
    "english": "ADR",
    "hindi": "ADR",
    "mode": "transliterate",
    "case_sensitive": True,
    "note": "Acronym for Average Daily Rate"
  },
  {
    "english": "Revenue Per Available Room",
    "hindi": "रेवेन्यू पर अवेलेबल रूम",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "RevPAR - Key hotel operational metric"
  },
  {
    "english": "RevPAR",
    "hindi": "RevPAR",
    "mode": "transliterate",
    "case_sensitive": True,
    "note": "Acronym for Revenue Per Available Room"
  },
  {
    "english": "scanty baggage",
    "hindi": "स्कैंटी बैगेज",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Guest arriving with very little luggage (न्यूनतम सामान)"
  },
  {
    "english": "skipper",
    "hindi": "स्किपर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Guest departing without settling folio (बिना बिल भुगतान किए जाने वाला)"
  },
  {
    "english": "skippers",
    "hindi": "स्किपर",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of skipper"
  },
  {
    "english": "sleeper",
    "hindi": "स्लीपर रूम",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Room discrepancy: recorded as occupied in system but physically vacant"
  },
  {
    "english": "sleepers",
    "hindi": "स्लीपर रूम",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of sleeper"
  },
  {
    "english": "upselling",
    "hindi": "अपसेलिंग",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Reception technique to sell higher room category (उच्च श्रेणी कक्ष/सेवा की बिक्री)"
  },
  {
    "english": "room rack",
    "hindi": "रूम रैक",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Visual room status indicator rack"
  },
  {
    "english": "information rack",
    "hindi": "इन्फ़ॉर्मेशन रैक",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Alphabetical guest name index rack"
  },
  {
    "english": "key rack",
    "hindi": "चाबी रैक",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Guest room key storage unit"
  },
  {
    "english": "airport representative",
    "hindi": "एयरपोर्ट रिप्रेजेंटेटिव",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Hospitality airport liaison staff (हवाई अड्डा प्रतिनिधि)"
  },
  {
    "english": "airport representatives",
    "hindi": "एयरपोर्ट रिप्रेजेंटेटिव",
    "mode": "transliterate",
    "case_sensitive": False,
    "note": "Plural of airport representative"
  },
  {
    "english": "uniformed services",
    "hindi": "वर्दीधारी सेवाएँ",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Bell desk, door attendants, and concierge personnel (यूनिफ़ॉर्मड सर्विसेज)"
  },
  {
    "english": "hotelier",
    "hindi": "होटल व्यवसायी",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Hotel owner or general manager; avoid 'हाउसकीपिंग का कर्मचारी'"
  },
  {
    "english": "hoteliers",
    "hindi": "होटल व्यवसायी",
    "mode": "translate",
    "case_sensitive": False,
    "note": "Plural of hotelier"
  }
]

with open(GLOSSARY_PATH, "w", encoding="utf-8") as f:
    json.dump(entries, f, ensure_ascii=False, indent=2)

print(f"Refined glossary saved to {GLOSSARY_PATH}")
print(f"Total base entries: {len(entries)}")
