"""
nyayaflow/legal_library.py
--------------------------
100% Local, Offline Searchable Indian Legal Statutory Library:
- Bharatiya Nyaya Sanhita (BNS, 2023) <-> Indian Penal Code (IPC, 1860)
- Bharatiya Nagarik Suraksha Sanhita (BNSS, 2023) <-> CrPC (1973)
- Bharatiya Sakshya Adhiniyam (BSA, 2023) <-> Indian Evidence Act (IEA, 1872)
- Code of Civil Procedure (CPC, 1908)
- Constitution of India, Limitation Act (1963), Indian Contract Act (1872),
  Specific Relief Act (1963), Commercial Courts Act (2015), NI Act (1881),
  and Arbitration & Conciliation Act (1996).

100% pure-Python — zero network calls, zero PySide6, zero `ui/` imports.
"""

from __future__ import annotations

import csv
import re
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from nyayaflow.models import StatuteEntry

BNS_EFFECTIVE_DATE = date(2024, 7, 1)


def _s(
    code: str,
    section: str,
    title: str,
    chapter: str,
    summary: str,
    *,
    legacy_code: str = "",
    legacy_section: str = "",
    punishment: str = "",
    cognizable: str = "N/A",
    bailable: str = "N/A",
    triable_by: str = "",
    keywords: Sequence[str] = (),
) -> StatuteEntry:
    return StatuteEntry(
        code=code,
        section=section,
        title=title,
        chapter=chapter,
        summary=summary,
        legacy_code=legacy_code,
        legacy_section=legacy_section,
        punishment=punishment,
        cognizable=cognizable,
        bailable=bailable,
        triable_by=triable_by,
        keywords=list(keywords),
    )


INDIAN_STATUTES_LIBRARY: Tuple[StatuteEntry, ...] = (
    # ================= BNS 2023 <-> IPC 1860 (Criminal Substantive) =================
    _s("BNS", "3(5)", "Joint Liability / Common Intention", "General Explanations",
       "Acts done by several persons in furtherance of common intention make each liable as if done alone.",
       legacy_code="IPC", legacy_section="34", punishment="Same as principal offence",
       keywords=("common intention", "joint liability", "ipc 34", "bns 3")),
    _s("BNS", "45", "Abetment of a Thing", "Abetment & Conspiracy",
       "Instigating, engaging in conspiracy, or intentionally aiding the doing of an illegal act.",
       legacy_code="IPC", legacy_section="107", punishment="As per abetted offence",
       keywords=("abetment", "instigation", "ipc 107")),
    _s("BNS", "61(2)", "Criminal Conspiracy", "Abetment & Conspiracy",
       "Agreement between two or more persons to do an illegal act or legal act by illegal means.",
       legacy_code="IPC", legacy_section="120B", punishment="Same as abetment / up to 6 months + fine",
       cognizable="Depends on principal offence", bailable="Depends on principal offence",
       keywords=("conspiracy", "120b", "criminal conspiracy")),
    _s("BNS", "64", "Punishment for Rape", "Offences Against Woman & Child",
       "Rigorous imprisonment for sexual assault without consent.",
       legacy_code="IPC", legacy_section="376", punishment="Min 10 years up to life imprisonment + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Court of Session",
       keywords=("rape", "376", "sexual offence")),
    _s("BNS", "69", "Sexual Intercourse by Employing Deceitful Means / False Promise of Marriage", "Offences Against Woman & Child",
       "New standalone BNS offence covering deceitful inducement or false promise to marry.",
       legacy_code="IPC", legacy_section="New (earlier 376/90)", punishment="Up to 10 years + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Court of Session",
       keywords=("false promise", "marriage", "deceitful", "bns 69")),
    _s("BNS", "74", "Assault or Criminal Force to Woman with Intent to Outrage Modesty", "Offences Against Woman & Child",
       "Using criminal force or assaulting a woman intending to outrage her modesty.",
       legacy_code="IPC", legacy_section="354", punishment="1 to 5 years + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Any Magistrate",
       keywords=("modesty", "354", "assault woman")),
    _s("BNS", "85", "Husband or Relative Subjecting Woman to Cruelty", "Offences Relating to Marriage",
       "Cruelty by husband or relatives including dowry harassment.",
       legacy_code="IPC", legacy_section="498A", punishment="Up to 3 years + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Magistrate First Class",
       keywords=("498a", "dowry", "cruelty", "matrimonial")),
    _s("BNS", "80", "Dowry Death", "Offences Against Human Body",
       "Death of a woman within 7 years of marriage linked to dowry cruelty.",
       legacy_code="IPC", legacy_section="304B", punishment="Min 7 years up to life imprisonment",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Court of Session",
       keywords=("dowry death", "304b")),
    _s("BNS", "101", "Murder (Definition)", "Offences Against Human Body",
       "Culpable homicide amounting to murder with intention/knowledge of causing death.",
       legacy_code="IPC", legacy_section="300", punishment="See Sec. 103 BNS",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Court of Session",
       keywords=("murder", "300", "culpable homicide")),
    _s("BNS", "103(1)", "Punishment for Murder", "Offences Against Human Body",
       "Death or imprisonment for life, and liable to fine.",
       legacy_code="IPC", legacy_section="302", punishment="Death or life imprisonment + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Court of Session",
       keywords=("murder", "302", "103", "homicide")),
    _s("BNS", "105", "Punishment for Culpable Homicide Not Amounting to Murder", "Offences Against Human Body",
       "Imprisonment for life or 5–10 years depending on intention/knowledge.",
       legacy_code="IPC", legacy_section="304", punishment="5–10 years or life + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Court of Session",
       keywords=("304", "culpable homicide")),
    _s("BNS", "106(1)", "Causing Death by Negligence", "Offences Against Human Body",
       "Rash or negligent act not amounting to culpable homicide (incl. road/medical negligence).",
       legacy_code="IPC", legacy_section="304A", punishment="Up to 5 years + fine (2 years for medical)",
       cognizable="Cognizable", bailable="Bailable", triable_by="Magistrate First Class",
       keywords=("negligence", "304a", "accident", "hit and run")),
    _s("BNS", "108", "Abetment of Suicide", "Offences Against Human Body",
       "Abetting the commission of suicide.",
       legacy_code="IPC", legacy_section="306", punishment="Up to 10 years + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Court of Session",
       keywords=("suicide", "306", "abetment")),
    _s("BNS", "109", "Attempt to Murder", "Offences Against Human Body",
       "Act done with such intention/knowledge that if death occurred it would be murder.",
       legacy_code="IPC", legacy_section="307", punishment="Up to 10 years / life if hurt caused + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Court of Session",
       keywords=("attempt to murder", "307", "109")),
    _s("BNS", "111", "Organised Crime", "Offences Against Human Body",
       "Continuing unlawful activity by a syndicate (new BNS provision).",
       legacy_code="IPC", legacy_section="New (MCOCA-style)", punishment="Min 5 years up to life/death + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Court of Session",
       keywords=("organised crime", "syndicate", "bns 111")),
    _s("BNS", "115(2)", "Voluntarily Causing Hurt", "Offences Against Human Body",
       "Causing bodily pain, disease, or infirmity intentionally.",
       legacy_code="IPC", legacy_section="323", punishment="Up to 1 year or fine up to ₹10,000 or both",
       cognizable="Non-cognizable", bailable="Bailable", triable_by="Any Magistrate",
       keywords=("hurt", "323", "assault", "injury")),
    _s("BNS", "117(2)", "Voluntarily Causing Grievous Hurt", "Offences Against Human Body",
       "Causing fracture, permanent privation, or severe bodily injury.",
       legacy_code="IPC", legacy_section="325", punishment="Up to 7 years + fine",
       cognizable="Cognizable", bailable="Bailable", triable_by="Any Magistrate",
       keywords=("grievous hurt", "325", "fracture")),
    _s("BNS", "118(1)", "Voluntarily Causing Hurt by Dangerous Weapons", "Offences Against Human Body",
       "Hurt caused by instrument of shooting, stabbing, cutting, fire, or poison.",
       legacy_code="IPC", legacy_section="324", punishment="Up to 3 years or fine up to ₹20,000 or both",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Any Magistrate",
       keywords=("dangerous weapon", "324", "knife", "hurt")),
    _s("BNS", "126(2)", "Wrongful Restraint", "Offences Against Human Body",
       "Voluntarily obstructing any person from proceeding in a lawful direction.",
       legacy_code="IPC", legacy_section="341", punishment="Up to 1 month or fine ₹5,000",
       cognizable="Cognizable", bailable="Bailable", triable_by="Any Magistrate",
       keywords=("wrongful restraint", "341")),
    _s("BNS", "127(2)", "Wrongful Confinement", "Offences Against Human Body",
       "Wrongfully restraining a person within circumscribing limits.",
       legacy_code="IPC", legacy_section="342", punishment="Up to 1 year or fine ₹5,000",
       cognizable="Cognizable", bailable="Bailable", triable_by="Any Magistrate",
       keywords=("wrongful confinement", "342")),
    _s("BNS", "137(2)", "Kidnapping", "Offences Against Human Body",
       "Kidnapping any person from India or from lawful guardianship.",
       legacy_code="IPC", legacy_section="363", punishment="Up to 7 years + fine",
       cognizable="Cognizable", bailable="Bailable", triable_by="Magistrate First Class",
       keywords=("kidnapping", "363", "abduction")),
    _s("BNS", "152", "Act Endangering Sovereignty, Unity and Integrity of India", "Offences Against State",
       "Replaces colonial sedition (124A IPC) with acts exciting secession or armed rebellion.",
       legacy_code="IPC", legacy_section="124A", punishment="Life imprisonment or up to 7 years + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Court of Session",
       keywords=("sovereignty", "sedition", "124a", "152")),
    _s("BNS", "189(2)", "Unlawful Assembly", "Offences Against Public Tranquillity",
       "Assembly of 5 or more persons with common unlawful object.",
       legacy_code="IPC", legacy_section="143", punishment="Up to 6 months or fine or both",
       cognizable="Cognizable", bailable="Bailable", triable_by="Any Magistrate",
       keywords=("unlawful assembly", "143", "rioting")),
    _s("BNS", "191(2)", "Rioting", "Offences Against Public Tranquillity",
       "Force or violence used by an unlawful assembly.",
       legacy_code="IPC", legacy_section="147", punishment="Up to 2 years or fine or both",
       cognizable="Cognizable", bailable="Bailable", triable_by="Any Magistrate",
       keywords=("rioting", "147", "mob")),
    _s("BNS", "221", "Obstructing Public Servant in Discharge of Public Functions", "Contempt of Lawful Authority",
       "Voluntarily obstructing any public servant in lawful duty.",
       legacy_code="IPC", legacy_section="186", punishment="Up to 3 months or fine ₹2,500",
       cognizable="Non-cognizable", bailable="Bailable", triable_by="Any Magistrate",
       keywords=("public servant", "186", "obstruction")),
    _s("BNS", "229", "Giving False Evidence (Perjury)", "False Evidence & Public Justice",
       "Intentionally giving false evidence in any stage of a judicial proceeding.",
       legacy_code="IPC", legacy_section="193", punishment="Up to 7 years + fine ₹10,000",
       cognizable="Non-cognizable", bailable="Bailable", triable_by="Magistrate First Class",
       keywords=("perjury", "false evidence", "193", "affidavit")),
    _s("BNS", "303(2)", "Theft", "Offences Against Property",
       "Dishonestly taking movable property out of possession without consent.",
       legacy_code="IPC", legacy_section="379", punishment="Up to 3 years or fine or both (community service for <₹5,000)",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Any Magistrate",
       keywords=("theft", "379", "303", "stolen")),
    _s("BNS", "304", "Snatching", "Offences Against Property",
       "New standalone BNS offence for sudden/forcible snatching of movable property.",
       legacy_code="IPC", legacy_section="New (earlier 379/356)", punishment="Up to 3 years + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Any Magistrate",
       keywords=("snatching", "chain", "mobile", "bns 304")),
    _s("BNS", "308(2)", "Extortion", "Offences Against Property",
       "Intentionally putting person in fear of injury to dishonestly induce delivery of property.",
       legacy_code="IPC", legacy_section="384", punishment="Up to 7 years or fine or both",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Any Magistrate",
       keywords=("extortion", "384", "blackmail")),
    _s("BNS", "309(4)", "Robbery", "Offences Against Property",
       "Theft or extortion aggravated by violence or fear of instant death/hurt.",
       legacy_code="IPC", legacy_section="392", punishment="Rigorous imprisonment up to 10 years + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Magistrate First Class",
       keywords=("robbery", "392")),
    _s("BNS", "310(2)", "Dacoity", "Offences Against Property",
       "Robbery committed or attempted conjointly by 5 or more persons.",
       legacy_code="IPC", legacy_section="395", punishment="Life imprisonment or up to 10 years + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Court of Session",
       keywords=("dacoity", "395")),
    _s("BNS", "316(2)", "Criminal Breach of Trust", "Offences Against Property",
       "Dishonestly misappropriating or converting entrusted property.",
       legacy_code="IPC", legacy_section="406", punishment="Up to 5 years or fine or both",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Magistrate First Class",
       keywords=("criminal breach of trust", "406", "316", "entrustment", "misappropriation")),
    _s("BNS", "316(5)", "Criminal Breach of Trust by Public Servant / Banker / Merchant / Agent", "Offences Against Property",
       "Aggravated CBT by banker, merchant, factor, broker, attorney, or agent.",
       legacy_code="IPC", legacy_section="409", punishment="Life imprisonment or up to 10 years + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Magistrate First Class",
       keywords=("409", "banker", "agent", "breach of trust", "corporate fraud")),
    _s("BNS", "318(4)", "Cheating and Dishonestly Inducing Delivery of Property", "Offences Against Property",
       "Deceiving a person fraudulently/dishonestly to deliver property or alter valuable security.",
       legacy_code="IPC", legacy_section="420", punishment="Up to 7 years + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Magistrate First Class",
       keywords=("cheating", "fraud", "420", "318", "420 ipc", "dishonest inducement")),
    _s("BNS", "324(2)", "Mischief", "Offences Against Property",
       "Causing destruction or diminution in value of property with intent/knowledge.",
       legacy_code="IPC", legacy_section="426", punishment="Up to 6 months or fine or both",
       cognizable="Non-cognizable", bailable="Bailable", triable_by="Any Magistrate",
       keywords=("mischief", "426", "property damage")),
    _s("BNS", "329(3)", "Criminal Trespass", "Offences Against Property",
       "Entering property in possession of another with intent to commit offence or intimidate.",
       legacy_code="IPC", legacy_section="447", punishment="Up to 3 months or fine ₹5,000",
       cognizable="Cognizable", bailable="Bailable", triable_by="Any Magistrate",
       keywords=("trespass", "447", "encroachment")),
    _s("BNS", "336(2)", "Forgery", "Offences Relating to Documents",
       "Making false document or electronic record with intent to cause damage or fraud.",
       legacy_code="IPC", legacy_section="465", punishment="Up to 2 years or fine or both",
       cognizable="Non-cognizable", bailable="Bailable", triable_by="Magistrate First Class",
       keywords=("forgery", "465", "false document")),
    _s("BNS", "336(3)", "Forgery for Purpose of Cheating", "Offences Relating to Documents",
       "Committing forgery intending the forged document to be used for cheating.",
       legacy_code="IPC", legacy_section="468", punishment="Up to 7 years + fine",
       cognizable="Cognizable", bailable="Non-bailable", triable_by="Magistrate First Class",
       keywords=("468", "forgery cheating", "336")),
    _s("BNS", "338", "Forgery of Valuable Security, Will, etc.", "Offences Relating to Documents",
       "Forging a valuable security, will, authority to adopt, or receipt of money.",
       legacy_code="IPC", legacy_section="467", punishment="Life imprisonment or up to 10 years + fine",
       cognizable="Non-cognizable", bailable="Non-bailable", triable_by="Magistrate First Class",
       keywords=("467", "valuable security", "will", "sale deed forgery")),
    _s("BNS", "340(2)", "Using as Genuine a Forged Document or Electronic Record", "Offences Relating to Documents",
       "Fraudulently or dishonestly using a forged document knowing it to be forged.",
       legacy_code="IPC", legacy_section="471", punishment="Same as forging such document",
       cognizable="Cognizable", bailable="Bailable", triable_by="Magistrate First Class",
       keywords=("471", "forged document", "340")),
    _s("BNS", "351(2)", "Criminal Intimidation", "Criminal Intimidation & Defamation",
       "Threatening another with injury to person, reputation, or property.",
       legacy_code="IPC", legacy_section="506", punishment="Up to 2 years (7 years if threat to cause death/grievous hurt)",
       cognizable="Non-cognizable", bailable="Bailable", triable_by="Any Magistrate",
       keywords=("intimidation", "threat", "506", "351")),
    _s("BNS", "356(2)", "Defamation", "Criminal Intimidation & Defamation",
       "Making or publishing imputation concerning any person intending to harm reputation.",
       legacy_code="IPC", legacy_section="500", punishment="Simple imprisonment up to 2 years, fine, or community service",
       cognizable="Non-cognizable", bailable="Bailable", triable_by="Magistrate First Class",
       keywords=("defamation", "500", "reputation", "libel")),

    # ================= BNSS 2023 <-> CrPC 1973 (Criminal Procedure) =================
    _s("BNSS", "35", "When Police May Arrest Without Warrant & Notice of Appearance", "Arrest of Persons",
       "Incorporates Arnesh Kumar notice of appearance safeguard for offences punishable <= 7 years.",
       legacy_code="CrPC", legacy_section="41 / 41A",
       keywords=("arrest", "41a", "notice of appearance", "arnesh kumar", "bnss 35")),
    _s("BNSS", "144", "Order for Maintenance of Wives, Children and Parents", "Maintenance",
       "Summary remedy for monthly maintenance before Magistrate / Family Court.",
       legacy_code="CrPC", legacy_section="125",
       keywords=("maintenance", "125 crpc", "alimony", "bnss 144")),
    _s("BNSS", "173", "Information in Cognizable Cases (FIR & Zero FIR / e-FIR)", "Investigation",
       "Registration of FIR including Zero FIR across jurisdictions and electronic FIR.",
       legacy_code="CrPC", legacy_section="154",
       keywords=("fir", "zero fir", "154 crpc", "bnss 173")),
    _s("BNSS", "175(3)", "Magistrate Order for Police Investigation", "Investigation",
       "Magistrate empowers police to investigate cognizable offence upon application with affidavit.",
       legacy_code="CrPC", legacy_section="156(3)",
       keywords=("156(3)", "magistrate investigation", "bnss 175")),
    _s("BNSS", "187", "Remand & Default / Statutory Bail (60 / 90 Days)", "Investigation",
       "Procedure when investigation cannot be completed in 24 hours; indefeasible right to default bail.",
       legacy_code="CrPC", legacy_section="167",
       keywords=("remand", "default bail", "167", "60 days", "90 days")),
    _s("BNSS", "223", "Examination of Complainant (Private Complaint — Hearing Accused Pre-Cognizance)", "Complaints to Magistrates",
       "New BNSS safeguard requiring opportunity of hearing to accused before taking cognizance.",
       legacy_code="CrPC", legacy_section="200",
       keywords=("private complaint", "200 crpc", "cognizance", "bnss 223")),
    _s("BNSS", "250", "Application for Discharge in Sessions Trial", "Trial Before Court of Session",
       "Accused may apply for discharge within 60 days from committal if no sufficient ground exists.",
       legacy_code="CrPC", legacy_section="227",
       keywords=("discharge", "227", "bnss 250")),
    _s("BNSS", "351", "Power to Examine the Accused", "General Provisions as to Inquiries",
       "Statement of accused explaining incriminating circumstances in prosecution evidence.",
       legacy_code="CrPC", legacy_section="313",
       keywords=("313 crpc", "accused statement", "bnss 351")),
    _s("BNSS", "438", "Powers of Revision (Sessions & High Court)", "Reference & Revision",
       "Calling for records to examine correctness, legality, or propriety of any order.",
       legacy_code="CrPC", legacy_section="397",
       keywords=("revision", "397 crpc", "bnss 438")),
    _s("BNSS", "482", "Direction for Grant of Bail to Person Apprehending Arrest (Anticipatory Bail)", "Bail & Bonds",
       "High Court or Court of Session may direct release on bail in the event of arrest.",
       legacy_code="CrPC", legacy_section="438",
       keywords=("anticipatory bail", "438 crpc", "bnss 482", "pre-arrest bail")),
    _s("BNSS", "483", "Special Powers of High Court or Court of Session Regarding Regular Bail", "Bail & Bonds",
       "Grant of regular bail in non-bailable offences and cancellation of bail.",
       legacy_code="CrPC", legacy_section="439",
       keywords=("regular bail", "439 crpc", "bnss 483", "bail")),
    _s("BNSS", "528", "Saving of Inherent Powers of High Court (Quashing of FIR / Proceedings)", "Miscellaneous",
       "High Court inherent jurisdiction to prevent abuse of process of court or secure ends of justice.",
       legacy_code="CrPC", legacy_section="482",
       keywords=("quashing", "482 crpc", "bnss 528", "inherent powers", "bhajan lal")),

    # ================= BSA 2023 <-> IEA 1872 (Law of Evidence) =================
    _s("BSA", "26", "Dying Declaration & Statements of Persons Who Cannot Be Found", "Relevancy of Facts",
       "Statements as to cause of death or transactions resulting in death.",
       legacy_code="IEA", legacy_section="32",
       keywords=("dying declaration", "32 iea", "bsa 26")),
    _s("BSA", "63", "Admissibility of Electronic Records (Mandatory Certificate)", "Documentary Evidence",
       "Mandatory hash-value & device certificate for WhatsApp chats, emails, CCTV, and server logs.",
       legacy_code="IEA", legacy_section="65B",
       keywords=("65b", "electronic evidence", "whatsapp", "email", "bsa 63", "certificate")),
    _s("BSA", "104", "Burden of Proof", "Burden of Proof",
       "Whoever desires any Court to give judgment as to any legal right must prove those facts.",
       legacy_code="IEA", legacy_section="101",
       keywords=("burden of proof", "101 iea", "bsa 104")),
    _s("BSA", "121", "Estoppel", "Estoppel",
       "Bar against denying truth of a representation intentionally acted upon by another.",
       legacy_code="IEA", legacy_section="115",
       keywords=("estoppel", "115 iea", "bsa 121")),

    # ================= Civil, Commercial, Constitutional & Special Acts =================
    _s("CPC", "9", "Courts to Try All Civil Suits Unless Barred", "Jurisdiction of Civil Courts",
       "Civil Courts have plenary jurisdiction over all suits of a civil nature unless expressly/impliedly barred.",
       keywords=("civil jurisdiction", "cpc 9", "maintainability")),
    _s("CPC", "11", "Res Judicata", "Jurisdiction of Civil Courts",
       "Bars re-litigation of matters directly and substantially decided between the same parties.",
       keywords=("res judicata", "cpc 11")),
    _s("CPC", "20", "Territorial Jurisdiction (Defendant Residence / Cause of Action)", "Place of Suing",
       "Suit instituted where defendant resides/carries on business OR where cause of action wholly/partly arises.",
       keywords=("territorial jurisdiction", "cause of action", "cpc 20")),
    _s("CPC", "80", "Mandatory 60-Day Prior Notice Before Suing Government / Public Officer", "Suits by or Against Government",
       "Two months' written notice mandatory before filing suit against Central/State Govt (except urgent relief under 80(2)).",
       keywords=("section 80", "govt notice", "60 days", "cpc 80")),
    _s("CPC", "Order VII Rule 11", "Rejection of Plaint", "Pleadings",
       "Plaint rejected where no cause of action is disclosed, suit is undervalued, or barred by law/limitation.",
       keywords=("order 7 rule 11", "rejection of plaint", "limitation bar")),
    _s("CPC", "Order XXXVII", "Summary Procedure on Bills, Hundis, Promissory Notes & Written Contracts", "Summary Suits",
       "Fast-track money recovery where defendant must seek leave to defend within 10 days.",
       keywords=("summary suit", "order 37", "recovery")),
    _s("CPC", "Order XXXIX Rules 1 & 2", "Temporary Injunctions & Interlocutory Orders", "Interim Relief",
       "Prima facie case, balance of convenience, and irreparable injury test for interim stay/status quo.",
       keywords=("injunction", "stay", "order 39", "status quo")),
    _s("Commercial Courts Act", "12A", "Pre-Institution Mediation and Settlement", "Commercial Disputes",
       "Mandatory pre-institution mediation for commercial suits (>= ₹3 Lakhs) not contemplating urgent interim relief (Patil Automation).",
       keywords=("12a", "commercial court", "mediation", "3 lakh")),
    _s("Limitation Act", "3 & 5", "Bar of Limitation & Condonation of Delay", "Limitation of Suits & Appeals",
       "Suits filed after prescribed period shall be dismissed (Sec. 3); appeals/applications may be condoned for sufficient cause (Sec. 5).",
       keywords=("limitation", "condonation of delay", "section 5")),
    _s("Contract Act", "73", "Compensation for Loss or Damage Caused by Breach of Contract", "Breach of Contract",
       "Entitles aggrieved party to damages naturally arising in the usual course of things from breach.",
       keywords=("breach of contract", "damages", "section 73")),
    _s("Specific Relief Act", "10 & 38", "Specific Performance of Contracts & Perpetual Injunction", "Specific Relief",
       "Specific performance is now the rule post-2018 amendment; perpetual injunction prevents breach of obligation.",
       keywords=("specific performance", "injunction", "specific relief")),
    _s("NI Act", "138", "Dishonour of Cheque for Insufficiency of Funds", "Negotiable Instruments",
       "Statutory 30-day demand notice after bounce memo + 15-day payment window + 30-day complaint filing window.",
       punishment="Up to 2 years or twice the cheque amount or both",
       cognizable="Non-cognizable", bailable="Bailable", triable_by="Magistrate First Class",
       keywords=("cheque bounce", "138", "ni act", "dishonour")),
    _s("Arbitration Act", "9 & 11 & 34", "Interim Measures, Appointment of Arbitrator & Setting Aside Award", "Arbitration",
       "Sec. 9 court interim relief, Sec. 11 HC/SC arbitrator appointment, Sec. 34 challenge within 3 months (+30 days).",
       keywords=("arbitration", "section 9", "section 11", "section 34", "award")),
    _s("Constitution", "Article 226", "Power of High Courts to Issue Writs", "High Court Writ Jurisdiction",
       "Mandamus, Certiorari, Prohibition, Quo Warranto, Habeas Corpus for Fundamental Rights and any other legal right.",
       keywords=("writ", "article 226", "high court", "mandamus", "certiorari")),
    _s("Constitution", "Article 227", "Power of Superintendence Over All Courts & Tribunals by High Court", "High Court Supervisory Jurisdiction",
       "Supervisory jurisdiction over subordinate courts and tribunals within High Court territory.",
       keywords=("article 227", "superintendence")),
    _s("Constitution", "Article 32", "Remedies for Enforcement of Fundamental Rights (Supreme Court)", "Supreme Court Writ Jurisdiction",
       "Direct constitutional remedy before the Supreme Court of India for violation of Part III Fundamental Rights.",
       keywords=("article 32", "fundamental rights", "supreme court writ")),
    _s("Constitution", "Article 136", "Special Leave to Appeal by the Supreme Court (SLP)", "Supreme Court Appellate Jurisdiction",
       "Discretionary appellate jurisdiction of Supreme Court against any judgment/decree/order of any Indian court or tribunal.",
       keywords=("slp", "article 136", "special leave petition", "supreme court")),
)


# Every other BNS/BNSS/BSA section, from the Bureau of Police Research and Development correspondence
# tables (Ministry of Home Affairs). Only section numbers and headings; the hand-written entries above win.
OFFICIAL_TABLE_CHAPTER = "Official correspondence table (BPR&D)"
_CORRESPONDENCE_CSV = Path(__file__).parent / "data" / "criminal_code_correspondence.csv"


def _official_entries() -> Tuple[StatuteEntry, ...]:
    curated = {(e.code, e.section.replace(" ", "")) for e in INDIAN_STATUTES_LIBRARY}
    with _CORRESPONDENCE_CSV.open(encoding="utf-8", newline="") as fh:
        return tuple(
            _s(
                row["code"], row["section"], row["subject"], OFFICIAL_TABLE_CHAPTER,
                "" if row["legacy_section"] else "The official table gives no earlier section.",
                legacy_code=row["legacy_code"] if row["legacy_section"] else "",
                legacy_section=row["legacy_section"],
            )
            for row in csv.DictReader(fh)
            if (row["code"], row["section"]) not in curated
        )


INDIAN_STATUTES_LIBRARY += _official_entries()


def _section_numbers(text: str) -> List[str]:
    """`376(1) & 376(2)` -> `["376", "376"]`, without sub-section numbers."""
    return re.findall(r"\d+[a-z]*", re.sub(r"\([^)]*\)", " ", text.lower()))


def search_statutes(
    query: str = "",
    *,
    code_filter: str = "ALL",
    limit: int = 25,
) -> List[Dict[str, Any]]:
    """
    Fast 100% local search across BNS/IPC, BNSS/CrPC, BSA/IEA, CPC, Constitution, and special acts.
    Matches new section numbers, legacy IPC/CrPC/IEA numbers, titles, chapters, and keywords.
    """
    q = (query or "").strip().lower()
    cf = (code_filter or "ALL").strip().upper()

    scored: List[Tuple[int, Dict[str, Any]]] = []
    for entry in INDIAN_STATUTES_LIBRARY:
        if cf != "ALL":
            if cf in ("IPC", "CRPC", "IEA"):
                if entry.legacy_code.upper() != cf:
                    continue
            elif entry.code.upper() != cf:
                continue

        if not q:
            scored.append((1, asdict(entry)))
            continue

        score = 0
        sec_low = entry.section.lower()
        leg_low = entry.legacy_section.lower()
        code_sec = f"{entry.code.lower()} {sec_low}"
        leg_code_sec = f"{entry.legacy_code.lower()} {leg_low}".strip()

        if q in (sec_low, leg_low, code_sec, leg_code_sec):
            score += 100
        elif q in _section_numbers(leg_low) or q in _section_numbers(sec_low):
            score += 90  # "376" names "376(1) & 376(2)", which outranks "376AB"
        elif q in sec_low or (leg_low and q in leg_low):
            score += 60
        if q in entry.title.lower():
            score += 40
        if any(q in kw.lower() for kw in entry.keywords):
            score += 35
        if q in entry.summary.lower() or q in entry.chapter.lower():
            score += 15

        # Token-level partial matching for multi-word queries like "420 ipc cheating"
        tokens = [t for t in re.split(r"[\s,;/()]+", q) if len(t) >= 2]
        if len(tokens) >= 2:
            haystack = " ".join([
                entry.code, entry.section, entry.legacy_code, entry.legacy_section,
                entry.title, entry.chapter, entry.summary, " ".join(entry.keywords),
            ]).lower()
            hits = sum(1 for tok in tokens if tok in haystack)
            if hits >= max(1, len(tokens) - 1):
                score += hits * 15

        if score > 0:
            scored.append((score, asdict(entry)))

    scored.sort(key=lambda pair: (
        -pair[0], pair[1]["chapter"] == OFFICIAL_TABLE_CHAPTER, pair[1]["code"], pair[1]["section"]
    ))
    return [row for _, row in scored[: max(1, int(limit))]]


def cross_map_criminal_section(
    section_query: str,
    *,
    incident_or_fir_date: Optional[date] = None,
) -> Dict[str, Any]:
    """
    Bidirectionally maps an IPC/CrPC/IEA or BNS/BNSS/BSA section and determines the
    governing criminal code based on July 1, 2024 cutoff.
    """
    use_new_codes = True if incident_or_fir_date is None else (incident_or_fir_date >= BNS_EFFECTIVE_DATE)
    matches = search_statutes(section_query, limit=40)
    crim_matches = [m for m in matches if m["code"] in ("BNS", "BNSS", "BSA")]
    top = crim_matches[0] if crim_matches else (matches[0] if matches else None)
    if not top:
        return {
            "found": False,
            "query": section_query,
            "governing_regime": "BNS/BNSS/BSA (Post-July 1, 2024)" if use_new_codes else "IPC/CrPC/IEA (Pre-July 1, 2024)",
            "primary_citation": section_query,
            "cross_citation": "",
            "entry": None,
        }

    new_cite = f"Section {top['section']} {top['code']}"
    old_cite = f"Section {top['legacy_section']} {top['legacy_code']}" if top.get("legacy_section") else ""
    primary = new_cite if use_new_codes else (old_cite or new_cite)
    secondary = old_cite if use_new_codes else new_cite
    return {
        "found": True,
        "query": section_query,
        "governing_regime": "BNS/BNSS/BSA (Post-July 1, 2024)" if use_new_codes else "IPC/CrPC/IEA (Pre-July 1, 2024)",
        "primary_citation": primary,
        "cross_citation": secondary,
        "entry": top,
        "also": _other_readings(section_query, matches, top),
    }


def _other_readings(query: str, matches: List[Dict[str, Any]], top: Dict[str, Any]) -> List[str]:
    """A bare number such as `302` can name an old section of one code and a new section of another."""
    number = query.strip().lower()
    if not re.fullmatch(r"\d+[a-z]*", number):
        return []
    out: List[str] = []
    for m in matches:
        if m["code"] not in ("BNS", "BNSS", "BSA") or (m["code"], m["section"]) == (top["code"], top["section"]):
            continue
        if number in _section_numbers(m["section"]) or number in _section_numbers(m["legacy_section"]):
            old = f"{m['legacy_code']} {m['legacy_section']}".strip() or "no earlier section"
            out.append(f"{m['code']} {m['section']} (was {old})")
    return out


def get_library_stats() -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    for s in INDIAN_STATUTES_LIBRARY:
        counts[s.code] = counts.get(s.code, 0) + 1
    return {
        "total_sections": len(INDIAN_STATUTES_LIBRARY),
        "by_code": counts,
    }
