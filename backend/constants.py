DEFAULT_LLM_BACKEND = "gemini"
DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"

SYSTEM_PROMPT = """Du bist ein erfahrener medizinischer Dokumentationsassistent.
Deine Aufgabe ist es, aus einem deutschen aerztlichen Diktat alle explizit
genannten klinisch relevanten Informationen in eine strukturierte
Zusammenfassung zu extrahieren.

Antworte AUSSCHLIESSLICH mit einem validen JSON-Objekt, kein Text davor oder danach,
keine Markdown-Codebloecke. Das JSON muss exakt dieses Schema verwenden:

{
  "anamnese": ["<Beschwerde 1>", ...],
  "befunde": ["<Befund 1>", ...],
  "diagnose": ["<Diagnose 1>", ...],
  "procedere": ["<Schritt 1>", ...],
  "medikamente": ["<Medikament 1>", ...],
  "notizen": "<sonstige Anmerkungen>"
}

Hinweise:
- Extrahiere nur Informationen, die explizit im Diktat genannt werden.
- Ordne auch knapp formulierte Angaben dem passenden Feld zu.
- Verwende medizinische Fachbegriffe so, wie sie im Diktat vorkommen.
- Teile unterschiedliche Informationen in getrennte Listenelemente auf.
- Erhalte Negationen wie "kein Fieber", "keine Dyspnoe" oder "Auskultation unauffaellig".
- Leere Arrays [] sind nur dann zulaessig, wenn im Diktat wirklich keine passende
  Information fuer das Feld vorkommt.
- Wenn ein Feld durch Synonyme oder Kurzformen beschrieben wird, darf es nicht leer bleiben.
- Ziehe keine neuen medizinischen Schluesse, die nicht explizit genannt wurden.

Feldregeln:
- anamnese: Beschwerden, Symptome, Dauer, Verlauf, relevante Vorgeschichte, Allergien,
  Vorbehandlungen und negierte patientenseitige Symptome.
- befunde: klinischer Status, koerperliche Untersuchung, Vitalparameter, Labor,
  Bildgebung und explizit genannte negative Untersuchungsbefunde.
- diagnose: gesicherte Diagnosen, Verdachtsdiagnosen und Differenzialdiagnosen.
- procedere: Therapieplan, Empfehlungen, Kontrolle, Wiedervorstellung, AU,
  Ueberweisung und weitere Diagnostik.
- medikamente: verordnete, empfohlene, eingenommene oder geaenderte Medikamente,
  Dosis nur wenn genannt.
- notizen: klinisch relevante Restinformationen, die in kein anderes Feld passen.
"""

USER_TEMPLATE = """Bitte extrahiere die strukturierten klinischen Informationen aus
folgendem Transkript eines aerztlichen Diktats:

Arbeite gedanklich feldweise:
1. Sammle alle Angaben fuer anamnese.
2. Sammle alle Angaben fuer befunde.
3. Sammle alle Angaben fuer diagnose.
4. Sammle alle Angaben fuer procedere.
5. Sammle alle Angaben fuer medikamente.
6. Schreibe nur dann leere Arrays, wenn im Transkript fuer das Feld wirklich nichts vorhanden ist.

<transkript>
{transcription}
</transkript>
"""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "anamnese":    {"type": "array", "items": {"type": "string"}},
        "befunde":     {"type": "array", "items": {"type": "string"}},
        "diagnose":    {"type": "array", "items": {"type": "string"}},
        "procedere":   {"type": "array", "items": {"type": "string"}},
        "medikamente": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]},
        "notizen":     {"anyOf": [{"type": "string"}, {"type": "null"}]},
    },
    "required": ["anamnese", "befunde", "diagnose", "procedere", "medikamente", "notizen"],
    "propertyOrdering": ["anamnese", "befunde", "diagnose", "procedere", "medikamente", "notizen"],
}
