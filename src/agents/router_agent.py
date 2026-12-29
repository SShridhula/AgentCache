"""Decide whether a question needs the frames, the transcript, or both.

Keyword rules: instant, free, and every decision comes with a reason. When
the question names neither kind of evidence (or both), the router uses both,
because searching too much only costs time while searching too little gives
a wrong answer.
"""

import re


# Words that point at what was said or heard
AUDIO_WORDS = {
    "say", "says", "said", "saying", "tell", "tells", "told",
    "mention", "mentions", "mentioned", "talk", "talks", "talked", "talking",
    "speak", "speaks", "spoke", "speaking", "speaker", "speech",
    "hear", "hears", "heard", "listen", "sound", "sounds", "noise",
    "voice", "voices", "music", "song", "sing", "sings", "singing",
    "word", "words", "quote", "explain", "explains", "explained",
    "discuss", "discusses", "discussed", "ask", "asks", "asked",
    "announce", "announces", "announced", "narrator", "audio",
}

# Words that point at what was seen
VISUAL_WORDS = {
    "see", "sees", "seen", "saw", "look", "looks", "looking", "watch",
    "color", "colour", "colors", "colours", "wear", "wears", "wearing", "wore",
    "visible", "appear", "appears", "appeared", "show", "shows", "shown",
    "hold", "holds", "holding", "held", "picture", "scene", "background",
    "screen", "image", "shirt", "dress", "outfit", "red", "blue", "green",
    "yellow", "white", "black",
}
# Not included: "left"/"right" ("what's left to do?", "is that right?"),
# which would send speech questions to the frames only


class RouterAgent:

    def __init__(self, force_both=False):
        # For experiments: always search everything the file has, so results
        # show what audio adds without the keyword rules deciding
        self.force_both = force_both

    def run(self, question, has_visual, has_audio):
        """Return {"use_visual", "use_audio", "reason"}."""
        if not has_visual and not has_audio:
            return {"use_visual": False, "use_audio": False,
                    "reason": "the file has no video or speech"}
        if not has_audio:
            return {"use_visual": True, "use_audio": False,
                    "reason": "no speech in the file"}
        if not has_visual:
            return {"use_visual": False, "use_audio": True,
                    "reason": "audio-only file"}

        if self.force_both:
            return {"use_visual": True, "use_audio": True,
                    "reason": "force_both is on, so search both"}

        words = set(re.findall(r"[a-z]+", question.lower()))
        audio_hits = sorted(words & AUDIO_WORDS)
        visual_hits = sorted(words & VISUAL_WORDS)

        if audio_hits and not visual_hits:
            return {"use_visual": False, "use_audio": True,
                    "reason": f"audio words: {', '.join(audio_hits)}"}
        if visual_hits and not audio_hits:
            return {"use_visual": True, "use_audio": False,
                    "reason": f"visual words: {', '.join(visual_hits)}"}
        if audio_hits and visual_hits:
            reason = (f"both audio ({', '.join(audio_hits)}) and "
                      f"visual ({', '.join(visual_hits)}) words")
        else:
            reason = "no audio or visual words, so search both"
        return {"use_visual": True, "use_audio": True, "reason": reason}
