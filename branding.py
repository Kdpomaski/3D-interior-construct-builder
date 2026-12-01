"""User-facing name and LingBot-Map-v2 license credit.

CC BY-NC 4.0 requires attribution when the model or its code is shared:
identify the creator, keep the copyright notice, link the work and the
license, state the non-commercial terms, and refer to the warranty disclaimer.
"""

APP_NAME = "Zeitview Internal 3D"

LINGBOT_REPO_URL = "https://github.com/Robbyant/lingbot-map-v2"
LINGBOT_LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"
LINGBOT_COPYRIGHT = "Copyright 2026 The Robbyant Team Authors."

# Always visible in the desktop footer and the Streamlit page.
CREDIT_LINE = (
    "Reconstruction powered by LingBot-Map-v2 (CC BY-NC 4.0). "
    f"{LINGBOT_COPYRIGHT} Non-commercial use only. "
    f"{LINGBOT_REPO_URL} · {LINGBOT_LICENSE_URL} · "
    "provided as-is, without warranties."
)

# Fuller notice for the license dialog. Keeps the short credit sentence
# already used in the README.
CREDIT_NOTICE = (
    "Reconstruction powered by LingBot-Map-v2 (CC BY-NC 4.0).\n\n"
    "LingBot-Map-v2, the geometric streaming reconstruction model and its "
    "original code, is by The Robbyant Team Authors. "
    f"{LINGBOT_COPYRIGHT}\n\n"
    f"Repository: {LINGBOT_REPO_URL}\n"
    "License: Creative Commons Attribution-NonCommercial 4.0 International "
    f"(CC BY-NC 4.0)\n{LINGBOT_LICENSE_URL}\n\n"
    "Non-commercial terms: the model and its original code may be shared and "
    "adapted only for purposes that are not primarily intended for commercial "
    "advantage or monetary compensation.\n"
    "Model license: CC BY-NC 4.0 (non-commercial).\n\n"
    "The licensed material is offered as-is and as-available, without "
    "warranties of any kind, including merchantability, fitness for a "
    "particular purpose, and non-infringement.\n\n"
    "Zeitview Internal 3D does not modify the LingBot-Map-v2 model weights. "
    "Third-party components inside LingBot-Map-v2 keep their own licenses."
)
