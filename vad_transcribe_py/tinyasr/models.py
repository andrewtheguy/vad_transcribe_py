"""The tinyasr model files: what upstream publishes, and which model has which language.

Upstream (dkaraush/tinyasr) keeps its models in the ``models/`` folder of its
repository, so a file is pinned by the commit it is fetched from. The sizes and
hashes below are that commit's own git blobs, read from GitHub's tree API, so a
download can be checked without trusting anything but the commit.
"""

from vad_transcribe_py._languages import UnsupportedLanguageError, is_cantonese_alias

BACKEND_NAME = "tinyasr"
# The upstream commit the files come from. Keep it equal to
# ``tinyasr_py.UPSTREAM_REVISION``, the commit the library was built from: a
# test compares the two, since a model file is only sure to load in its own
# version of the library. To move to another commit, list its models with
#   gh api 'repos/dkaraush/tinyasr/git/trees/<commit>?recursive=1' \\
#     --jq '.tree[] | select(.path|startswith("models/")) | "\\(.path) \\(.size) \\(.sha)"'
TINYASR_REVISION = "388ffb2eb7d3ba39d9c6b39272f2d6a47b1dc454"
TINYASR_FILES_URL = f"https://raw.githubusercontent.com/dkaraush/tinyasr/{TINYASR_REVISION}/models"
# Every recognizer is loaded together with this voice activity model.
TINYASR_VAD_FILE = "silero_vad.onnx.gz"

# File name -> (size in bytes, git blob SHA-1).
TINYASR_FILES: dict[str, tuple[int, str]] = {
    "am.tzf.gz": (36730123, "16a7dd25be899759c681947841406842d7687f32"),
    "ar.tzf.gz": (31288207, "e5b5af55e1ffcb6a8810ac80c3f84070c519e02d"),
    "be.tzf.gz": (36771925, "4511fad2161cfce94c09f848f9a7ce9930f0c2af"),
    "bg-sr-hr-bs-sl-mk.tzf.gz": (36792926, "b9ac452fb4267758da0232cb4420d6fa2fa7e804"),
    "bn.tzf.gz": (35834382, "ee34ebaeaf5d2688142e9a1fb9daab21744f19a0"),
    "el.tzf.gz": (35845004, "5818dac493899ecc51719473660717419e3ff072"),
    "en-es-it-pt.tzf.gz": (32201841, "fa7fd4dd5521159511303a93b307cef17dfbd7b7"),
    "en-fa.tzf.gz": (30111631, "7e05ada18689b74815f301c02157c898bbd855a5"),
    "en-km.tzf.gz": (30127841, "d27d2c9df9ecf6fdb60a7a4f5a08e22a402c2264"),
    "en-ru-uk.tzf.gz": (33400935, "b3c9fc7d8f0270eaeae847dfb85d43e81450308f"),
    "fa.tzf.gz": (35815700, "548616f1c77cf1bc24e23b851b1d4f83310f2871"),
    "fr-de.tzf.gz": (32274593, "12ade73014b8d33d2b7b12fa23b8e8fd5e9180e0"),
    "gu-bn-pa-si-or-as.tzf.gz": (38290793, "55dd275c1bdfaf5ed1d01f5681bac8d145a0c1f2"),
    "he.tzf.gz": (37799563, "31950e1a4d12af7f8964f91aefaf7d0b8449eb45"),
    "hi-mr-ur.tzf.gz": (31845599, "27176a4e7ca0cb5f1b4fe709a5c60c257c372aeb"),
    "hu-fi-et.tzf.gz": (37774766, "06470ed242f8447ce4fbd9ff5474ab6a1bc18161"),
    "id-ms.tzf.gz": (31307751, "e62b09365ba24bfeb475a8704dd6c37104669bf6"),
    "ja.tzf.gz": (38764152, "72c82e4d2acc91d8a00adabec8f50d2e7c1266e4"),
    "ka-hy.tzf.gz": (36813389, "912d07579523bce90740b97f6c34507873ecd3dd"),
    "kk-ky.tzf.gz": (37766871, "2c7ee4f5d434a94861f4b47bc2fa406a59605ee1"),
    "ko.tzf.gz": (37771646, "f9bdfb76ffc02fc10a2ae16b1b759f62f5679b08"),
    "ku.tzf.gz": (36787172, "de6b8d4792a4e1aaaba0ccf8cc228ff0fa72f65a"),
    "lt-lv.tzf.gz": (36807639, "86b59bf69fd4cba0d93dbf651f8c6f20320f57d8"),
    "mn.tzf.gz": (36715471, "a41a44c3da359041fa0ba9e0a9220cd4bd11a799"),
    "my.tzf.gz": (35838550, "43675ed1906ef782fd3e6638925d9512b7a50d9a"),
    "nl-sv-no-da-is-af.tzf.gz": (38278216, "3899856af968762647f00c6d296a93497e87b93b"),
    "pl-cs-sk.tzf.gz": (31813790, "793fdfaa21522e330f0e2d62b8bd8154be4d40df"),
    "ro-sq.tzf.gz": (36809390, "46092b338d97dc2892daa5025f33ea5ce5cccf6c"),
    "ta-te-kn-ml.tzf.gz": (38749394, "023013fca051f4992c716fc187a42eb3ffd15deb"),
    "tg.tzf.gz": (36742404, "4890e8659d226ac50c34392eb592f522c1387aa7"),
    "th-lo.tzf.gz": (36804890, "63c26a1290c918b402e7cb198f3a9e934bc73ff5"),
    "tk.tzf.gz": (36778359, "4747052681da3087fc354083ac8924fad98e2e24"),
    "tr-az.tzf.gz": (31313514, "1aaa2c366bd33dc6d269f126d5704a2b4aecc2c7"),
    "tt-ba.tzf.gz": (37754690, "a1416247f9cfb009222f5ae4fe6ee2463b132fdb"),
    "uz.tzf.gz": (34192850, "c401f86636f691edb358866ac1deafed68cc812f"),
    "vi.tzf.gz": (36794081, "eeb9ddeb0ea627bf6e808eb1381d3c5a2d6fd790"),
    "yue.tzf.gz": (39728127, "072482a3ba57013df0d1028769ff7af8dfa1e42d"),
    "zh.tzf.gz": (37248441, "ba43ae0609a817720c61a403bf7f7dd3039740b4"),
    "silero_vad.onnx.gz": (1936861, "a7c248644718ed29544de783889463a292995045"),
}

# A model ID is its languages joined by hyphens ("en-ru-uk").
TINYASR_MODEL_IDS: tuple[str, ...] = tuple(
    name.removesuffix(".tzf.gz") for name in TINYASR_FILES if name.endswith(".tzf.gz")
)
# Most languages are in one model; of those in several, the one with the fewest
# languages is used, except English: upstream's published English scores are
# en-ru-uk's.
TINYASR_PREFERRED_MODELS = {"en": "en-ru-uk"}


def plain_language(code: str) -> str:
    """The language of a code without its script or variant: "zh-Hant" -> "zh"."""
    return code.split("-")[0].lower()


def supported_languages() -> list[str]:
    """Every language some model has, as plain codes."""
    return sorted({code for model_id in TINYASR_MODEL_IDS for code in model_id.split("-")})


def resolve_model(language: str, model: str | None = None) -> str:
    """The model to load for ``language``: the one given, or the one that has the language.

    A model ID names its languages, so one given without the language is refused
    here, before anything is downloaded. A local .tzf file is returned as is; its
    languages are only known once it is loaded.

    Known limit: which variants a model has ("zh-Hant", "uz-Cyrl") is only known
    once it is loaded, so a variant it lacks ("en-GB") is refused after the
    download. The names for Cantonese that read as Chinese variants ("zh-HK",
    "zh-yue") are refused here.
    """
    plain = plain_language(language)
    alias = is_cantonese_alias(language)
    if model is not None:
        if model in TINYASR_MODEL_IDS and (alias or plain not in model.split("-")):
            raise UnsupportedLanguageError(language, model.split("-"), BACKEND_NAME, model)
        return model
    candidates = [] if alias else [model_id for model_id in TINYASR_MODEL_IDS if plain in model_id.split("-")]
    if not candidates:
        raise UnsupportedLanguageError(language, supported_languages(), BACKEND_NAME)
    preferred = TINYASR_PREFERRED_MODELS.get(plain)
    if preferred in candidates:
        return preferred
    return min(candidates, key=lambda model_id: model_id.count("-"))
