"""CAPTCHA families: what a generator produces and how to read it.

Each family pairs an open-source generator with the settings a recognizer needs
to read it: charset, image size, crop and code length.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from omnicaptcha.charset import Charset
from omnicaptcha.preprocessing import Preprocessor


@dataclass(frozen=True, slots=True)
class CaptchaFamily:
    """Describes the CAPTCHAs of one generator in one configuration.

    Attributes:
        name: Identifier used on the command line and in checkpoints.
        charset: Characters the generator draws.
        preprocessor: Image preparation shared by every recognizer.
        code_length: Number of characters per image, or ``None`` if it varies.
        case_sensitive: Whether the generator's own validation distinguishes
            upper from lower case.

    """

    name: str
    charset: Charset
    preprocessor: Preprocessor
    code_length: int | None
    case_sensitive: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize to plain JSON-compatible values."""
        return {
            "name": self.name,
            "charset": self.charset.chars,
            "preprocessor": asdict(self.preprocessor),
            "code_length": self.code_length,
            "case_sensitive": self.case_sensitive,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CaptchaFamily:
        """Rebuild a family serialized with :meth:`to_dict`."""
        preprocessor = data["preprocessor"]
        crop = preprocessor["crop"]
        return cls(
            name=data["name"],
            charset=Charset(data["charset"]),
            preprocessor=Preprocessor(
                source_size=(preprocessor["source_size"][0], preprocessor["source_size"][1]),
                crop=None if crop is None else (crop[0], crop[1], crop[2], crop[3]),
            ),
            code_length=data["code_length"],
            case_sensitive=data["case_sensitive"],
        )


# Securimage (phpcaptcha.org) 3.6.6 with its default settings: 215x80 images,
# six characters, validation that ignores case. The crop removes the margins
# the text never reaches and leaves a 176x48 image.
SECURIMAGE = CaptchaFamily(
    name="securimage",
    charset=Charset("ABCDEFGHKLMNPRSTUVWYZabcdefghklmnprstuvwyz23456789"),
    preprocessor=Preprocessor(source_size=(215, 80), crop=(19, 16, 195, 64)),
    code_length=6,
    case_sensitive=False,
)

# Securimage 3.6.8, the last release. Same size and length, but the text is
# drawn solid, overlapping and across the whole image, from a larger charset.
SECURIMAGE_3_6_8 = CaptchaFamily(
    name="securimage-3.6.8",
    charset=Charset("abcdefghijkmnopqrstuvwxzyABCDEFGHJKLMNPQRSTUVWXZY0123456789"),
    preprocessor=Preprocessor(source_size=(215, 80)),
    code_length=6,
    case_sensitive=False,
)

# Gregwar/Captcha (PHP) 2.1 with its default settings: 150x40 colour images,
# five characters, random fonts, and a post-processing effect that sometimes
# inverts the colours. Its validation ignores case and also accepts "1" for
# "l" and "0" for "o".
GREGWAR = CaptchaFamily(
    name="gregwar",
    charset=Charset("abcdefghijklmnpqrstuvwxyz123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    preprocessor=Preprocessor(source_size=(150, 40)),
    code_length=5,
    case_sensitive=False,
)

# dchest/captcha (Go) 1.1 with its default settings: six digits drawn with
# dots on a 240x80 image, bent by a sine distortion and crossed by a curve.
DCHEST = CaptchaFamily(
    name="dchest",
    charset=Charset("0123456789"),
    preprocessor=Preprocessor(source_size=(240, 80)),
    code_length=6,
    case_sensitive=True,
)

# The "captcha" Python library (lepture/captcha) 0.7 at its default 160x60
# size and font. The library draws any text it is given, so the family fixes
# one: four to six digits and upper-case letters, see generators/lepture.
LEPTURE = CaptchaFamily(
    name="lepture",
    charset=Charset("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    preprocessor=Preprocessor(source_size=(160, 60)),
    code_length=None,
    case_sensitive=True,
)

# Kaptcha (penggle/kaptcha, JVM) 2.3.2 at its default 200x50 size: five
# characters from a reduced lower-case-and-digit alphabet, drawn with a water
# ripple distortion and crossed by a line. The alphabet has no upper case and
# no ambiguous characters, so the codes are scored exactly. See
# generators/kaptcha.
KAPTCHA = CaptchaFamily(
    name="kaptcha",
    charset=Charset("abcdefgmnpwxy2345678"),
    preprocessor=Preprocessor(source_size=(200, 50)),
    code_length=5,
    case_sensitive=True,
)

# svg-captcha (Node) 1.4 with its default settings: four characters on a
# 150x50 image. The text is drawn as vector glyphs (explicit SVG paths) with a
# small per-character rotation and one noise curve, then rasterised. The
# alphabet is the full set of digits and letters, scored case-sensitively.
SVGCAPTCHA = CaptchaFamily(
    name="svgcaptcha",
    charset=Charset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"),
    preprocessor=Preprocessor(source_size=(150, 50)),
    code_length=4,
    case_sensitive=True,
)

# base64Captcha (Go) 1.3 with its Chinese driver: four Han characters on a
# 180x60 image, with one hollow line and one sine line, drawn with the bundled
# wqy-microhei font. The alphabet is the library's own set of the 500 most
# common Han characters, which makes this the family with by far the largest
# number of classes. See generators/chinese.
CHINESE = CaptchaFamily(
    name="chinese",
    charset=Charset(
        "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动"
        "同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自"
        "二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日"
        "那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变"
        "条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总"
        "次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指"
        "几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口东导器"
        "压志世金增争济阶油思术极交受联什认六共权收证改清己美再采转更单风切打白教速花带安"
        "场身车例真务具万每目至达走积示议声报斗完类八离华名确才科张信马节话米整空元况今集"
        "温传土许步群广石记需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连"
        "断深难近矿千周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精"
        "值号率族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属"
        "圆包火住调满县局照参红细引听该铁价严龙飞"
    ),
    preprocessor=Preprocessor(source_size=(180, 60)),
    code_length=4,
    case_sensitive=True,
)

FAMILIES: dict[str, CaptchaFamily] = {
    family.name: family
    for family in (
        SECURIMAGE,
        SECURIMAGE_3_6_8,
        GREGWAR,
        DCHEST,
        LEPTURE,
        KAPTCHA,
        SVGCAPTCHA,
        CHINESE,
    )
}


def get_family(name: str) -> CaptchaFamily:
    """Look up a registered family by name."""
    try:
        return FAMILIES[name]
    except KeyError:
        known = ", ".join(sorted(FAMILIES))
        raise ValueError(f"Unknown CAPTCHA family {name!r}. Known families: {known}.") from None
